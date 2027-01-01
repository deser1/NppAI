"""Compile and test a standalone program in local Docker using a trusted profile.

The language/build profile and stdin/stdout tests are supplied by the user, never
by model output. A pass establishes only these tests, not universal correctness.
Generated source is never executed on the host. Exit 0/1/2/3: pass/fail/unavailable/cancel.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time

SUPERVISOR=r'''
import base64,json,os,resource,subprocess,sys,tempfile
p=json.load(sys.stdin)
open(p['profile']['source'],'w',encoding='utf-8').write(p['code'])
def limits():
 resource.setrlimit(resource.RLIMIT_FSIZE,(16777216,16777216))
 resource.setrlimit(resource.RLIMIT_CPU,(5,5))
def run(command,data,timeout):
 with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
  try:
   proc=subprocess.run(command,input=data,stdout=out,stderr=err,timeout=timeout,preexec_fn=limits)
  except FileNotFoundError:
   print('Required compiler/runtime is missing');sys.exit(2)
  except subprocess.TimeoutExpired:
   print('Program or build timed out');sys.exit(1)
  err.seek(0);diagnostics=err.read(4096)
  if proc.returncode:
   print('Nonzero exit: '+diagnostics.decode('utf-8',errors='replace'));sys.exit(1)
  out.seek(0);value=out.read(16385)
  if len(value)>16384:
   print('Output limit exceeded');sys.exit(1)
  return value
if p['profile']['build']:run(p['profile']['build'],b'',10)
values=[]
if p['phase']=='tests':
 for data in p['inputs']:
  values.append(base64.b64encode(run(p['profile']['run'],data.encode('utf-8'),2)).decode('ascii'))
print(json.dumps(dict(receipt=p['receipt'],outputs=values)))
'''


def load_json(path):
    raw=Path(path).read_bytes()
    if len(raw)>65536:raise ValueError('Configuration exceeds 64 KiB')
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def checked_profile(value,language):
    if (type(value) is not dict or set(value)!={'language','source','build','run'}
        or value['language']!=language or not re.fullmatch('[a-z][a-z0-9_+-]{0,31}',language)):
        raise ValueError('Profile must declare the requested language, source, build and run')
    name=value['source']
    if type(name) is not str or not re.fullmatch('[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}',name) or name in ('.','..'):
        raise ValueError('Source must be a plain filename')
    for key in ('build','run'):
        command=value[key]
        if (type(command) is not list or len(command)>32 or (key=='run' and not command)
            or any(type(a) is not str or not a or '\0' in a or len(a)>1024 for a in command)):
            raise ValueError('Commands must be bounded argument lists; no host shell execution')
    return value


def checked_cases(value):
    if type(value) is not list or not 1<=len(value)<=8:raise ValueError('Supply 1..8 stdin/stdout test cases')
    for case in value:
        if (type(case) is not dict or set(case)!={'stdin','stdout'}
            or any(type(case[k]) is not str or len(case[k].encode('utf-8'))>8192 for k in ('stdin','stdout'))):
            raise ValueError('Each case requires bounded UTF-8 stdin and expected stdout')
    return value


def docker_command(docker,host,image,name):
    if not re.fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Use an immutable local image ID')
    if not host.startswith(('unix:///','npipe:////./pipe/')):raise ValueError('Local Docker endpoint required')
    return [docker,'--host',host,'run','--rm','-i','--name',name,'--pull=never','--network=none',
        '--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=64',
        '--cpus=1','--memory=512m','--memory-swap=512m','--user=65534:65534','--ipc=none',
        '--log-driver=none','--no-healthcheck','--tmpfs=/tmp:rw,exec,nosuid,nodev,size=64m',
        '--workdir=/tmp','--entrypoint=python3',image,'-I','-B','-c',SUPERVISOR]


def validate(source,phase,cases,image,profile,language,cancel_file=None,timeout=30):
    profile=checked_profile(profile,language);cases=checked_cases(cases)
    if phase not in ('syntax','tests') or not source or len(source.encode())>131072 or '\0' in source:raise ValueError('Invalid phase/source')
    docker=os.getenv('NPPAI_DOCKER','docker')
    host=os.getenv('NPPAI_DOCKER_HOST','npipe:////./pipe/docker_engine' if os.name=='nt' else 'unix:///var/run/docker.sock')
    name='nppai-program-'+secrets.token_hex(12);receipt=secrets.token_hex(32)
    command=docker_command(docker,host,image,name)
    env={k:v for k,v in os.environ.items() if k.upper() in ('PATH','SYSTEMROOT','WINDIR','HOME','USERPROFILE','TEMP','TMP')}
    # Expected stdout stays on the host. The generated child receives only stdin.
    payload=json.dumps(dict(code=source,profile=profile,phase=phase,inputs=[c['stdin'] for c in cases] if phase=='tests' else [],receipt=receipt)).encode()
    output=bytearray();overflow=threading.Event();process=None;reader=writer=None
    def read(stream):
        while True:
            chunk=stream.read(4096)
            if not chunk:break
            if len(output)+len(chunk)<=262144:output.extend(chunk)
            else:overflow.set()
    def write(stream):
        try:stream.write(payload);stream.flush()
        except (OSError,BrokenPipeError):pass
        finally:stream.close()
    try:
        if cancel_file and Path(cancel_file).exists():return 3,'Validation cancelled'
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
        reader=threading.Thread(target=read,args=(process.stdout,),daemon=True)
        writer=threading.Thread(target=write,args=(process.stdin,),daemon=True)
        reader.start();writer.start();deadline=time.monotonic()+timeout
        while process.poll() is None:
            if cancel_file and Path(cancel_file).exists():return 3,'Validation cancelled'
            if overflow.is_set():return 1,'Diagnostic output limit exceeded'
            if time.monotonic()>=deadline:return 1,'Program validation timed out'
            time.sleep(.05)
        reader.join(2);writer.join(2)
        if reader.is_alive() or overflow.is_set():return 2,'Invalid validator output'
        text=output.decode('utf-8',errors='replace')
        if process.returncode:return (2 if process.returncode in (2,125,126,127) else 1),text.replace(receipt,'[receipt]')[-4096:] or 'Build or program failed'
        try:value=json.loads(text)
        except ValueError:return 2,'Invalid validation result'
        if type(value) is not dict or set(value)!={'receipt','outputs'} or value['receipt']!=receipt or type(value['outputs']) is not list:return 2,'Missing validation receipt'
        expected=[base64.b64encode(c['stdout'].encode()).decode() for c in cases] if phase=='tests' else []
        if value['outputs']!=expected:return 1,'Program stdout does not match the supplied tests'
        return 0,f'{phase} passed ({len(cases)} supplied stdin/stdout cases; language {language})'
    except OSError:return 2,'Docker validation could not start'
    finally:
        if process is not None:
            if process.poll() is None:process.kill()
            try:subprocess.run([docker,'--host',host,'rm','-f',name],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
            except (OSError,subprocess.TimeoutExpired):pass
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill()
            if reader is not None:reader.join(2)
            if writer is not None:writer.join(2)
            process.stdout.close()
            if not process.stdin.closed:process.stdin.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('syntax','tests'),required=True)
    for key in ('source','cases','profile','cancel-file'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--language',required=True);p.add_argument('--image',required=True);a=p.parse_args()
    try:
        profile,profile_hash=load_json(a.profile);cases,cases_hash=load_json(a.cases)
        if a.source.stat().st_size>131072:raise ValueError('Source exceeds 128 KiB')
        status,feedback=validate(a.source.read_text(encoding='utf-8'),a.phase,cases,a.image,profile,a.language,a.cancel_file)
        print(feedback+'\nProfile SHA256: '+profile_hash+'\nTests SHA256: '+cases_hash,flush=True)
        return status
    except (OSError,ValueError,TypeError) as exc:
        print('Program validation unavailable: '+str(exc),flush=True);return 2


if __name__=='__main__':raise SystemExit(main())
