"""Functional checks for the narrow own-model curriculum, inside local Docker only.

Generated code is never imported, compiled or executed on the host. This is a
finite-test validator, not a proof of arbitrary-program correctness.
"""
import json
import os
import re
import secrets
import subprocess

SUPERVISOR=r'''
import json,os,resource,subprocess,sys,tempfile
p=json.load(sys.stdin)
source=p['source'];lang=p['language'];name=p['function'];cases=p['arguments']
if lang=='python':
 source+='\nimport json\nprint(json.dumps(['+','.join(name+'('+','.join(map(str,a))+')' for a in cases)+']))\n'
 file='candidate.py';command=[sys.executable,'-I','-B',file]
elif lang=='javascript':
 source+='\nconsole.log(JSON.stringify(['+','.join(name+'('+','.join(map(str,a))+')' for a in cases)+']));\n'
 file='candidate.js';command=['node',file]
elif lang=='cpp':
 source='#include <iostream>\n'+source+'\nint main() { std::cout << "[";\n'
 for i,args in enumerate(cases):
  if i:source+='std::cout << ",";\n'
  source+='std::cout << '+name+'('+','.join(map(str,args))+');\n'
 source+='std::cout << "]"; }\n'
 file='candidate.cpp';command=['./program']
else:sys.exit(2)
open(file,'w').write(source)
def limits():
 resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
 resource.setrlimit(resource.RLIMIT_CPU,(8,8))
def run(cmd):
 with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
  try:
   proc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=out,stderr=err,timeout=12,preexec_fn=limits)
  except FileNotFoundError:sys.exit(2)
  except subprocess.TimeoutExpired:sys.exit(1)
  if proc.returncode:sys.exit(1)
  out.seek(0);result=out.read(65537)
  if len(result)>65536:sys.exit(1)
  return result
if lang=='cpp':run(['g++','-std=c++17','-O0',file,'-o','program'])
raw=run(command)
try:
 values=json.loads(raw)
 if type(values) is not list or any(type(v) is not int for v in values):sys.exit(1)
except (ValueError,UnicodeError):sys.exit(1)
print(json.dumps(values))
'''


def validate(source,row,image):
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',image):raise ValueError('Immutable local image required')
    if row['language'] not in ('python','javascript','cpp') or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',row['function']):
        raise ValueError('Invalid validator profile')
    arguments=[c['args'] for c in row['cases']]
    if not 1<=len(arguments)<=100 or any(len(a)!=2 or any(type(v) is not int or abs(v)>10000 for v in a) for a in arguments):
        raise ValueError('This initial profile accepts two bounded integer arguments')
    if not source or len(source.encode())>4096:return 1
    docker=os.getenv('NPPAI_DOCKER','docker')
    host=os.getenv('NPPAI_DOCKER_HOST','npipe:////./pipe/docker_engine' if os.name=='nt' else 'unix:///var/run/docker.sock')
    if not host.startswith(('unix:///','npipe:////./pipe/')):raise ValueError('Local Docker endpoint required')
    name='nppai-code-'+secrets.token_hex(12)
    env={k:v for k,v in os.environ.items() if k.upper() in ('PATH','SYSTEMROOT','WINDIR','HOME','USERPROFILE','TEMP','TMP')}
    command=[docker,'--host',host,'run','--rm','-i','--name',name,'--pull=never','--network=none',
             '--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=64',
             '--cpus=1','--memory=512m','--memory-swap=512m','--user=65534:65534','--ipc=none','--log-driver=none',
             '--no-healthcheck','--tmpfs=/tmp:rw,exec,nosuid,nodev,size=64m','--workdir=/tmp',
             '--entrypoint=python3',image,'-I','-B','-c',SUPERVISOR]
    payload=dict(source=source,language=row['language'],function=row['function'],arguments=arguments)
    try:
        proc=subprocess.run(command,input=json.dumps(payload),text=True,capture_output=True,timeout=30,env=env)
        if proc.returncode in (2,125,126,127):return 2
        if proc.returncode:return 1
        try:actual=json.loads(proc.stdout)
        except (ValueError,UnicodeError):return 1
        return 0 if type(actual) is list and all(type(v) is int for v in actual) and actual==[c['expected'] for c in row['cases']] else 1
    except subprocess.TimeoutExpired:return 1
    except OSError:return 2
    finally:
        try:subprocess.run([docker,'--host',host,'rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5,env=env)
        except (OSError,subprocess.TimeoutExpired):pass
