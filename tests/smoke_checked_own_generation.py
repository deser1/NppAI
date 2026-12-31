"""Real own weights + actual restricted Docker; never execute generated code here."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_own_program_engine import groups


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--image',required=True);a=p.parse_args()
    task=next(t for t in groups()['v1_canonical_retention'] if t['language']=='python')
    with tempfile.TemporaryDirectory() as directory:
        cases=Path(directory)/'cases.json'
        profile=dict(function=task['function'],cases=task['cases'])
        command=[sys.executable,str(ROOT/'scripts/generate_checked_code.py'),'--model',str(a.model.resolve()),
                 '--language','python','--prompt',task['request']['prompt'].split('\n',1)[1],
                 '--cases',str(cases),'--image',a.image]
        for wrong in (False,True):
            value=json.loads(json.dumps(profile))
            if wrong:
                for case in value['cases']:case['expected']+=1
            cases.write_text(json.dumps(value),encoding='utf-8')
            result=subprocess.run(command,capture_output=True,text=True,timeout=60)
            if result.returncode!=(3 if wrong else 0) or (wrong and result.stdout) or (not wrong and not result.stdout.strip()):
                raise RuntimeError('Actual checked-generation contract failed: '+result.stderr)
    print('Real own checkpoint: passing tests emit code; deliberately wrong tests reject with exit 3 and empty stdout.')


if __name__=='__main__':main()
