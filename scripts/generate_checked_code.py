"""Generate with the own model and emit code only after supplied tests pass.

The initial execution profile supports two bounded integer arguments and an
integer return in Python, JavaScript and C++. Passing finite tests is not proof
of general correctness. Generated code is executed only by the Docker validator.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class ProgramRejected(ValueError):
    pass


def test_profile(value,language):
    if type(value) is not dict or set(value)!={'function','cases'}:raise ValueError('Tests require only function and cases fields')
    name=value['function'];cases=value['cases']
    if type(name) is not str or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',name):raise ValueError('Invalid function name')
    if type(cases) is not list or not 1<=len(cases)<=100:raise ValueError('Supply between 1 and 100 test cases')
    for case in cases:
        if (type(case) is not dict or set(case)!={'args','expected'} or type(case['args']) is not list
            or len(case['args'])!=2 or any(type(v) is not int or abs(v)>10000 for v in case['args'])
            or type(case['expected']) is not int):raise ValueError('Each case needs two bounded integer args and an integer expected result')
    if language not in ('python','javascript','cpp'):raise ValueError('Unsupported execution profile')
    return dict(language=language,function=name,cases=cases)


def generate_checked(backend,request,profile,image,validator=None):
    if type(image) is not str or not re.fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Use the immutable local validator image ID')
    profile=test_profile(dict(function=profile['function'],cases=profile['cases']),profile['language'])
    if validator is None:
        from own_code_validation import validate
        validator=validate
    response=backend.generate(request)
    status=validator(response.output,profile,image)
    if type(status) is not int or status not in (0,1):raise RuntimeError('Code validation infrastructure failed; no code was emitted')
    if status==1:raise ProgramRejected('Generated program did not pass the supplied tests; no code was emitted')
    return response


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--language',choices=('python','javascript','cpp'),required=True)
    p.add_argument('--prompt',required=True);p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--image',required=True);p.add_argument('--max-new-tokens',type=int,default=512)
    a=p.parse_args()
    try:
        profile=test_profile(json.loads(a.cases.read_text(encoding='utf-8')),a.language)
        import torch
        from model_backends import GenerationRequest
        from own_code_engine import OwnCodeBackend
        torch.set_num_threads(2)
        request=GenerationRequest(prompt='@language '+a.language+'\n'+a.prompt,max_new_tokens=a.max_new_tokens)
        response=generate_checked(OwnCodeBackend(a.model),request,profile,a.image)
        if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
        sys.stdout.write(response.output)
    except ProgramRejected as exc:p.exit(3,str(exc)+'\n')
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,TypeError,zipfile.BadZipFile) as exc:p.exit(2,str(exc)+'\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
