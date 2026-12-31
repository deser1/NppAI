"""Keep raw model outputs separate from optional mechanical identifier assistance."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from own_identifier_assistance import restore,canonical_request
from model_backends import GenerationRequest
from scripts.own_code_data import banks
from scripts.train_own_code_engine import sha,save


def measure(directory,image=None,normalize_input=False):
    report=json.loads((directory/'report.json').read_bytes())
    training=json.loads((directory/'training.json').read_bytes())
    if report['training_sha256']!=sha(directory/'training.json') or report['model_sha256']!=sha(directory/'candidate.nppaicode'):
        raise ValueError('Frozen raw-readout identity changed')
    backend=None
    if normalize_input:
        import torch
        from own_code_engine import OwnCodeBackend
        torch.set_num_threads(2)
        backend=OwnCodeBackend(directory/'candidate.nppaicode')
    _,dev=banks()
    raw=report['groups']['development']
    if [r['id'] for r in raw]!=[r['id'] for r in dev]:raise ValueError('Incomplete development readout')
    result=dict(model_sha256=report['model_sha256'],raw_report_sha256=sha(directory/'report.json'),
                assistance_source_sha256=sha(ROOT/'own_identifier_assistance.py'),validator_image=image,
                scope='Mechanical signature normalization/restoration on exposed four-operation views; normalized requests match TRAIN prompts, not independent generalization.' if normalize_input else 'Mechanical restoration on exposed development, not learned copying.',normalize_input=normalize_input,rows=[],controls=None,promotion=False)
    if image:
        from own_code_validation import validate
        controls={'positive':[],'negative':[]}
        for task in dev:
            positive=validate(task['answer'],task,image)
            # Authored negative control, never a generated-code repair.
            import re
            wrong=re.sub(r'return[^;\n]+','return 0',task['answer'])
            negative=validate(wrong,task,image)
            if positive!=0 or negative!=1:raise RuntimeError('Validator controls failed')
            controls['positive'].append(positive);controls['negative'].append(negative)
        result['controls']=controls
    for row,task in zip(raw,dev):
        if row['output_sha256']!=hashlib.sha256(row['output'].encode()).hexdigest() or row['request']!=task['request']:
            raise ValueError('Raw output changed')
        text='';error=None;status=None;model_request=task['request'];raw_output=row['output']
        try:
            if backend:
                payload=canonical_request(GenerationRequest(**task['request']))
                model_request=payload.model_dump()
                raw_output=backend.generate(payload).output
            text=restore(raw_output,GenerationRequest(**task['request'])) if backend or not row['error'] else ''
        except (ValueError,SyntaxError,RecursionError) as exc:error=str(exc)
        if image:
            status=1 if not text or error else validate(text,task,image)
            if status not in (0,1):raise RuntimeError('Validator infrastructure failed')
        result['rows'].append(dict(id=row['id'],language=task['language'],raw_output=raw_output,model_request=model_request,
              assisted_output=text,error=error,exact=text==task['answer'],functional_status=status))
    result['complete']=True
    result['status']='measured' if image else 'not_functionally_measured'
    save(directory/('normalized-identifier-assistance.json' if normalize_input else 'identifier-assistance.json'),result)
    print({l:dict(exact=sum(r['exact'] for r in result['rows'] if r['language']==l),
                 functional=sum(r['functional_status']==0 for r in result['rows'] if r['language']==l))
           for l in ('python','javascript','cpp')},flush=True)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image')
    parser.add_argument('--normalize-input',action='store_true')
    a=parser.parse_args();measure(a.output,a.image,a.normalize_input)
