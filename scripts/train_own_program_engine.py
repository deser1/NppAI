"""Frozen v2 continuation: control flow + unseen composition graphs, own weights only."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from own_code_engine import OwnCodeBackend,load_model,save_model
from own_identifier_assistance import IdentifierAssistedBackend
from model_backends import GenerationRequest
from scripts.own_code_data import banks as v1_banks
from scripts.own_program_data import banks,digest
from scripts.train_own_code_engine import sample,sha,save

SOURCE='a018c62a5555fa2826a2e7b41b8254efb054864ea9aa8f1f56f82029656c8439'
PROTOCOL=ROOT/'evaluation/own-program-v2.json'
FILES=('own_code_engine.py','own_code_validation.py','own_identifier_assistance.py','model_backends.py',
       'scripts/own_code_data.py','scripts/own_program_data.py','scripts/train_own_code_engine.py',
       'scripts/train_own_program_engine.py')


def manifest():
    m=json.loads(PROTOCOL.read_bytes())
    if m['source_sha256']!=SOURCE or m['banks_sha256']!=digest(banks()):raise ValueError('Frozen bank/source changed')
    if (m['seed'],m['updates'],m['batch_size'],m['replay_per_batch'],m['single_per_batch'],m['composition_per_batch'])!=(211,3072,12,4,4,4):
        raise ValueError('This pilot has a fixed seed and optimization budget')
    return m


def schedule(m):
    data=banks();old,_=v1_banks();rng=random.Random(m['seed'])
    return [dict(replay=rng.sample(range(len(old)),4),single=rng.sample(range(len(data['single_train'])),4),
                 composition=rng.sample(range(len(data['composition_train'])),4)) for _ in range(m['updates'])]


def train(source,output):
    import torch
    from torch.nn import functional as F
    m=manifest()
    if sha(source)!=SOURCE:raise ValueError('Use the exact own v1 checkpoint, not another model')
    if output.exists():raise ValueError('Use a new output directory; frozen weights cannot be overwritten')
    torch.manual_seed(m['seed']);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    model,_,_=load_model(source);model.train()
    data=banks();old,_=v1_banks()
    records=dict(replay=old,single=data['single_train'],composition=data['composition_train'])
    examples={k:[sample(r,model.config.context) for r in rows] for k,rows in records.items()}
    draws=schedule(m);output.mkdir(parents=True);save(output/'schedule.json',draws)
    recipe=dict(source_sha256=SOURCE,protocol_sha256=sha(PROTOCOL),banks_sha256=digest(data),
                replay_sha256=digest(old),source_sha256_files={f:sha(ROOT/f) for f in FILES},
                schedule_sha256=sha(output/'schedule.json'),protocol=m,torch=torch.__version__,promotion=False)
    save(output/'recipe.json',recipe)
    optimizer=torch.optim.AdamW(model.parameters(),lr=m['peak_learning_rate'],betas=(.9,.999),eps=1e-8,weight_decay=.01)
    trace=[];start=time.monotonic()
    for index,draw in enumerate(draws):
        batch=[examples[group][i] for group in ('replay','single','composition') for i in draw[group]]
        x=torch.nn.utils.rnn.pad_sequence([r[0] for r in batch],batch_first=True,padding_value=256)
        y=torch.nn.utils.rnn.pad_sequence([r[1] for r in batch],batch_first=True,padding_value=-100)
        peak=m['peak_learning_rate'];floor=m['floor_learning_rate']
        rate=peak*(index+1)/32 if index<32 else floor+(peak-floor)*(1+math.cos(math.pi*(index-32)/(m['updates']-32)))/2
        for group in optimizer.param_groups:group['lr']=rate
        losses=F.cross_entropy(model(x).transpose(1,2),y,ignore_index=-100,reduction='none')
        loss=(losses.sum(1)/(y!=-100).sum(1)).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        trace.append(dict(step=index+1,loss=float(loss.detach()),learning_rate=rate))
        if index%128==0:print(index+1,m['updates'],trace[-1]['loss'],flush=True)
    save(output/'trace.json',trace)
    recipe.update(trace_sha256=sha(output/'trace.json'),elapsed_seconds=time.monotonic()-start)
    save_model(model.eval(),output/'candidate.nppaicode',recipe)
    if sha(source)!=SOURCE:raise ValueError('Initialization file changed')
    save(output/'training.json',dict(recipe=recipe,model_sha256=sha(output/'candidate.nppaicode')))


def groups():
    data=banks();old,aliases=v1_banks()
    singles=[next(r for r in data['single_train'] if r['family']==f and r['language']==l) for f in sorted({r['family'] for r in data['single_train']}) for l in ('python','javascript','cpp')]
    composites=[next(r for r in data['composition_train'] if r['family']==f and r['language']==l) for f in sorted({r['family'] for r in data['composition_train']}) for l in ('python','javascript','cpp')]
    canonical=[r for r in old if r['function']=='fn_a' and r['arguments']==['a','b']]
    return dict(single_training_probes=singles,composition_training_probes=composites,
                single_development=data['single_development'],composition_development=data['composition_development'],
                composition_wording_development=data['composition_wording_development'],
                v1_canonical_retention=canonical,v1_assisted_retention=aliases)


def control_tasks():
    data=banks();all_tasks=[]
    for rows in data.values():all_tasks.extend(rows)
    all_tasks+=groups()['v1_canonical_retention']+groups()['v1_assisted_retention']
    unique={}
    for task in all_tasks:unique.setdefault(digest([task['language'],task['function'],task['answer'],task['cases']]),task)
    return list(unique.values())


def negative(task):
    name=task['function'];lang=task['language']
    if lang=='python':return f'def {name}(a, b):\n    return 0\n'
    decl=f'function {name}(a, b)' if lang=='javascript' else f'int {name}(int a, int b)'
    return decl+' {\n    return 0;\n}\n'


def summary(rows):
    return dict(total=len(rows),exact=sum(r['exact'] for r in rows),generation_errors=sum(r['error'] is not None for r in rows),
                functional_measured=sum(r['functional_status'] in (0,1) for r in rows),
                functional_passed=sum(r['functional_status']==0 for r in rows))


def decision(report):
    if not report['validator_image']:return dict(status='not_measured',promotion=False,eligible_for_fresh_evaluation=False)
    source=report['arms']['source']['groups'];candidate=report['arms']['candidate']['groups'];reasons=[]
    for group,minimum in (('single_development',54),('composition_development',12),('composition_wording_development',12)):
        count=lambda rows:sum(r['functional_status']==0 for r in rows)
        if count(candidate[group])<minimum:reasons.append(group+' minimum not reached')
        if count(candidate[group])<=count(source[group]):reasons.append('no strict improvement in '+group)
    for group in ('v1_canonical_retention','v1_assisted_retention'):
        if [r['id'] for r in source[group]]!=[r['id'] for r in candidate[group]]:raise ValueError('Retention rows missing')
        for old,new in zip(source[group],candidate[group]):
            if old['functional_status']==0 and new['functional_status']!=0:reasons.append('lost '+group+': '+old['id'])
    return dict(status='rejected' if reasons else 'development_gate_passed',reasons=reasons,promotion=False,
                eligible_for_fresh_evaluation=not reasons)


def verify_training(source,directory):
    m=manifest();training=json.loads((directory/'training.json').read_bytes());r=training['recipe']
    if (sha(source)!=SOURCE or r['source_sha256']!=SOURCE or training['model_sha256']!=sha(directory/'candidate.nppaicode')
        or r['protocol_sha256']!=sha(PROTOCOL) or r['banks_sha256']!=digest(banks())
        or r['source_sha256_files']!={f:sha(ROOT/f) for f in FILES}
        or r['schedule_sha256']!=sha(directory/'schedule.json')
        or json.loads((directory/'schedule.json').read_bytes())!=schedule(m)
        or r['trace_sha256']!=sha(directory/'trace.json') or r['protocol']!=m
        or r['replay_sha256']!=digest(v1_banks()[0])):raise ValueError('Training provenance mismatch')
    trace=json.loads((directory/'trace.json').read_bytes())
    if [r['step'] for r in trace]!=list(range(1,m['updates']+1)) or any(not math.isfinite(r['loss']) for r in trace):
        raise ValueError('Incomplete training')
    return training


def measure(source,directory,image=None):
    import torch
    torch.set_num_threads(2)
    if image and not __import__('re').fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Immutable local image required')
    training=verify_training(source,directory)
    report=dict(training_sha256=sha(directory/'training.json'),validator_image=image,controls=None,arms={},complete=False,
                scope='Exposed development: 12 new algorithm families and four held-out ordered composition graphs; correlated language/wording views.',promotion=False)
    if image:
        from own_code_validation import validate
        controls={'positive':[],'negative':[]}
        for task in control_tasks():
            positive=validate(task['answer'],task,image);bad=validate(negative(task),task,image)
            if positive!=0 or bad!=1:raise RuntimeError('Reference/container controls failed: '+task['id'])
            controls['positive'].append(positive);controls['negative'].append(bad)
        report['controls']=controls
    for arm,path in (('source',source),('candidate',directory/'candidate.nppaicode')):
        backend=OwnCodeBackend(path);identity=sha(path)
        state_before=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in backend.model.parameters())).hexdigest()
        data=dict(model_sha256=identity,groups={},summary={},weights_unchanged=False)
        report['arms'][arm]=data
        for group,tasks in groups().items():
            rows=[]
            for task in tasks:
                output='';error=None;status=None
                try:
                    selected=IdentifierAssistedBackend(backend) if group=='v1_assisted_retention' else backend
                    response=selected.generate(GenerationRequest(**task['request']))
                    if response.model_id!='sha256:'+identity:raise RuntimeError('Unexpected model identity')
                    output=response.output
                except (ValueError,RuntimeError) as exc:error=str(exc)
                if image:
                    status=1 if error or not output else validate(output,task,image)
                    if status not in (0,1):raise RuntimeError('Validation infrastructure failure')
                rows.append(dict(id=task['id'],language=task['language'],family=task.get('family',task.get('operation','v1')),
                        request=task['request'],output=output,output_sha256=hashlib.sha256(output.encode()).hexdigest(),
                        exact=output==task['answer'],error=error,functional_status=status,
                        identifier_assistance=group=='v1_assisted_retention'))
            data['groups'][group]=rows;data['summary'][group]=summary(rows)
            save(directory/'report.json',report)
            print(arm,group,data['summary'][group],flush=True)
        state_after=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in backend.model.parameters())).hexdigest()
        data['weights_unchanged']=sha(path)==identity and state_before==state_after
        if not data['weights_unchanged']:raise ValueError('Model bytes changed')
    report['complete']=True;report['decision']=decision(report)
    audit(source,directory,report)
    save(directory/'report.json',report)
    print(report['decision'],flush=True)
    return report


def audit(source,directory,report):
    training=verify_training(source,directory)
    if report['training_sha256']!=sha(directory/'training.json') or not report['complete'] or report['promotion'] is not False:
        raise ValueError('Incomplete report')
    if set(report['arms'])!={'source','candidate'}:raise ValueError('Model comparison missing')
    if report['validator_image']:
        if report['controls']!=dict(positive=[0]*len(control_tasks()),negative=[1]*len(control_tasks())):raise ValueError('Missing actual controls')
    elif report['controls'] is not None:raise ValueError('Unmeasured controls cannot pass')
    for arm,data in report['arms'].items():
        if data['model_sha256']!=(SOURCE if arm=='source' else training['model_sha256']) or not data['weights_unchanged']:
            raise ValueError('Model identity changed')
        if set(data['groups'])!=set(groups()):raise ValueError('Readout groups missing')
        for group,tasks in groups().items():
            rows=data['groups'][group]
            if [r['id'] for r in rows]!=[t['id'] for t in tasks]:raise ValueError('Readout rows missing')
            for row,task in zip(rows,tasks):
                if (row['request']!=task['request'] or row['output_sha256']!=hashlib.sha256(row['output'].encode()).hexdigest()
                    or row['exact']!=(row['output']==task['answer']) or row['identifier_assistance']!=(group=='v1_assisted_retention')):
                    raise ValueError('Raw output or metric mismatch')
                if report['validator_image']:
                    if type(row['functional_status']) is not int or row['functional_status'] not in (0,1):raise ValueError('Functional readout missing')
                elif row['functional_status'] is not None:raise ValueError('Unmeasured task cannot pass')
                if row['error'] and row['functional_status']==0:raise ValueError('Generation failure cannot pass')
            if data['summary'][group]!=summary(rows):raise ValueError('Summary changed')
    if report['decision']!=decision(report):raise ValueError('Decision hides failures')
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('train','measure','audit'),required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image')
    a=parser.parse_args()
    if a.phase=='train':train(a.source,a.output)
    elif a.phase=='measure':measure(a.source,a.output,a.image)
    else:audit(a.source,a.output,json.loads((a.output/'report.json').read_bytes()))
