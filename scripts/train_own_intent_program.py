"""Own task recognition and raw complete-program generation; frozen two-arm pilot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F
from own_code_engine import load_model,save_model,OwnCodeBackend,BOS,prompt_bytes
from model_backends import GenerationRequest
from own_identifier_assistance import IdentifierAssistedBackend
from scripts.own_code_data import banks as v1_banks
from scripts.own_program_data import banks as v2_banks,digest
from scripts.own_intent_program_data import banks,FAMILIES
from scripts.widen_own_code_engine import widen,parity,state_digest
from scripts.train_own_code_engine import sample,sha,save
from scripts.train_own_program_engine import groups as old_groups,control_tasks,negative
SOURCE='c396d638e7727db054240cd831ff31eeeaf4a27aa67633b5c309b09a42970b39'
PROTOCOL=ROOT/'evaluation/own-intent-program-v4.json'
FILES=('scripts/train_own_intent_program.py','scripts/own_intent_program_data.py','scripts/widen_own_code_engine.py',
       'scripts/own_semantic_data.py','own_code_engine.py','own_code_validation.py','program_validate.py',
       'scripts/train_own_code_engine.py','scripts/train_own_program_engine.py','scripts/own_program_data.py',
       'scripts/own_code_data.py','own_identifier_assistance.py','model_backends.py','evaluation/own-intent-program-v4.json',
       'validation/program-profiles/python.json','validation/program-profiles/javascript.json','validation/program-profiles/cpp.json')


def records():
    old=v2_banks()
    return dict(replay=v1_banks()[0],old_single=old['single_train'],old_comp=old['composition_train'],program=banks()['program_train'])


def schedule(updates):
    rng=random.Random(419);data=records();counts=dict(replay=2,old_single=2,old_comp=2,program=6)
    return [{k:rng.sample(range(len(data[k])),n) for k,n in counts.items()} for _ in range(updates)]


def hidden(model,tokens):
    x=model.embedding(tokens)
    for layer in model.layers:x=layer(x)
    return model.norm(x)


def intent_loss(features,head,labels,arm):
    # The control head learns the same labels; only the gradient into the own
    # generator is detached. Neither arm uses predicted labels as code lookup.
    return F.cross_entropy(head(features.detach() if arm=='detached' else features),labels)


def provenance():return {f:sha(ROOT/f) for f in FILES}


def train(source,output,arm):
    protocol=json.loads(PROTOCOL.read_bytes())
    if sha(source)!=SOURCE:raise ValueError('Exact own v2 initialization required')
    if output.exists():raise ValueError('Output must be new')
    torch.manual_seed(protocol['seed']);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    old,_,_=load_model(source);model=widen(old);head=torch.nn.Linear(model.config.dim,len(FAMILIES))
    guard_rows=[records()[k][0] for k in ('replay','old_single','old_comp')]
    guards=[]
    for row in guard_rows:
        prefix=[BOS]+list(prompt_bytes(GenerationRequest(**row['request'])))
        guards.append((prefix,len(prefix)-1))
    guard=parity(old,model,guards);del old
    data=records();examples={k:[sample(r,1024) for r in rows] for k,rows in data.items()}
    draws=schedule(protocol['updates']);output.mkdir(parents=True)
    save(output/'schedule.json',draws)
    recipe=dict(source_sha256=SOURCE,arm=arm,protocol=protocol,files=provenance(),banks_sha256=digest(data),
                schedule_sha256=sha(output/'schedule.json'),initialization_sha256=state_digest(model),
                head_initialization_sha256=state_digest(head),parity=guard,torch=torch.__version__,promotion=False)
    save(output/'recipe.json',recipe)
    params=list(model.parameters())+list(head.parameters())
    optimizer=torch.optim.AdamW(params,lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    trace=[];model.train();head.train()
    for index,draw in enumerate(draws):
        rows=[data[k][i] for k in data for i in draw[k]]
        batch=[examples[k][i] for k in data for i in draw[k]]
        x=torch.nn.utils.rnn.pad_sequence([r[0] for r in batch],batch_first=True,padding_value=256)
        y=torch.nn.utils.rnn.pad_sequence([r[1] for r in batch],batch_first=True,padding_value=-100)
        features=hidden(model,x)
        losses=F.cross_entropy(model.output(features).transpose(1,2),y,ignore_index=-100,reduction='none')
        code_loss=(losses.sum(1)/(y!=-100).sum(1)).mean()
        selected=[i for i,row in enumerate(rows) if row.get('family') in FAMILIES]
        # First supervised target is the first code byte. Its hidden position
        # contains the complete prompt and NO code bytes under causal attention.
        positions=(y!=-100).int().argmax(1)
        intent_features=features[selected,positions[selected]]
        labels=torch.tensor([FAMILIES.index(rows[i]['family']) for i in selected])
        semantic_loss=intent_loss(intent_features,head,labels,arm)
        loss=code_loss+protocol['intent_weight']*semantic_loss
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        rate=.0002*(index+1)/32 if index<32 else .00002+.00018*(1+math.cos(math.pi*(index-32)/(len(draws)-32)))/2
        for group in optimizer.param_groups:group['lr']=rate
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1);optimizer.step()
        trace.append(dict(step=index+1,code_loss=float(code_loss.detach()),intent_loss=float(semantic_loss.detach())))
        if index%128==0:print(arm,index+1,len(draws),trace[-1],flush=True)
    save(output/'trace.json',trace)
    torch.save(head.state_dict(),output/'intent-head.pt')
    recipe.update(trace_sha256=sha(output/'trace.json'),head_sha256=sha(output/'intent-head.pt'))
    save_model(model.eval(),output/'candidate.nppaicode',recipe)
    save(output/'training.json',dict(recipe=recipe,model_sha256=sha(output/'candidate.nppaicode')))


def verify(source,directory,arm):
    record=json.loads((directory/'training.json').read_bytes());r=record['recipe'];protocol=json.loads(PROTOCOL.read_bytes())
    if (sha(source)!=SOURCE or r['source_sha256']!=SOURCE or r['arm']!=arm or r['protocol']!=protocol
        or r['files']!=provenance() or r['banks_sha256']!=digest(records())
        or r['schedule_sha256']!=sha(directory/'schedule.json')
        or json.loads((directory/'schedule.json').read_bytes())!=schedule(protocol['updates'])
        or r['trace_sha256']!=sha(directory/'trace.json') or r['head_sha256']!=sha(directory/'intent-head.pt')
        or record['model_sha256']!=sha(directory/'candidate.nppaicode')):raise ValueError('Provenance mismatch')
    trace=json.loads((directory/'trace.json').read_bytes())
    if [r['step'] for r in trace]!=list(range(1,protocol['updates']+1)) or any(not math.isfinite(r[k]) for r in trace for k in ('code_loss','intent_loss')):raise ValueError('Incomplete training')
    return record


def groups():
    data=banks()
    probes=[next(r for r in data['program_train'] if r['family']==f and r['language']==l) for f in FAMILIES for l in ('python','javascript','cpp')]
    return dict(old_groups(),program_training_probes=probes,program_development=data['program_development'],program_fresh=data['program_fresh'])


def decision(arms):
    result={}
    for arm in ('detached','joint'):
        data=arms[arm];reasons=[]
        for group in ('program_development','program_fresh'):
            if sum(r['passed'] for r in data[group])<54:reasons.append('below 54/72: '+group)
            if sum(r['intent_correct'] is True for r in data[group])<60:reasons.append('below 60/72 task recognition: '+group)
            for language in ('python','javascript','cpp'):
                rows=[r for r in data[group] if r['language']==language]
                if sum(r['passed'] for r in rows)<18:reasons.append('below 18/24: '+group+'/'+language)
        lost=[]
        for group in old_groups():
            if len(arms['source'][group])!=len(data[group]):raise ValueError('Retention rows missing')
            for old,new in zip(arms['source'][group],data[group]):
                if old['id']!=new['id']:raise ValueError('Retention identity mismatch')
                if old['passed'] and not new['passed']:lost.append(old['id'])
        if lost:reasons.append('lost previous passing cases')
        result[arm]=dict(eligible_for_fresh_independent_evaluation=not reasons,reasons=reasons,lost=lost,promotion=False)
    return result


def measure(source,root,image):
    import re
    from own_code_validation import validate as validate_function
    from program_validate import validate as validate_program
    if not re.fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Immutable isolated image required')
    training={arm:verify(source,root/arm,arm) for arm in ('detached','joint')}
    for key in ('initialization_sha256','head_initialization_sha256','schedule_sha256'):
        if training['detached']['recipe'][key]!=training['joint']['recipe'][key]:raise ValueError('Arms need identical initialization and samples')
    profiles={l:json.loads((ROOT/f'validation/program-profiles/{l}.json').read_bytes()) for l in ('python','javascript','cpp')}
    report=dict(arms={},validator_image=image,training=training,promotion=False,complete=False,controls={})
    for task in control_tasks():
        if validate_function(task['answer'],task,image)!=0 or validate_function(negative(task),task,image)!=1:raise RuntimeError('Old validator controls failed')
    report['controls']['functions']=len(control_tasks())
    for task in groups()['program_training_probes']:
        l=task['language'];bad={'python':'print(0)\n','javascript':'console.log(0);\n','cpp':'#include <iostream>\nint main(){std::cout << 0 << "\\n";}\n'}[l]
        if validate_program(task['answer'],'tests',task['program_cases'],image,profiles[l],l)[0]!=0 or validate_program(bad,'tests',task['program_cases'],image,profiles[l],l)[0]!=1:raise RuntimeError('Complete program validator controls failed')
    report['controls']['programs']=36
    torch.set_num_threads(2)
    for arm in ('source','detached','joint'):
        path=source if arm=='source' else root/arm/'candidate.nppaicode'
        backend=OwnCodeBackend(path);identity=sha(path);before=state_digest(backend.model)
        head=None
        if arm!='source':
            head=torch.nn.Linear(backend.model.config.dim,len(FAMILIES))
            head.load_state_dict(torch.load(root/arm/'intent-head.pt',map_location='cpu',weights_only=True));head.eval()
        data={};report['arms'][arm]=data
        for group,tasks in groups().items():
            rows=[];data[group]=rows
            for task in tasks:
                output='';error=None;prediction=None;correct=None
                request=GenerationRequest(**task['request'])
                if head is not None and task.get('family') in FAMILIES:
                    prefix=[BOS]+list(prompt_bytes(request))
                    with torch.inference_mode():prediction=FAMILIES[int(head(hidden(backend.model,torch.tensor([prefix]))[0,-1]).argmax())]
                    correct=prediction==task['family']
                try:
                    selected=IdentifierAssistedBackend(backend) if group=='v1_assisted_retention' else backend
                    response=selected.generate(request)
                    if response.model_id!='sha256:'+identity:raise RuntimeError('Unexpected model identity')
                    output=response.output
                except (ValueError,RuntimeError) as exc:error=str(exc)
                if error or not output:status=1
                elif group.startswith('program_'):
                    status=validate_program(output,'tests',task['program_cases'],image,profiles[task['language']],task['language'])[0]
                else:status=validate_function(output,task,image)
                if status not in (0,1):raise RuntimeError('Validator infrastructure failed')
                rows.append(dict(id=task['id'],language=task['language'],output=output,error=error,passed=status==0,
                                 output_sha256=hashlib.sha256(output.encode()).hexdigest(),intent_prediction=prediction,intent_correct=correct))
            print(arm,group,'programs',sum(r['passed'] for r in rows),len(rows),'intent',sum(r['intent_correct'] is True for r in rows),flush=True)
            save(root/'report.json',report)
        if before!=state_digest(backend.model) or sha(path)!=identity:raise ValueError('Weights changed during readout')
    report['complete']=True;report['decision']=decision(report['arms']);save(root/'report.json',report)
    print(report['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('train','measure','audit'),required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=('detached','joint'));p.add_argument('--image');a=p.parse_args()
    if a.phase=='train':
        if not a.arm:p.error('--arm required')
        train(a.source,a.output,a.arm)
    elif a.phase=='measure':measure(a.source,a.output,a.image or '')
    else:
        report=json.loads((a.output/'report.json').read_bytes())
        if not report['complete'] or report['decision']!=decision(report['arms']):raise ValueError('Incomplete/tampered decision')
        for arm in ('detached','joint'):
            if verify(a.source,a.output/arm,arm)!=report['training'][arm]:raise ValueError('Training identity mismatch')
        for data in report['arms'].values():
            for group,tasks in groups().items():
                if [r['id'] for r in data[group]]!=[t['id'] for t in tasks]:raise ValueError('Rows missing')
                for r,t in zip(data[group],tasks):
                    if r['output_sha256']!=hashlib.sha256(r['output'].encode()).hexdigest():raise ValueError('Raw output changed')
                    if r['intent_prediction'] is not None and r['intent_correct']!=(r['intent_prediction']==t.get('family')):raise ValueError('Intent metric changed')
        print('Frozen training identities, schedules, raw outputs and decision verified.')
