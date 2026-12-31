"""Frozen two-arm semantic grounding experiment; own weights, no runtime templates."""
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
from scripts.own_semantic_data import banks,foil
from scripts.widen_own_code_engine import widen,parity,state_digest
from scripts.train_own_code_engine import sample,sha,save
from scripts.train_own_program_engine import groups as old_groups,negative
from scripts.audit_program_structure import assembled
SOURCE='c396d638e7727db054240cd831ff31eeeaf4a27aa67633b5c309b09a42970b39'
FILES=('scripts/train_own_semantics.py','scripts/own_semantic_data.py','scripts/widen_own_code_engine.py',
       'own_code_engine.py','own_code_validation.py','scripts/train_own_code_engine.py',
       'scripts/own_program_data.py','scripts/own_code_data.py','scripts/audit_program_structure.py',
       'own_identifier_assistance.py','model_backends.py','evaluation/own-semantic-v3.json')


def records():
    new=banks();old=v2_banks()
    return dict(replay=v1_banks()[0],old_single=old['single_train'],old_comp=old['composition_train'],
                single=new['single_train'],composition=new['composition_train'])


def schedule(updates):
    rng=random.Random(307);data=records();counts=dict(replay=2,old_single=1,old_comp=1,single=4,composition=4)
    return [dict(indices={k:rng.sample(range(len(data[k])),n) for k,n in counts.items()},
                 slots=[rng.randrange(2) for _ in range(4)]) for _ in range(updates)]


def completion_nll(logits,y):
    losses=F.cross_entropy(logits.transpose(1,2),y,ignore_index=-100,reduction='none')
    return losses.sum(1)/(y!=-100).sum(1)


def objective(nll,arm):
    positive=nll[:12].mean()
    return positive if arm=='control' else positive+0.5*F.relu(0.02+nll[8:12]-nll[12:16]).mean()


def provenance():return {f:sha(ROOT/f) for f in FILES}


def train(source,output,arm):
    protocol=json.loads((ROOT/'evaluation/own-semantic-v3.json').read_bytes())
    if sha(source)!=SOURCE:raise ValueError('Exact own v2 initialization required')
    if output.exists():raise ValueError('Output must be new')
    torch.manual_seed(307);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    old,_,_=load_model(source);model=widen(old)
    data=records();examples={k:[sample(r,1024) for r in rows] for k,rows in data.items()}
    guards=[]
    for key in data:
        row=data[key][0];prefix=[BOS]+list(prompt_bytes(GenerationRequest(**row['request'])))
        guards.append((prefix,len(prefix)-1))
    guard=parity(old,model,guards);del old
    draws=schedule(protocol['updates']);output.mkdir(parents=True)
    save(output/'schedule.json',draws)
    recipe=dict(source_sha256=SOURCE,arm=arm,protocol=protocol,files=provenance(),
                banks_sha256=digest(data),schedule_sha256=sha(output/'schedule.json'),
                initialization_sha256=state_digest(model),parity=guard,torch=torch.__version__,promotion=False)
    save(output/'recipe.json',recipe)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    trace=[];model.train()
    for index,draw in enumerate(draws):
        batch=[examples[k][i] for k in data for i in draw['indices'][k]]
        if arm=='contrastive':
            batch += [sample(foil(data['composition'][i],slot),1024)
                      for i,slot in zip(draw['indices']['composition'],draw['slots'])]
        x=torch.nn.utils.rnn.pad_sequence([r[0] for r in batch],batch_first=True,padding_value=256)
        y=torch.nn.utils.rnn.pad_sequence([r[1] for r in batch],batch_first=True,padding_value=-100)
        rate=.0002*(index+1)/32 if index<32 else .00002+.00018*(1+math.cos(math.pi*(index-32)/(len(draws)-32)))/2
        for group in optimizer.param_groups:group['lr']=rate
        loss=objective(completion_nll(model(x),y),arm)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        trace.append(dict(step=index+1,loss=float(loss.detach())))
        if index%128==0:print(arm,index+1,len(draws),trace[-1]['loss'],flush=True)
    save(output/'trace.json',trace)
    recipe['trace_sha256']=sha(output/'trace.json')
    save_model(model.eval(),output/'candidate.nppaicode',recipe)
    save(output/'training.json',dict(recipe=recipe,model_sha256=sha(output/'candidate.nppaicode')))


def verify(source,directory,arm):
    record=json.loads((directory/'training.json').read_bytes());r=record['recipe']
    protocol=json.loads((ROOT/'evaluation/own-semantic-v3.json').read_bytes())
    if (sha(source)!=SOURCE or r['source_sha256']!=SOURCE or r['arm']!=arm or r['protocol']!=protocol
        or r['files']!=provenance() or r['banks_sha256']!=digest(records())
        or r['schedule_sha256']!=sha(directory/'schedule.json')
        or json.loads((directory/'schedule.json').read_bytes())!=schedule(protocol['updates'])
        or r['trace_sha256']!=sha(directory/'trace.json')
        or record['model_sha256']!=sha(directory/'candidate.nppaicode')):raise ValueError('Provenance mismatch')
    trace=json.loads((directory/'trace.json').read_bytes())
    if [r['step'] for r in trace]!=list(range(1,protocol['updates']+1)) or any(not math.isfinite(r['loss']) for r in trace):raise ValueError('Incomplete training')
    return record


def groups():
    data=banks()
    return dict(old_groups(),single_heldout=data['single_heldout'],composition_heldout=data['composition_heldout'])


def decision(arms):
    source=arms['source'];result={}
    for arm in ('control','contrastive'):
        data=arms[arm];reasons=[]
        for group,minimum in (('single_development',54),('composition_development',12),('composition_wording_development',12),('single_heldout',54),('composition_heldout',18)):
            if sum(r['passed'] and (r['assembled'] if 'composition' in group else True) for r in data[group])<minimum:reasons.append('below minimum: '+group)
        for group in old_groups():
            for old,new in zip(source[group],data[group]):
                if old['id']!=new['id']:raise ValueError('Retention identity mismatch')
                if old['passed'] and not new['passed']:reasons.append('lost '+old['id'])
        tasks=groups()['composition_heldout'];lookup={}
        for task,row in zip(tasks,data['composition_heldout']):
            lookup[(task['language'],tuple(task['graph']),task['id'].split('-')[-4])]=row['passed'] and row['assembled']
        paired=sum(bool(value and lookup.get((lang,(graph[1],graph[0]),natural),False)) for (lang,graph,natural),value in lookup.items())//2
        if paired<9:reasons.append('below 9/12 bidirectional composition pairs')
        result[arm]=dict(eligible_for_fresh_evaluation=not reasons,reasons=reasons,paired_passed=paired,promotion=False)
    return result


def measure(source,root,image):
    import re
    from own_code_validation import validate
    if not re.fullmatch('sha256:[0-9a-f]{64}',image):raise ValueError('Immutable isolated validator image required')
    training={arm:verify(source,root/arm,arm) for arm in ('control','contrastive')}
    if training['control']['recipe']['initialization_sha256']!=training['contrastive']['recipe']['initialization_sha256']:raise ValueError('Arms need identical initialization')
    report=dict(arms={},validator_image=image,training=training,promotion=False,complete=False)
    unique={digest([t['language'],t['answer'],t['cases']]):t for tasks in groups().values() for t in tasks}
    for task in unique.values():
        if validate(task['answer'],task,image)!=0 or validate(negative(task),task,image)!=1:raise RuntimeError('Validator reference controls failed')
    report['reference_controls']=len(unique)
    torch.set_num_threads(2)
    for arm in ('source','control','contrastive'):
        path=source if arm=='source' else root/arm/'candidate.nppaicode'
        backend=OwnCodeBackend(path);before=state_digest(backend.model);result={};report['arms'][arm]=result
        for group,tasks in groups().items():
            rows=[];result[group]=rows
            for task in tasks:
                output='';error=None
                try:
                    selected=IdentifierAssistedBackend(backend) if group=='v1_assisted_retention' else backend
                    response=selected.generate(GenerationRequest(**task['request']))
                    if response.model_id!='sha256:'+sha(path):raise RuntimeError('Wrong model identity')
                    output=response.output
                except (ValueError,RuntimeError) as exc:error=str(exc)
                status=1 if error or not output else validate(output,task,image)
                if status not in (0,1):raise RuntimeError('Validator infrastructure failed')
                rows.append(dict(id=task['id'],output=output,error=error,passed=status==0,
                                 assembled=assembled(output,task['language']) if 'composition' in group else False))
            print(arm,group,sum(r['passed'] for r in rows),len(rows),flush=True)
            save(root/'report.json',report)
        if before!=state_digest(backend.model):raise ValueError('Weights changed during readout')
    report['complete']=True;report['decision']=decision(report['arms']);save(root/'report.json',report)
    print(report['decision'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('train','measure'),required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=('control','contrastive'));p.add_argument('--image');a=p.parse_args()
    if a.phase=='train':
        if not a.arm:p.error('--arm required for train')
        train(a.source,a.output,a.arm)
    else:measure(a.source,a.output,a.image or '')
