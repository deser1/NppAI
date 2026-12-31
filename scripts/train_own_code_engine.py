"""Train NppAI's own multilingual engine from random weights, then freeze/read out.

No foreign checkpoint, teacher model, exposed-evaluation optimization or runtime
reference fallback. The authored curriculum is intentionally narrow.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.own_code_data import banks,digest
from own_code_engine import BOS,EOS,PAD,CodeModel,Config,OwnCodeBackend,prompt_bytes,save_model
from model_backends import GenerationRequest

FILES=('own_code_engine.py','scripts/own_code_data.py','scripts/train_own_code_engine.py')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def sample(row,context):
    prefix=[BOS]+list(prompt_bytes(GenerationRequest(**row['request'])))
    tokens=prefix+list(row['answer'].encode())+[EOS]
    if len(tokens)>context:raise ValueError('Training example exceeds context; truncation forbidden')
    import torch
    x=torch.tensor(tokens[:-1]);y=torch.tensor(tokens[1:]);y[:len(prefix)-1]=-100
    return x,y


def train(output,updates=2048):
    import torch
    from torch.nn import functional as F
    if output.exists():raise ValueError('Use a new output directory; checkpoint freeze is immutable')
    if updates!=2048:raise ValueError('This initial pilot has a fixed 2048-update budget')
    seed=131
    torch.manual_seed(seed);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    train,dev=banks()
    model=CodeModel(Config())
    initialization=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    examples=[sample(row,model.config.context) for row in train]
    rng=random.Random(seed)
    schedule=[rng.sample(range(len(examples)),16) for _ in range(updates)]
    output.mkdir(parents=True)
    save(output/'schedule.json',schedule)
    recipe=dict(initialization='random; no pretrained model',seed=seed,updates=updates,batch_size=16,
                train_sha256=digest(train),development_sha256=digest(dev),train_count=len(train),development_count=len(dev),
                initialization_state_sha256=initialization,source_sha256={f:sha(ROOT/f) for f in FILES},
                schedule_sha256=sha(output/'schedule.json'),torch=torch.__version__,promotion=False,
                optimizer=dict(name='AdamW',betas=[0.9,0.999],eps=1e-8,weight_decay=0.01,gradient_clip=1.0),
                learning_rate='32-step warmup to .001, cosine decay to .0001')
    save(output/'recipe.json',recipe)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    trace=[];start=time.monotonic()
    for step,indices in enumerate(schedule):
        batch=[examples[i] for i in indices]
        x=torch.nn.utils.rnn.pad_sequence([r[0] for r in batch],batch_first=True,padding_value=PAD)
        y=torch.nn.utils.rnn.pad_sequence([r[1] for r in batch],batch_first=True,padding_value=-100)
        rate=.001*(step+1)/32 if step<32 else .0001+.0009*(1+math.cos(math.pi*(step-32)/(updates-32)))/2
        for group in opt.param_groups:group['lr']=rate
        losses=F.cross_entropy(model(x).transpose(1,2),y,ignore_index=-100,reduction='none')
        loss=(losses.sum(1)/(y!=-100).sum(1)).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        trace.append(dict(step=step+1,loss=float(loss.detach()),learning_rate=rate))
        if step%128==0:print(step+1,updates,trace[-1]['loss'],flush=True)
    save(output/'trace.json',trace)
    recipe.update(trace_sha256=sha(output/'trace.json'),elapsed_seconds=time.monotonic()-start)
    save_model(model.eval(),output/'candidate.nppaicode',recipe)
    save(output/'training.json',dict(recipe=recipe,model_sha256=sha(output/'candidate.nppaicode')))


def measure(output,image=None):
    import torch
    torch.set_num_threads(2)
    model=OwnCodeBackend(output/'candidate.nppaicode')
    training=json.loads((output/'training.json').read_bytes())
    if (model.model_id!='sha256:'+training['model_sha256']
        or training['recipe']['source_sha256']!={f:sha(ROOT/f) for f in FILES}):raise ValueError('Frozen provenance changed')
    train,dev=banks()
    if digest(train)!=training['recipe']['train_sha256'] or digest(dev)!=training['recipe']['development_sha256']:
        raise ValueError('Dataset changed after freeze')
    probes=[next(r for r in train if r['language']==l and r['operation']==o) for l in ('python','javascript','cpp') for o in ('add','subtract','multiply','maximum')]
    report=dict(model_sha256=training['model_sha256'],training_sha256=sha(output/'training.json'),validator_image=image,
                scope='Correlated exposed development of four integer operations, not general code competence.',groups={},promotion=False)
    if image:
        from own_code_validation import validate
        for row in probes+dev:
            if validate(row['answer'],row,image)!=0:raise RuntimeError('Reference/container failure: '+row['id'])
            wrong=row['answer'].replace('return ', 'return 0 * ',1)
            if validate(wrong,row,image)!=1:raise RuntimeError('Negative control failure: '+row['id'])
    for group,rows in (('training_probes',probes),('development',dev)):
        results=[]
        for row in rows:
            text='';error=None;status=None
            try:text=model.generate(GenerationRequest(**row['request'])).output
            except (ValueError,RuntimeError,UnicodeError) as exc:error=str(exc)
            if image:
                status=1 if error else validate(text,row,image)
                if status not in (0,1):raise RuntimeError('Validator infrastructure failed')
            results.append(dict(id=row['id'],language=row['language'],request=row['request'],output=text,error=error,
                                output_sha256=hashlib.sha256(text.encode()).hexdigest(),exact=text==row['answer'],functional_status=status))
        report['groups'][group]=results
        print(group,[(l,sum(x['exact'] for x in results if x['language']==l)) for l in ('python','javascript','cpp')],flush=True)
        save(output/'report.json',report)
    if sha(output/'candidate.nppaicode')!=training['model_sha256']:raise ValueError('Model bytes changed')
    report['complete']=True
    report['status']='measured' if image else 'not_functionally_measured'
    save(output/'report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('train','measure'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image')
    a=parser.parse_args()
    if a.phase=='train':train(a.output)
    else:measure(a.output,a.image)
