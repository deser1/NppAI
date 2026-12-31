"""Paired TRAIN-only argument-diversity intervention; no production promotion.

Uses the unchanged production decoder. Generated code is data; Docker is required
for functional status. Exposed development is not independent evaluation.
"""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import neutral_binding_training as prior
from scripts.binding_diversity_data import ARGUMENT_PAIRS, renamed, training_views
from scripts.neutral_binding_data import digest
from scripts.audit_binding_failures import classify

MANIFEST = ROOT/'evaluation/binding-diversity-v1.json'
ARMS = ('jitter_control', 'diverse_arguments')
FILES = ('scripts/binding_diversity_training.py', 'scripts/binding_diversity_data.py',
         'scripts/neutral_binding_data.py', 'scripts/neutral_binding_training.py',
         'scripts/check_dense_runtime_parity.py', 'scripts/factorial_repair.py',
         'scripts/training_repro.py', 'train_nppai.py', 'sandbox_validate.py',
         'model_backends.py', 'python_function_decoding.py',
         'evaluation/function-body-v1/train.json')


def load_manifest():
    m = json.loads(MANIFEST.read_bytes())
    if m['training_sha256'] != digest(training_views()) or m['argument_pairs'] != list(map(list, ARGUMENT_PAIRS)):
        raise ValueError('Frozen TRAIN bank changed')
    return m


def draws(m):
    rng = random.Random(m['seed'])
    # Auxiliary choices are identical between arms and do not alter replay draws.
    return [dict(original=rng.sample(range(96), 2), factorial=rng.sample(range(532), 2),
                 bodies=rng.sample(range(144), 4), shifts=[rng.choice((0,8,16)) for _ in range(4)],
                 aliases=[rng.randrange(len(ARGUMENT_PAIRS)) for _ in range(4)])
            for _ in range(m['updates'])]


def train(source, output):
    import torch
    import torch.nn.functional as F
    from scripts.check_dense_runtime_parity import load_weights, torch_model
    from scripts.training_repro import state_digest
    from train_nppai import export_to_bin
    m = load_manifest()
    if prior.sha(source) != prior.SOURCE:
        raise ValueError('Wrong published source')
    if output.exists():
        raise ValueError('Use a new output directory; frozen candidates cannot be overwritten')
    torch.set_num_threads(2)
    torch.manual_seed(m['seed'])
    torch.use_deterministic_algorithms(True)
    initial = torch_model(load_weights(source))
    for layer in initial.modules():
        if isinstance(layer, torch.nn.RMSNorm): layer.eps = 1e-5
    before = state_digest(initial)
    old = [prior.samples(r, initial.max_seq_len, 0) for r in prior.original_rows()]
    fact = [prior.samples(r, initial.max_seq_len, 256) for r in prior.factorial_data()[0]]
    bank = training_views()
    samples = {}
    for arm in ARMS:
        for i, row in enumerate(bank):
            pairs = range(len(ARGUMENT_PAIRS)) if arm == 'diverse_arguments' else (0,)
            for alias in pairs:
                for shift in (0,8,16):
                    changed = renamed(row, ARGUMENT_PAIRS[alias]) if arm == 'diverse_arguments' else copy.deepcopy(row)
                    changed['request']['prompt'] = ' '*shift + changed['request']['prompt']
                    samples[arm,i,alias,shift] = prior.samples(changed, initial.max_seq_len, 256)
    schedule = draws(m)
    output.mkdir(parents=True)
    prior.save(output/'schedule.json', schedule)
    record = dict(manifest_sha256=prior.sha(MANIFEST), source_sha256=prior.SOURCE,
                  files={f:prior.sha(ROOT/f) for f in FILES}, schedule_sha256=prior.sha(output/'schedule.json'),
                  runtime=dict(torch=torch.__version__), arms={}, initialization_unchanged=False)
    for arm in ARMS:
        model = copy.deepcopy(initial).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=m['learning_rate'], betas=(0.9,0.999), eps=1e-8, weight_decay=0.01)
        trace = []
        start = time.monotonic()
        for index, draw in enumerate(schedule):
            batch = [old[i] for i in draw['original']] + [fact[i] for i in draw['factorial']]
            batch += [samples[arm,i,a if arm=='diverse_arguments' else 0,s]
                      for i,a,s in zip(draw['bodies'],draw['aliases'],draw['shifts'])]
            x = torch.nn.utils.rnn.pad_sequence([s[0] for s in batch], batch_first=True)
            y = torch.nn.utils.rnn.pad_sequence([s[1] for s in batch], batch_first=True, padding_value=-100)
            losses = F.cross_entropy(model(x).transpose(1,2), y, ignore_index=-100, reduction='none')
            loss = (losses.sum(1)/(y!=-100).sum(1)).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            trace.append(dict(step=index+1,loss=float(loss.detach())))
            if index%128 == 0: print(arm,index+1,len(schedule),trace[-1]['loss'],flush=True)
        folder = output/arm
        prior.save(folder/'trace.json', trace)
        export_to_bin(model.eval(),str(folder/'candidate.nppai'))
        record['arms'][arm] = dict(model_sha256=prior.sha(folder/'candidate.nppai'),
                                  trace_sha256=prior.sha(folder/'trace.json'), elapsed_seconds=time.monotonic()-start)
        prior.save(output/'training.json',record)
    record['initialization_unchanged'] = state_digest(initial)==before and prior.sha(source)==prior.SOURCE
    if not record['initialization_unchanged']: raise ValueError('Source mutated')
    prior.save(output/'training.json',record)


def verify_training(source, directory):
    m = load_manifest()
    t = json.loads((directory/'training.json').read_bytes())
    if (prior.sha(source)!=prior.SOURCE or t['manifest_sha256']!=prior.sha(MANIFEST)
        or t['files']!={f:prior.sha(ROOT/f) for f in FILES} or not t['initialization_unchanged']
        or t['schedule_sha256']!=prior.sha(directory/'schedule.json')
        or json.loads((directory/'schedule.json').read_bytes())!=draws(m) or set(t['arms'])!=set(ARMS)):
        raise ValueError('Training provenance mismatch')
    for arm in ARMS:
        folder = directory/arm
        if prior.sha(folder/'candidate.nppai')!=t['arms'][arm]['model_sha256'] or prior.sha(folder/'trace.json')!=t['arms'][arm]['trace_sha256']:
            raise ValueError('Frozen candidate or trace changed')
        trace = json.loads((folder/'trace.json').read_bytes())
        if [r['step'] for r in trace]!=list(range(1,m['updates']+1)) or any(not __import__('math').isfinite(r['loss']) for r in trace):
            raise ValueError('Incomplete training')
    return t


def decision(report):
    if not report['validator_image']:
        return dict(status='not_measured',promotion=False,eligible_for_fresh_evaluation=False)
    arms=report['arms']
    tasks=prior.groups()['development']
    primary={t['id'] for t in tasks if t['primary']}
    def passes(arm):
        return sum(r['id'] in primary and r['functional_status']==0 for r in arms[arm]['groups']['development'])
    reasons=[]
    n=passes('diverse_arguments')
    if n<12: reasons.append('primary development minimum 12/24 not reached')
    if n<=max(passes('source'),passes('jitter_control')): reasons.append('no strict improvement over both baselines')
    for group in ('original','factorial'):
        source=arms['source']['groups'][group]
        candidate=arms['diverse_arguments']['groups'][group]
        if [r['id'] for r in source]!=[r['id'] for r in candidate]: raise ValueError('Retention rows missing')
        for a,b in zip(source,candidate):
            hit=lambda r:r['metrics']['exact'] if group=='original' else r['functional_status']==0
            if hit(a) and not hit(b): reasons.append('lost '+group+' hit: '+a['id'])
    return dict(status='rejected' if reasons else 'development_gate_passed',reasons=reasons,
                promotion=False,eligible_for_fresh_evaluation=not reasons)


def control_rows(tasks):
    rows=[renamed(r,p) for r in training_views() for p in ARGUMENT_PAIRS]+tasks['development']+tasks['factorial']
    unique={}
    for r in rows:
        unique.setdefault(digest([r['answer'],r['cases']]),r)
    return list(unique.values())


def measure(source,directory,image=None):
    from model_backends import DenseLocalBackend, GenerationRequest
    from scripts.evaluate_released_model import weights_sha
    t=verify_training(source,directory)
    if image and not __import__('re').fullmatch('sha256:[0-9a-f]{64}',image): raise ValueError('Immutable Docker image required')
    report=dict(training_sha256=prior.sha(directory/'training.json'),validator_image=image,controls=None,arms={},complete=False)
    tasks=prior.groups()
    if image:
        import sandbox_validate
        positive=[];negative=[]
        # Every diverse TRAIN target is also checked; correct renaming is not assumed.
        controls=control_rows(tasks)
        for row in controls:
            status,diagnostic=sandbox_validate.validate(row['answer'],'tests',row['cases'],image)
            if status!=0: raise RuntimeError('Reference control failure '+row['id']+': '+diagnostic)
            positive.append(status)
        for row in tasks['development']+tasks['factorial']:
            status,diagnostic=sandbox_validate.validate('def '+row['function']+'(*args, **kwargs):\n return None\n','tests',row['cases'],image)
            if status!=1: raise RuntimeError('Negative control failure: '+diagnostic)
            negative.append(status)
        report['controls']=dict(positive=positive,negative=negative)
    for arm in ('source',)+ARMS:
        path=source if arm=='source' else directory/arm/'candidate.nppai'
        backend=DenseLocalBackend(str(path),prompt_bytes=256,python_functions=True)
        before=weights_sha(backend)
        data=dict(model_sha256=prior.sha(path),groups={},summary={})
        report['arms'][arm]=data
        for group,bank in tasks.items():
            rows=[]
            for row in bank:
                text='';error=None;status=None;diagnostic='Not executed'
                try:
                    response=backend.generate(GenerationRequest(**row['request']))
                    if response.model_id!='sha256:'+data['model_sha256']: raise RuntimeError('Model identity mismatch')
                    text=response.output
                except (ValueError,RuntimeError) as exc: error=str(exc)
                if image and group in ('development','factorial'):
                    if error or not text.strip(): status,diagnostic=1,error or 'Empty candidate'
                    else:
                        status,diagnostic=sandbox_validate.validate(text,'tests',row['cases'],image)
                        if status not in (0,1): raise RuntimeError('Validator infrastructure: '+diagnostic)
                rows.append(dict(id=row['id'],request=row['request'],output=text,output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                 metrics=prior.score(text,row),binding=classify(text),error=error,functional_status=status,diagnostics=diagnostic))
            data['groups'][group]=rows
            data['summary'][group]=prior.summary(rows)
            prior.save(directory/'report.json',report)
            print(arm,group,data['summary'][group],flush=True)
        data['weights_unchanged']=weights_sha(backend)==before and prior.sha(path)==data['model_sha256']
        if not data['weights_unchanged']: raise ValueError('Model changed during readout')
    verify_training(source,directory)
    report['complete']=True
    report['decision']=decision(report)
    audit_report(source,directory,report)
    prior.save(directory/'report.json',report)
    return report


def audit_report(source,directory,report):
    training=verify_training(source,directory)
    expected=prior.groups()
    if report['training_sha256']!=prior.sha(directory/'training.json') or not report['complete'] or set(report['arms'])!=set(('source',)+ARMS):
        raise ValueError('Incomplete readout')
    image=report['validator_image']
    if image:
        if report['controls']!=dict(positive=[0]*len(control_rows(expected)),negative=[1]*(len(expected['development'])+len(expected['factorial']))):
            raise ValueError('Missing Docker controls')
    elif report['controls'] is not None:
        raise ValueError('Unmeasured controls cannot pass')
    for arm,data in report['arms'].items():
        model_sha=prior.SOURCE if arm=='source' else training['arms'][arm]['model_sha256']
        if data['model_sha256']!=model_sha or not data['weights_unchanged'] or set(data['groups'])!=set(expected):
            raise ValueError('Model identity or readout groups changed')
        for group,tasks in expected.items():
            rows=data['groups'][group]
            if [r['id'] for r in rows]!=[r['id'] for r in tasks]: raise ValueError('Omitted or reordered rows')
            for row,task in zip(rows,tasks):
                if (row['request']!=task['request'] or row['metrics']!=prior.score(row['output'],task)
                    or row['binding']!=classify(row['output'])
                    or row['output_sha256']!=hashlib.sha256(row['output'].encode()).hexdigest()):
                    raise ValueError('Raw output or score mismatch')
                measured=bool(image and group in ('development','factorial'))
                if measured and (type(row['functional_status']) is not int or row['functional_status'] not in (0,1)):
                    raise ValueError('Functional readout missing')
                if not measured and row['functional_status'] is not None: raise ValueError('Unmeasured task cannot pass')
                if row['error'] and row['functional_status']==0: raise ValueError('Generation failure cannot pass')
            if data['summary'][group]!=prior.summary(rows): raise ValueError('Summary mismatch')
    if report['arms']['source']['summary']['original']['exact']!=96: raise ValueError('Source retention baseline changed')
    if report['decision']!=decision(report): raise ValueError('Decision hides failures')
    return True


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('train','measure','verify-training','audit'),required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image')
    a=parser.parse_args()
    if a.phase=='train': train(a.source,a.output)
    elif a.phase=='measure': measure(a.source,a.output,a.image)
    elif a.phase=='audit': audit_report(a.source,a.output,json.loads((a.output/'report.json').read_bytes()))
    else: verify_training(a.source,a.output)
