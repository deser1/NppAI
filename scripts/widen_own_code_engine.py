"""Widen the own network while keeping head dimension and old paths initially.

RMS weights compensate changed channel averaging approximately (epsilon remains
unchanged). Logit parity is measured, not asserted as exact mathematical identity.
No external checkpoint or operation-specific parameters are introduced.
"""
import hashlib
import math
import torch
from own_code_engine import CodeModel,Config


def state_digest(model):
    return hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes() for p in model.parameters())).hexdigest()


def widen(source):
    c=source.config
    if (c.dim,c.hidden,c.heads,c.layers)!=(64,192,4,2):raise ValueError('This widening recipe expects the own v2 architecture')
    target=CodeModel(Config(dim=96,hidden=288,heads=6,layers=c.layers,context=c.context))
    scale=math.sqrt(c.dim/target.config.dim)
    with torch.no_grad():
        target.embedding.weight.zero_();target.embedding.weight[:,:c.dim].copy_(source.embedding.weight)
        target.output.weight[:,:c.dim].copy_(source.output.weight)
        target.norm.weight[:c.dim].copy_(source.norm.weight*scale)
        for old,new in zip(source.layers,target.layers):
            new.attn_norm.weight[:c.dim].copy_(old.attn_norm.weight*scale)
            new.ffn_norm.weight[:c.dim].copy_(old.ffn_norm.weight*scale)
            for block in range(3):
                new.qkv.weight[block*96:block*96+c.dim,:c.dim].copy_(old.qkv.weight[block*c.dim:(block+1)*c.dim])
            new.projection.weight.zero_();new.projection.weight[:c.dim,:c.dim].copy_(old.projection.weight)
            new.gate.weight[:c.hidden,:c.dim].copy_(old.gate.weight)
            new.up.weight[:c.hidden,:c.dim].copy_(old.up.weight)
            new.down.weight.zero_();new.down.weight[:c.dim,:c.hidden].copy_(old.down.weight)
    return target


def parity(source,target,examples):
    result=0.0;prefix_mismatches=0
    source.eval();target.eval()
    with torch.inference_mode():
        for tokens,position in examples:
            x=torch.tensor([tokens],dtype=torch.long)
            a,b=source(x),target(x)
            result=max(result,float((a-b).abs().max()))
            prefix_mismatches+=int(a[0,position].argmax()!=b[0,position].argmax())
    if result>0.001 or prefix_mismatches:raise ValueError('Widening failed the predeclared TRAIN-logit guard')
    return dict(max_absolute_logit_difference=result,first_completion_argmax_mismatches=prefix_mismatches,
                examples=len(examples),scope='TRAIN-only initialization check, not functional certification')
