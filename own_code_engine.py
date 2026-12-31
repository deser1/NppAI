"""NppAI's own byte-level code model. Random initialization, never foreign weights.

RoPE multi-head causal attention + RMSNorm + SwiGLU. PyTorch supplies tensor
operations only. This engine has no corpus lookup, code templates or execution.
"""
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS, VOCAB = 256, 257, 258, 259
LANGUAGES = ('python', 'javascript', 'cpp')


@dataclass(frozen=True)
class Config:
    dim: int = 64
    hidden: int = 192
    heads: int = 4
    layers: int = 2
    context: int = 1024

    def validate(self):
        if any(type(x) is not int for x in asdict(self).values()):
            raise ValueError('Model dimensions must be integers')
        if (not 16 <= self.dim <= 512 or not 16 <= self.hidden <= 2048
                or not 1 <= self.heads <= 16 or self.dim % self.heads
                or (self.dim // self.heads) % 2 or not 1 <= self.layers <= 12
                or not 128 <= self.context <= 8192):
            raise ValueError('Unsupported code-engine architecture')


def rotary(x):
    length, width = x.shape[-2:]
    frequency = 1.0 / (10000 ** (torch.arange(0,width,2,device=x.device,dtype=torch.float32)/width))
    angle = torch.outer(torch.arange(length,device=x.device),frequency)
    cos,sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    even,odd=x[...,0::2],x[...,1::2]
    return torch.stack((even*cos-odd*sin,even*sin+odd*cos),dim=-1).flatten(-2)


class Layer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.heads=c.heads
        self.attn_norm=nn.RMSNorm(c.dim,eps=1e-5)
        self.qkv=nn.Linear(c.dim,3*c.dim,bias=False)
        self.projection=nn.Linear(c.dim,c.dim,bias=False)
        self.ffn_norm=nn.RMSNorm(c.dim,eps=1e-5)
        self.gate=nn.Linear(c.dim,c.hidden,bias=False)
        self.up=nn.Linear(c.dim,c.hidden,bias=False)
        self.down=nn.Linear(c.hidden,c.dim,bias=False)

    def forward(self,x):
        batch,length,dim=x.shape
        q,k,v=self.qkv(self.attn_norm(x)).chunk(3,dim=-1)
        q,k,v=[a.view(batch,length,self.heads,dim//self.heads).transpose(1,2) for a in (q,k,v)]
        attention=F.scaled_dot_product_attention(rotary(q),rotary(k),v,is_causal=True,dropout_p=0.0)
        x=x+self.projection(attention.transpose(1,2).contiguous().view(batch,length,dim))
        y=self.ffn_norm(x)
        return x+self.down(F.silu(self.gate(y))*self.up(y))


class CodeModel(nn.Module):
    def __init__(self,config=Config()):
        super().__init__()
        config.validate()
        self.config=config
        self.embedding=nn.Embedding(VOCAB,config.dim)
        self.layers=nn.ModuleList(Layer(config) for _ in range(config.layers))
        self.norm=nn.RMSNorm(config.dim,eps=1e-5)
        self.output=nn.Linear(config.dim,VOCAB,bias=False)

    def forward(self,tokens):
        if not 0 < tokens.shape[-1] <= self.config.context:
            raise ValueError('Prompt/output exceeds code-engine context; no silent truncation')
        x=self.embedding(tokens)
        for layer in self.layers:x=layer(x)
        return self.output(self.norm(x))


def prompt_bytes(payload):
    language='python'
    prompt=payload.prompt
    marker=re.match(r'@language\s+(\S+)\s*\n',prompt)
    if marker:
        language=marker[1]
        if language not in LANGUAGES:raise ValueError('Unsupported measured language: '+language)
        prompt=prompt[marker.end():]
    text='[LANGUAGE]: '+language+'\n[USER]: '+prompt+'\n'
    if payload.context:text+='[CONTEXT]: '+payload.context+'\n'
    return (text+'[AI]:\n'+payload.assistant_prefix).encode('utf-8')


def save_model(model,path,training):
    path=Path(path)
    if path.exists():raise ValueError('Refusing to overwrite a frozen checkpoint')
    raw=io.BytesIO()
    torch.save(model.state_dict(),raw)
    weights=raw.getvalue()
    manifest=dict(version=1,architecture='nppai-code-rope-v1',tokenizer='utf8-bytes-259-v1',
                  config=asdict(model.config),weights_sha256=hashlib.sha256(weights).hexdigest(),training=training)
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'x',zipfile.ZIP_STORED) as archive:
        archive.writestr('manifest.json',json.dumps(manifest,sort_keys=True))
        archive.writestr('weights.pt',weights)


def load_model(path):
    raw=Path(path).read_bytes()
    if len(raw)>256*1024*1024:raise ValueError('Code checkpoint too large')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sorted(archive.namelist())!=['manifest.json','weights.pt']:
            raise ValueError('Unexpected checkpoint contents')
        if archive.getinfo('manifest.json').file_size>65536 or archive.getinfo('weights.pt').file_size>256*1024*1024:
            raise ValueError('Checkpoint payload exceeds limits')
        manifest=json.loads(archive.read('manifest.json'))
        weights=archive.read('weights.pt')
    if (manifest['version']!=1 or manifest['architecture']!='nppai-code-rope-v1'
        or manifest['tokenizer']!='utf8-bytes-259-v1'
        or hashlib.sha256(weights).hexdigest()!=manifest['weights_sha256']):
        raise ValueError('Invalid code-engine checkpoint identity')
    model=CodeModel(Config(**manifest['config']))
    state=torch.load(io.BytesIO(weights),map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('Nonfinite weights')
    return model.eval(),manifest,'sha256:'+hashlib.sha256(raw).hexdigest()


class OwnCodeBackend:
    """Strict UTF-8 bytes + EOS. No answer lookup, templates or decoder repair."""
    def __init__(self,path):
        self.model,self.manifest,self.model_id=load_model(path)
        self.context_bytes=self.model.config.context-1

    @torch.inference_mode()
    def generate(self,payload):
        from model_backends import GenerationResponse
        tokens=[BOS]+list(prompt_bytes(payload))
        if len(tokens)+payload.max_new_tokens>self.model.config.context:
            raise ValueError('Task plus requested output exceeds model context; shorten context or token budget')
        output=bytearray(payload.assistant_prefix.encode())
        for count in range(1,payload.max_new_tokens+1):
            logits=self.model(torch.tensor([tokens],dtype=torch.long))[0,-1].clone()
            if not torch.isfinite(logits).all():raise RuntimeError('Nonfinite code logits')
            logits[PAD]=logits[BOS]=-torch.inf
            token=int(logits.argmax())
            if token==EOS:
                code=output.decode('utf-8',errors='strict')
                if not code.strip():raise ValueError('Model generated an empty answer')
                return GenerationResponse(model_id=self.model_id,output=code,generated_tokens=count,finish_reason='eos')
            output.append(token);tokens.append(token)
        raise ValueError('Model output is incomplete: no EOS within token budget')
