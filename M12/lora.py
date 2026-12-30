"""M12 L projection adapters and drift-based calibration selection.

NeoX interleaves Q,K,V within heads. Split along that logical axis before
merging so each projection has its own independent rank budget. All matrices
use FP32. The factor multiplier is one because alpha equals rank.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

class Delta(nn.Module):
    def __init__(self, weight, rank, generator, heads=None):
        super().__init__()
        out, width=weight.shape
        self.heads=heads
        count=3 if heads else 1
        if weight.dtype!=torch.float32 or out%(count*(heads or 1)) or rank>min(out//count,width):
            raise ValueError('unsupported adapter dimensions or precision')
        self.A=nn.Parameter(torch.empty(count,rank,width,device=weight.device,dtype=torch.float32))
        self.B=nn.Parameter(weight.new_zeros(count,out//count,rank))
        nn.init.uniform_(self.A,-1/math.sqrt(width),1/math.sqrt(width),generator=generator)

    def delta(self):
        update=self.B@self.A
        if self.heads:
            update=update.reshape(3,self.heads,-1,self.A.size(-1)).transpose(0,1)
        return update.reshape(-1,self.A.size(-1))

    def forward(self, weight):
        return weight+self.delta()

def attach(trunk,rank,seed,blocks):
    """Attach only to a disposable pristine copy. Never alter the parent object."""
    trunk.requires_grad_(False)
    generator=torch.Generator(device=next(trunk.layers[blocks[0]].parameters()).device).manual_seed(seed)
    targets={}
    for i in blocks:
        layer=trunk.layers[i]
        neox=hasattr(layer,'attention') and hasattr(layer.attention,'query_key_value')
        names=(['attention.query_key_value','attention.dense','mlp.dense_h_to_4h','mlp.dense_4h_to_h']
               if neox else ['self_attn.'+p+'_proj' for p in 'qkvo']+['mlp.'+p+'_proj' for p in ('gate','up','down')])
        for name in names:
            module=layer.get_submodule(name)
            if not isinstance(module,nn.Linear) or parametrize.is_parametrized(module):
                raise ValueError('unexpected projection '+name)
            heads=trunk.config.num_attention_heads if name.endswith('query_key_value') else None
            delta=Delta(module.weight,rank,generator,heads)
            parametrize.register_parametrization(module,'weight',delta)
            targets[f'layers.{i}.{name}']=module
    trainable={id(p) for p in trunk.parameters() if p.requires_grad}
    if trainable!={id(p) for m in targets.values() for p in m.parametrizations.weight[0].parameters()}:
        raise ValueError('trainable mask')
    return targets

@torch.no_grad()
def measure(targets):
    rows={}
    for name,m in targets.items():
        w=m.parametrizations.weight
        d=w[0]
        rows[name]=dict(shape=list(w.original.shape),rank=d.A.size(1),parameters=d.A.numel()+d.B.numel(),
                        norm=float(d.delta().norm()),base=float(w.original.norm()))
    return rows

@torch.no_grad()
def merge(targets):
    for m in targets.values():
        parametrize.remove_parametrizations(m,'weight',leave_parametrized=True)

def choose(reference,trials):
    """Require both replicates. None denotes a recorded safety failure."""
    rates=[1e-5,3e-5,1e-4,3e-4]
    if set(trials)!=set(rates) or any(len(v)!=2 for v in [reference,*trials.values()]):
        raise ValueError('incomplete calibration')
    def score(v):
        if not np.all(np.isfinite(v)) or min(v)<=0:
            raise ValueError('invalid relative norm')
        return np.median(np.log(v))
    base=score(reference)
    good=[(abs(score(v)-base),rate) for rate,v in trials.items() if None not in v]
    if not good:
        raise ValueError('no stable calibration')
    return min(good)[1]

def test():
    import copy
    from types import SimpleNamespace
    torch.manual_seed(122)
    for fused in [True,False]:
        trunk=nn.Module()
        trunk.config=SimpleNamespace(num_attention_heads=4)
        layer=nn.Module()
        trunk.layers=nn.ModuleList([layer])
        layer.mlp=nn.Module()
        if fused:
            layer.attention=nn.Module()
            layer.attention.query_key_value=nn.Linear(16,48)
            layer.attention.dense=nn.Linear(16,16)
            layer.mlp.dense_h_to_4h=nn.Linear(16,64)
            layer.mlp.dense_4h_to_h=nn.Linear(64,16)
        else:
            layer.self_attn=nn.Module()
            for name in 'qkvo':
                setattr(layer.self_attn,name+'_proj',nn.Linear(16,8 if name in 'kv' else 16))
            for name in ['up','down','gate']:
                setattr(layer.mlp,name+'_proj',nn.Linear(16,16))
        original=copy.deepcopy(trunk)
        mods=attach(trunk,4,125,[0])
        inputs={k:torch.randn(5,m.in_features) for k,m in mods.items()}
        for k,m in mods.items():
            x=inputs[k]
            assert torch.equal(m(x),original.get_submodule(k)(x))
            m(x).square().sum().backward()
            assert m.parametrizations.weight[0].B.grad.norm()>0
        torch.optim.AdamW([p for p in trunk.parameters() if p.requires_grad]).step()
        assert all(r['norm']>0 for r in measure(mods).values())
        other=copy.deepcopy(original)
        restored=attach(other,4,127,[0])
        other.load_state_dict(trunk.state_dict())
        merge(restored)
        for k,m in mods.items():
            assert torch.equal(m(inputs[k]),restored[k](inputs[k]))
            if k.endswith('query_key_value'):
                d=m.parametrizations.weight[0]
                for i in range(3):
                    torch.testing.assert_close(d.delta().view(4,3,4,16)[:,i].reshape(16,16),d.B[i]@d.A[i])
    assert choose([1,1],{1e-5:[None,None],3e-5:[1,1],1e-4:[1,1],3e-4:[4,4]})==3e-5
    print('CPU adapter, reset, gradient, merge and calibration fixtures passed')

if __name__=='__main__':test()
