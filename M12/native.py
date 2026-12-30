"""T full continuation scoring and independent last-two-block resets. No price labels in descriptors."""
from .common import *
from . import dense,readout
from qn import n10_fit as fit
from qn11_market.design import make
import torch,itertools

def logits(d,prompts,answers):
    seq=[d.tok.encode(p+v,add_special_tokens=False) for p,v in zip(prompts,answers,strict=True)]
    prefix=[d.tok.encode(p,add_special_tokens=False) for p in prompts]
    require(all(s[:len(p)]==p and len(s)>len(p) for s,p in zip(seq,prefix)),'native boundary')
    x=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seq],batch_first=True).cuda()
    h=d.trunk(input_ids=x,use_cache=False).last_hidden_state
    return torch.stack([torch.log_softmax(h[i,len(p)-1:len(s)-1]@d.head.weight.T,-1).gather(1,x[i,len(p):len(s),None]).sum() for i,(s,p) in enumerate(zip(seq,prefix))])

def task(v,order):
    lines=readout.sentences(v,order)
    ids=np.array(v['twins'])@np.array([8,1])
    a,b=np.repeat(v['a'],8),np.tile(v['b'],8)
    require(np.array_equal(a[ids[:8]],b[ids[:8]]),'different support')
    return lines,ids,100+2*a,100+2*b

@torch.no_grad()
def icl(d,v,seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for order in range(2):
        lines,ids,a,b=task(v,order)
        s,q=ids[:8],ids[16:]
        pairs=list(itertools.combinations(q,2))
        for agree in [True,False]:
            options=[(i,k) for i,k in pairs if np.sign(a[i]-a[k])*np.sign(b[i]-b[k])==(1 if agree else -1)]
            i,k=options[int(rng.integers(len(options)))]
            shuffled=rng.permutation(a[s])
            for mode,prices in enumerate([a[s],[],shuffled,200-a[s]]):
                context=''.join(f'{lines[t]} Price: {z}.\n' for t,z in zip(s,prices))
                for named,swap,invert,reverse in itertools.product(range(2),repeat=4):
                    labels=(('Mira','Noel') if named else ('A','B'))[::1-2*swap]
                    items=[f'{l}: {lines[t]}\n' for l,t in zip(labels,(i,k))]
                    p=context+''.join(items[::1-2*reverse])+f"Which is worth {['more','less'][invert]}? Answer:"
                    z=logits(d,[p,p],[' '+l for l in labels]).cpu().numpy()
                    rows.append([order,agree,mode,named,swap,invert,reverse,i,k,a[i]-a[k],b[i]-b[k],*z])
    return np.array(rows)

def adapt(d,v,lr,steps):
    lines,ids,a,b=task(v,0)
    s=ids[:8]
    prices=sorted(set(a.tolist()))
    params=[p for layer in d.trunk.layers[-2:] for p in layer.parameters()]
    initial=[p.detach().clone() for p in params]
    d.trunk.requires_grad_(False)
    for p in params:p.requires_grad_(True)
    base=fit.drift(d)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.,foreach=False)
    try:
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            loss=-logits(d,[lines[k]+' Price:' for k in s],[f' {a[k]}.' for k in s]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            if i==0 or (i+1)%5==0 or i+1==steps:
                delta=fit.drift(d)-base
                if not np.isfinite(delta).all() or max(delta)>.1:return None
        with torch.no_grad():
            prompts=readout.sentences(v,1,1)
            scores=np.stack([logits(d,[p+' Price:']*len(prices),[f' {z}.' for z in prices]).cpu().numpy() for p in prompts])
            pred=torch.tensor(scores).softmax(-1).numpy()@prices
            i,k=np.triu_indices(8,1)
            rank=(.5+.5*np.sign((pred[s[i]]-pred[s[k]])*(a[s[i]]-a[s[k]]))).mean()
            return dict(rank=rank,scores=scores,pred=pred,candidates=prices)
    finally:
        with torch.no_grad():
            for p,z in zip(params,initial):p.copy_(z);p.grad=None
            require(all(torch.equal(p,z) for p,z in zip(params,initial)),'T reset')

def run(j):
    d=dense.init(j)
    if j['branch']=='Tcal':
        development(d,j)
        scores=[]
        for i,(steps,lr) in enumerate(itertools.product([4,12,24],[1e-6,3e-6,1e-5])):
            ranks=[]
            for n in range(16):
                f=Path(f'dev-{i}-{n}.json')
                if not f.exists():
                    row=adapt(d,make(['Tdev',j['model']],'c',n),lr,steps)
                    write_once(f,dict(rank=None if row is None else row['rank']))
                ranks.append(parse(f)['rank'])
                tick(i*16+n+1,144,'native development')
            if None not in ranks:scores.append([float(np.mean(ranks)),steps,lr])
        if not scores:return 'held: no stable rate'
        top=max(scores)[0]
        _,steps,lr=min((r for r in scores if r[0]>=top-.01),key=lambda r:r[1:])
        write_once('rate.json',dict(scores=scores,steps=steps,lr=lr))
        return 'native calibration sealed'
    rate=parse(W/j['dep']/'rate.json')
    for i,(name,ref) in enumerate(j['refs'].items()):
        fit.activate(d,ref)
        for n in range(32):
            f=Path(f'{name}-{n}.json')
            if f.exists():continue
            v=make(['Ttest',j['entropy']],'c',n)
            obs=icl(d,v,fit.seed('T',n))
            row=adapt(d,v,rate['lr'],rate['steps'])
            write_once(f,dict(safe=row is not None,raw=save_np(f.with_suffix('.npz'),icl=obs,**(row or {}))))
            tick(i*32+n+1,len(j['refs'])*32,'native')
    return 'native measurements closed'

def development(d,j):
    # Independent pristine competence. ICL failure never gates supervised fits.
    scores=[]
    for n in range(16):
        file=Path(f'icl-dev-{n}.json')
        if not file.exists():
            obs=icl(d,make(['T-icl-development',j['model']],'c',n),fit.seed('icl-dev',n))
            write_once(file,save_np(file.with_suffix('.npz'),obs=obs))
        with np.load(verify(parse(file))) as f:obs=f['obs']
        acc=.5+.5*np.sign((obs[:,-2]-obs[:,-1])*obs[:,9]*(1-2*obs[:,5]))
        scores.append([acc[(obs[:,1]==1)&(obs[:,2]==m)].mean() for m in (0,2)])
    a,b=np.mean(scores,0)
    write_once('competence.json',dict(scores=scores,passed=bool(a>=.75 and a-b>=.10)))
