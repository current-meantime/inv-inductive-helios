"""Common frozen and joint measurements. Keep one subject per reset and one commit per episode."""
from .common import *
from . import dense,readout,controls,native,teachers
from qn import n10_fit as fit,n10_measure as measure
import torch

def clean(d,domain,e,name,base,encode,joint):
    b='ac' if domain=='c' else 'ap'
    rows={}
    for trial in [e['clean'],*e['amb']]:
        for n in ([4,8,16,32,64] if trial['s']==0 else [16]):
            if not trial["s"] and n in (4,8):
                # Interleave the four quadrants for partial coverage.
                ix=list(np.arange(16).reshape(4,4).T.ravel())+list(range(16,192))
                trial={**e["clean"],**{k:[e["clean"][k][u] for u in ix] for k in ("rows","edges","nuisance","y")}}
            lines,y,m,nu=measure.case(b,e,trial,n)
            for axis in range(1 if trial['s'] else 2):
                key=f"{trial['s']}_{n}_{axis}"
                target=y[:,axis]
                if joint:
                    token=identity(name+key)
                    pred,_=measure.solve(d,lines,target,m,token,True,base,False,nu)
                else:
                    x=encode(lines)
                    pred=measure.fitted(x,target,m)[0].T
                rows[key]=np.vstack([pred,target[m:]])
    return rows

@torch.no_grad()
def price(d,j,encode):
    seed=fit.seed('M12-graphs',j['stream'],0)
    market=teachers.market(seed)
    a=np.repeat(market['c'],8);b=np.tile(market['m'],8)
    candidates=sorted(set(100+2*a))
    rows=[]
    for o in range(2):
        prompts=['Inventory. '+s+' Price:' for s in teachers.lines(3,o)]
        scores=np.stack([native.logits(d,[p]*8,[f' {v}.' for v in candidates]).cpu().numpy() for p in prompts])
        rows.append(scores)
    rng=np.random.default_rng(fit.seed('P3-independent',seed))
    targets=np.stack([a,b,-a,-b,np.repeat(rng.permutation(market['c']),8),np.tile(rng.permutation(market['m']),8)])
    return dict(logp=rows,candidates=candidates,targets=100+2*targets)

def run(j):
    d=dense.init(j)
    @torch.no_grad()
    def encode(texts):
        return torch.cat([fit.encode(d,texts[i:i+16]).cpu() for i in range(0,len(texts),16)]).numpy()
    root=W/'assay'
    if j['branch']=='online':
        controls.online_group(j,d,encode,parse(root/(j.get('domain','c')+'.json'))['market'])
        return 'sequential replay complete'
    for i,(name,ref) in enumerate(j['refs'].items()):
        if j['branch']=='Yeval' and ref:
            state=torch.load(verify(ref),map_location='cpu',weights_only=True,mmap=True)['weights']
            require(set(state)==set(d.base),'Y block mask')
            fit.activate(d)
            fit.reset(d,state)
        else:fit.activate(d,ref,joint=j['branch']=='joint')
        base=fit.drift(d)
        if j['branch']=='price':
            write_once(name+'.json',save_np(Path(name+'.npz'),**price(d,j,encode)))
            continue
        for t,domain in enumerate('cp'):
            bank=parse(root/(domain+'.json'))
            if j['branch']=='Yeval':
                cp=Path(name+domain+'-market.json')
                if not cp.exists():write_once(cp,save_np(cp.with_suffix('.npz'),**readout.markets(bank['market'],encode)))
            for n,v in enumerate(bank['market']):
                label=name+domain+str(n)
                cp=Path(label+'.json')
                if cp.exists():verify(parse(cp));continue
                seed=fit.seed('M12 controls',domain,n)
                rows={}
                if j['branch'] in ['joint','Yeval','clean']:
                    rows=clean(d,domain,bank['classification'][n],label,base,encode,j['branch']=='joint')
                if j['branch']=='D':rows['order']=controls.positional(encode,v,d)
                if j['branch']=='D' and domain=='p':rows['correction']=controls.correction(d,bank['classification'][n],encode)
                if j['branch']=='C':rows['equalization']=controls.transforms(encode,v,seed)
                if j['branch']=='F':rows['interaction'],rows['product']=controls.functional(encode,v,seed)
                if j['branch']=='F':rows['structural']=controls.structural(v)
                require(rows,'unsupported control')
                write_once(cp,save_np(cp.with_suffix('.npz'),**rows))
                tick((i*2+t)*128+n+1,len(j['refs'])*256,j['branch'])
    return 'control arrays sealed'
