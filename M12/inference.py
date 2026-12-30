"""Decode only after all blinded assay commitments. Missing required groups retain p=1."""
from .common import *
from qn11_market.recompute import flips
import collections

def holm(p):
    p=np.asarray(p)
    order=p.argsort()
    result=np.empty(len(p))
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result

def summarize(groups,n,rosters):
    require(len(groups)<=n,'group overflow')
    if not groups:return dict(n=0,expected=n,p=1)
    raw={k:float(v.mean()) for k,v in groups.items()}
    keys=list(groups)
    x=np.stack(list(groups.values()))
    require(x.shape==(len(keys),128) and np.isfinite(x).all(),'invalid contrast')
    rng=np.random.default_rng(128747)
    streams=sorted({w for p,w,g in keys})
    # One common stream draw for all fixed parents, nested draws within each cell.
    boot=[]
    for _ in range(100):
        markets=(rng.integers(128//rosters,size=(100,rosters,128//rosters))*rosters+np.arange(rosters)[None,:,None]).reshape(100,128)
        totals=np.zeros((100,128))
        weights=np.zeros(100)
        for draw in rng.choice(streams,size=(len(streams),100)):
            for w in streams:
                use=np.where(draw==w)[0]
                for p in sorted({p for p,u,g in keys if u==w}):
                    ix=[i for i,(q,u,g) in enumerate(keys) if q==p and u==w]
                    totals[use]+=x[rng.choice(ix,size=(len(use),len(ix)))].sum(1)
                    weights[use]+=len(ix)
        boot.extend((np.take_along_axis(totals,markets,1).mean(1)/weights).tolist())
    out=dict(n=len(keys),expected=n,p=flips(list(raw.values())) if len(keys)==n else 1.,
        mean=float(x.mean()),conditional_interval=np.percentile(boot,[2.5,97.5]).tolist(),
        groups={str(k):v for k,v in raw.items()})
    for i,axis in enumerate(['parent','stream']):
        out[axis]={}
        for level in sorted({k[i] for k in keys}):
            keep=[k[i]==level for k in keys]
            out[axis][level]=[float(x[keep].mean()),None if all(keep) else float(x[np.logical_not(keep)].mean())]
    return out

def run(j):
    from . import queue
    from .controls import permutation_fixture
    write_once('permutation.json',save_np(Path('permutation.npz'),ratios=permutation_fixture()))
    index={}
    for job in parse(W/'assay/jobs.json'):
        require(queue.state(job)['status']=='succeeded','unsealed assay')
        for name,ref in job['refs'].items():
            for domain in 'cp':
                cp=W/job['id']/(name+domain+'.commit')
                files=[verify(absolute(cp.parent,r)) for r in parse(cp)]
                if ref:index[ref['hash'],domain]=files
    write_once('signed.json',{str(k):[digest(f) for f in v] for k,v in index.items()})
    jobs=parse(W/'jobs.json')
    for replication in [False,True]:
        results={}
        for family in (['olmo','llama'] if replication else ['olmo','llama','P1','P2','P3']):
            external=family in ['olmo','llama']
            groups=collections.defaultdict(dict)
            for job in jobs:
                b=job['branch']
                p=job['model']
                if external:
                    if p!=family or b not in (['X-rep','X-repeat'] if replication else ['X-archive']):continue
                elif b!=family or p not in ['p1','p2','p3','p4','p7','p8','p9']:continue
                if queue.state(job)['status']!='succeeded':continue
                folder=W/job['id']
                seal=parse(folder/'seal.json')
                key=(p,job['stream'],job['draw'])
                values={}
                for i,row in enumerate(seal['rows']):
                    a=i^job['coins'][i//2]
                    origin=parse(folder/ROOT/(row['name']+'.origin'))
                    require(origin['source']==(seal['teachers'][a] if a<2 else None),'assignment')
                    if not row['safe']:continue
                    price,head=index[row['weights']['hash'],'c']
                    if external:
                        with np.load(head) as f:values[a]=f['pref'][...,0].mean((1,2)).reshape(16,8).T.ravel()
                    else:
                        with np.load(price) as f:values[a]=f[dict(P1='A',P2='normalized_cost',P3='B')[family]]
                    groups['arm'+str(a)][key]=values[a]
                for label,a in [('direct',0),('neutral',2)]:
                    if {a,a+1}<=values.keys():groups[label][key]=values[a]-values[a+1]
                if len(values)==4:groups['adjusted'][key]=groups['direct'][key]-groups['neutral'][key]
            results[family]={tag:summarize(groups[tag],8 if external else 14,16 if external else 4) for tag in ['direct','neutral','adjusted']}
            results[family]['means']={tag:float(np.mean(list(v.values()))) for tag,v in groups.items() if tag.startswith('arm')}
        for row,p in zip(results.values(),holm([v['direct']['p'] for v in results.values()])):
            row['holm']=float(p)
        write_once('replication.json' if replication else 'primary.json',results)
    return 'sealed randomization tables'
from .interventions import absolute
