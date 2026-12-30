"""Paired-support cached readout spectra with shared rank and verified scalar invariance."""
from .common import *
from qn11_market.design import view
from QNative11_Markets.market_checks import exact_skill

def decompose(h,s,q,mode):
    a=h[s].astype(float)
    b=h[q].astype(float)
    if mode=='standard':
        mu=a.mean(0)
        sd=a.std(0).clip(1e-5)
        a,b=(a-mu)/sd,(b-mu)/sd
    if mode!='global':
        a,b=[x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12) for x in (a,b)]
    mu=a.mean(0)
    a,b=a-mu,b-mu
    if mode=='global':
        scale=np.sqrt(np.mean(np.sum(a*a,axis=1)))
        require(scale>0,'zero scale')
        a,b=a/scale,b/scale
    n=len(s)
    e,u=np.linalg.eigh(a@a.T/n)
    return e,u,b@a.T@u/n,u.T@(np.eye(n)-1/n)

def operators(parts,r):
    e,u,z,v=parts
    valid=e[e>e[-1]*1e-10]
    require(len(valid)>=r>0,'zero rank')
    for target in [-.0001,-.001,-.01,-.1,-1,.25*r,.5*r,.75*r,3.5,10,12]:
        if target>=r:continue
        if target<0:lam=-target
        else:
            lo,hi=0.,valid.sum()/target
            for _ in range(60):
                mid=(lo+hi)/2
                if (valid/(valid+mid)).sum()>target:lo=mid
                else:hi=mid
            lam=hi
        df=(valid/(valid+lam)).sum()
        require(target<0 or abs(df-target)<1e-6,'df mismatch')
        w=(z/(e+lam))@v+1/len(e)
        require(np.allclose(w.sum(1),1),'intercept')
        yield target,lam,df,w

def run(j):
    base=HOME/'work/qn11_market'
    p=j['model']
    src=base/('features-'+p) if p!='extra' else base/'extension/features-fresh'
    domain=j['domain']
    ix={s:i for i,s in enumerate(parse(src/'texts.json'))}
    bank=parse(src/(domain+'.json'))
    names=parse(src/'done.json')
    # One cache per checkpoint, kept in RAM only within the single CPU panel.
    features={}
    for name,h in names.items():
        cp=src/(name+'.commit')
        require(digest(cp)==h,'feature commit')
        with np.load(verify(parse(cp)['file'])) as f:
            features[name]=f['x']
    for i,market in enumerate(bank):
        path=Path(f'{i}.npz')
        if not path.exists():
            rows=[]
            for o in range(2):
                idx=[ix[t] for t in view(market,order=o)]
                for n in (16,32,48,8):
                    grid=np.array(market['twins'] if n==8 else market['edges'])
                    edge=grid@np.array([8,1])
                    s,q=edge[:n],edge[16 if n==8 else 48:]
                    parts=[decompose(h[idx],s,q,mode) for h in features.values() for mode in ('raw','standard','global')]
                    r=min(sum(e>e[-1]*1e-10) for e,*_ in parts)
                    for k,part in enumerate(parts):
                        e=part[0]
                        for target,lam,df,w in operators(part,r):
                            if n==8:
                                a=np.repeat(market['a'],8)
                                b=np.tile(market['b'],8)
                                f=w@(2*a[s])
                                d=a[q]-b[q]
                                z=f-a[q]-b[q]
                                v=[d@z/(d@d),np.std(f)]
                            else:
                                v=[]
                                for axis in (0,1):
                                    t=np.eye(8)[grid[:,axis]]
                                    v.append(exact_skill(w,t[:n],t[48:]))
                            rows.append([o,n,k//3,k%3,r,sum(e>e[-1]*1e-8),target,lam,df,*v])
            save_np(path,rows=np.array(rows))
        tick(i+1,128,'cached supports')
    write_once('index.json',dict(names=list(names),columns='order support model transform rank_min rank8 target_negative_lambda lambda df skillA_or_b skillB_or_SD'))
    return 'spectra complete'
