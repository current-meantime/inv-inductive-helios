"""Frozen ridge counterfactuals. Internally all prices are deviations from 100."""
from .design import *
from functools import lru_cache

def readout(x,q,mode):
    x,q=x.astype(float),q.astype(float)
    if mode=='standard':
        mu=x.mean(0)
        sd=x.std(0).clip(1e-5)
        x,q=(x-mu)/sd,(q-mu)/sd
    w=operator(x,q,.001 if mode=='weak' else .01)
    require(np.allclose(w.sum(1),1),'intercept')
    return w

@lru_cache
def pairs(n):
    return np.triu_indices(n,1)

def decisions(f,y,a,b,width):
    """Keep sufficient totals for every decision stratum, including true ties."""
    i,j=pairs(len(y))
    delta=y[i]-y[j]
    gap=abs(delta)
    relation=(a[i]-a[j])*(b[i]-b[j])
    correct=(1+np.sign(f[i]-f[j])*np.sign(delta))/2
    regret=gap*(1-correct)
    masks=np.array([gap>=0,relation<0,relation>0,relation==0,
                    (gap>0)&(gap<=5),(gap>5)&(gap<=15),gap>15])
    n=masks.sum(1)
    eligible=masks@(gap>0).astype(int)
    totals=masks@regret
    # Undefined strata retain zero counts and NaN means, never imputed observations.
    def ratio(u,v):
        return np.divide(u,v,out=np.full(len(v),np.nan),where=v>0)
    r=ratio(totals,n)
    acc=ratio(masks@(correct*(gap>0)),eligible)
    return np.column_stack([n,eligible,acc,r,r/width])

def predict(w,y):
    # The restored intercept makes this equivalent to adding 100 after inversion.
    return (w@(y/20))*20

def evaluate(v,get,mode,order,test,kind):
    x=get(kind,order)
    q=get(kind,test)
    out={}
    def store(tag,f,y,a,b,idx):
        truth=y[idx]
        err=f-truth
        out[tag+'/pred']=f
        out[tag+'/error']=np.array([np.abs(err).mean(),np.sqrt(np.mean(err**2))])
        out[tag+'/choices']=decisions(f,truth,a[idx],b[idx],np.ptp(y))
    edge=np.array(v['edges'])
    e=edge[:,0]*8+edge[:,1]
    a=np.repeat(v['c'],8).astype(float)
    b=np.tile(v['m'],8).astype(float)
    rng0=np.random.default_rng(v['noise'])
    hot=np.eye(8)
    axes=[hot[np.arange(64)//8],hot[np.arange(64)%8]]
    sym=np.column_stack(axes)
    main=mode=='primary' and order==test and kind=='main'
    stress=main and v['domain']=='c'
    if kind=='age':
        days=np.array([1,3,10,30,90,365,3650,73000])
        h=np.array([12,8,0,0,0,0,6,14],float)
        h-=h.mean()
        slope=np.log(days)-np.log(days).mean()
        trends=[h,slope*h.std()/slope.std(),rng0.permutation(h)]
        for n in ('16','32','48','holdout'):
            s,t=(e[:int(n)],e[48:]) if n!='holdout' else (np.flatnonzero(~np.isin(np.arange(64)%8,[1,6])),np.flatnonzero(np.isin(np.arange(64)%8,[1,6])))
            w=readout(x[s],q[t],mode)
            for u,trend in enumerate(trends):
                for sign in (-1,1):
                    age=sign*np.tile(trend,8)
                    store(f'age/{n}/{u}/{sign}',predict(w,(a+age)[s]),a+age,a,age,t)
        return out
    noise=rng0.integers(-10,11,(4,64))
    for n in (16,32,48):
        s,t=e[:n],e[48:]
        w=readout(x[s],q[t],mode)
        tag=f'A/{n}'
        out[tag+'/skills']=np.array([exact_skill(w,h[s],h[t])*100 for h in axes])
        y=a+b
        store(tag,predict(w,y[s]),y,a,b,t)
        if main:
            oracle=sym[t]@np.linalg.pinv(sym[s])
            require(np.linalg.matrix_rank(sym[s])==15 and np.max(abs(oracle@y[s]-y[t]))<1e-8,'oracle')
            for j,h in enumerate(axes):
                nuisance=h[t]@np.linalg.pinv(h[s])
                out[tag+f'/symbolic{j}']=np.array([exact_skill(nuisance,l[s],l[t]) for l in axes])
            out[tag+'/permuted']=predict(w,rng0.permutation(y[s]))
            mirrors=[]
            for l in [-1,1]:
                for r in [-1,1]:
                    target=l*a+r*b
                    pred=predict(w,target[s])
                    store(tag+f'/mirror{l},{r}',pred,target,l*a,r*b,t)
                    mirrors.append([l*pred,r*pred])
            require(np.allclose(np.mean(mirrors,0),predict(w,np.column_stack([a,b])[s]).T),'mirror')
        if stress:
            prod=a*b/20
            hh=10.*((a>0)&(b>0))
            ll=10.*((a<0)&(b<0))
            for label,target in [('product',y+prod),('alone',prod),('control',y+hh-ll),('threshold',y+hh)]:
                z=tag+'/'+label
                f=predict(w,target[s])
                store(z,f,target,a,b,t)
                out[z+'/oracle']=oracle@target[s]
                grid=target.reshape(8,8)
                interaction=grid-grid.mean(0)-grid.mean(1)[:,None]+grid.mean()
                if label=='control':
                    require(np.allclose(interaction,0),'control interaction')
                else:
                    require(np.linalg.norm(interaction)>0,'missing interaction')
                    if label in ('alone','product'):
                        fp=sum(l*r*predict(w,(l*a+r*b+l*r*prod)[s]) for l in [-1,1] for r in [-1,1])/4
                        require(np.allclose(fp,predict(w,prod[s])),'product parity')
                    else:
                        fp=predict(w,interaction.ravel()[s])
                    true=interaction.ravel()[t]
                    out[z+'/interaction']=1-np.sum((fp-true)**2)/np.sum(true**2)
            for j,vnoise in enumerate(noise):
                store(tag+f'/noise{j}',predict(w,(y+vnoise)[s]),y,a,b,t)
    if kind in ('onlyA','onlyB','context'):
        return out
    # The same correction rendering is used for informative and placebo edges.
    a=np.repeat(v['a'],8).astype(float)
    b=np.tile(v['b'],8).astype(float)
    d=a-b
    cells=np.array(v['twins'])
    z=cells[:,0]*8+cells[:,1]
    diag,cycle,t=z[:8],z[8:16],z[16:]
    require(np.all(d[diag]==0) and np.all(d[cycle]!=0),'witness schedule')
    extra=get(kind,order,1)
    query=np.vstack((q[t],get(kind,test,2)[diag]))
    corrections={'zero':diag[:0]}
    for k in (1,2,4,8):
        corrections[f'true{k}']=cycle[:k]
        corrections[f'placebo{k}']=diag[:k]
    for sign,label in [(1,'small'),(-1,'large')]:
        corrections[label]=cycle[np.argsort(sign*abs(d[cycle]),kind='stable')[:2]]
    for label,add in corrections.items():
        s=np.r_[diag,add]
        rank=np.linalg.matrix_rank(sym[s])
        require(rank==8+(min(len(add),7) if not label.startswith('placebo') else 0),'cycle rank')
        w=readout(np.vstack((x[diag],extra[add])),query,mode)
        shared=predict(w,2*a[s]) if label=='zero' else None
        for sign in (-1,0,1):
            y=a+b+sign*d
            full=shared if shared is not None else predict(w,y[s])
            f=full[:48]
            residual=f-a[t]-b[t]
            beta=d[t]@residual/(d[t]@d[t])
            if shared is not None:
                require(np.array_equal(2*a[s],y[s]),'twin leak')
                require(np.isclose(np.mean((f-2*b[t])**2-(f-2*a[t])**2),4*beta*np.mean(d[t]**2)),'MSE identity')
            tag=f'B/{label}/{sign}'
            store(tag,f,y,a,b,t)
            out[tag+'/projection']=np.array([beta,f.std(),1-np.sum((full[48:]-y[diag])**2)/np.sum(y[diag]**2),
                np.sum((residual-beta*d[t])**2)/np.sum(d[t]**2),rank,16-rank])
    return out
