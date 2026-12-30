"""X3 paired, fixed-horizon simulation from archived unit-row feature kernels."""
from .common import *
policies=['own','random','replayA','replayB','paired','full','static']
fields=['regret','cum_regret','gap','norm','reveal_cost','cum_reveal_cost','b','loss','informative','first','choice','revealed','zero_denom','round_norm']
def design(p,which):
    _,src,_=paths(p)
    ix={s:i for i,s in enumerate(parse(src/'texts.json'))}
    rows=[]
    for i,v in enumerate(parse(src/'c.json')):
        one,two,hold,ties,coins=schedule(p,i)
        offers=(one,two)[which]
        require(len(set(offers.ravel()))==24 and not set(hold)&set(offers.ravel()),'schedule')
        cells=np.array(v['twins'])
        grid=cells@np.array([8,1])
        a=np.array(v['a'])[cells[:,0]]
        b=np.array(v['b'])[cells[:,1]]
        # 0..7 support, 8..55 off-cycle query, 56..71 fresh descriptions.
        for o in range(2):
            texts=[view(v,order=o,alt=k) for k in range(3)]
            ids=[ix[texts[0][j]] for j in np.r_[grid[:8],grid[16:]]]
            ids.extend(ix[texts[k][j]] for k in (1,2) for j in grid[:8])
            axes=[np.r_[x[:8],x[16:],x[:8],x[:8]] for x in (a,b)]
            for truth in (0,1):
                rows.append((ids,offers+8,hold+8,ties,coins,*axes,2*axes[truth]))
    return tuple(np.stack(col) for col in zip(*rows))

def kernel(x,ids):
    # Reuse the Gram matrix between truths; no labels enter normalization.
    h=x.astype(float)
    h/=np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-12)
    blocks=[]
    for chunk in np.array_split(ids[::2],16):
        z=h[chunk]
        blocks.append(z@z.transpose(0,2,1))
    return np.repeat(np.concatenate(blocks),2,axis=0)

def predict(K,y,s,q):
    # Exact support-only centering in kernel space, with free intercept.
    r=np.arange(len(K))
    a=K[r[:,None,None],s[:,:,None],s[:,None,:]]
    u=K[r[:,None,None],q[:,:,None],s[:,None,:]]
    mu=a.mean(1,keepdims=True)
    a=a-mu
    u=u-mu
    a-=a.mean(2,keepdims=True)
    u-=u.mean(2,keepdims=True)
    target=y[r[:,None],s]
    center=target.mean(1,keepdims=True)
    alpha=np.linalg.solve(a+.01*s.shape[1]*np.eye(s.shape[1]),(target-center)[...,None])
    return (u@alpha)[...,0]+center

def simulate(K,data,policy,stream=None):
    ids,offers,hold,ties,coins,a,b,y=data
    r=np.arange(len(y))
    def take(z,t):
        return z[r[:,None],t]
    s=np.tile(np.arange(8),(len(y),1))
    d=take(a-b,hold)
    center=take(a+b,hold)
    norm=(d*d).sum(1)
    first=np.full(len(y),np.nan)
    count=np.zeros(len(y))
    gap=cost=explore=0
    history=[]
    pred=predict(K,y,s,offers[:,0])
    for j in range(12):
        pair=offers[:,j]
        side=np.where(pred[:,0]==pred[:,1],ties[:,j],pred.argmax(1))
        choice=pair[r,side]
        value=take(y,pair)
        regret=value.max(1)-y[r,choice]
        cost=cost+regret
        diff=np.abs(value[:,0]-value[:,1])
        gap=gap+diff
        if policy=='full':
            reveal=pair
        elif policy=='static':
            reveal=pair[:,:0]
        elif policy=='own':
            reveal=choice[:,None]
        elif policy=='random':
            reveal=pair[r,coins[:,j],None]
        else:
            require(stream is not None,'missing replay')
            reveal=stream[:,j,None]
            require(np.all((pair==reveal).any(1)),'replay mismatch')
        # Full feedback is observational. Exploration cost is defined only for one reveal.
        rc=value.max(1)-take(y,reveal)[:,0] if reveal.shape[1]==1 else np.full(len(y),np.nan)
        explore=explore+rc
        count+=(take(a-b,reveal)!=0).sum(1)
        first[(count>0)&np.isnan(first)]=j+1
        s=np.column_stack([s,reveal])
        q=np.column_stack([hold,offers[:,(j+1)%12]])
        f=predict(K,y,s,q)
        pred=f[:,24:]
        beta=((f[:,:24]-center)*d).sum(1)/norm
        loss=((f[:,:24]-take(y,hold))**2).mean(1)
        def divide(x,z):
            return np.divide(x,z,out=np.full(len(y),np.nan),where=z>0)
        history.append(np.stack([regret,cost,diff,divide(cost,gap),rc,explore,beta,loss,count,first,choice,
                     reveal[:,0] if reveal.shape[1]==1 else np.full(len(y),np.nan),gap==0,divide(regret,diff)],1))
    return np.stack(history,1).reshape(128,2,2,12,len(fields))

def run_group(p,names,group):
    _,src,_=paths(p)
    folder=RAW/p
    data=[]
    for n in names:
        with np.load(verify(parse(src/(n+'.commit'))['file'])) as f:
            data.append(f['x'])
    for which in range(2):
        tag=group+'-'+str(which)
        cp=folder/(tag+'.seq')
        if cp.exists():
            verify(parse(cp))
            continue
        batch=design(p,which)
        kernels=[kernel(x,batch[0]) for x in data]
        own=[simulate(k,batch,'own') for k in kernels]
        # Save both directional paths before any replay. No simultaneous coupling.
        streams=np.stack([a[...,10].astype(int).reshape(-1,12) for a in own[:2]])
        write_once(folder/(tag+'.paths'),streams)
        streams=np.array(parse(folder/(tag+'.paths')))
        rows=[]
        for i,k in enumerate(kernels):
            results=[own[i]]
            for policy in policies[1:]:
                stream={'replayA':streams[0],'replayB':streams[1],'paired':streams[1-i%2]}.get(policy)
                results.append(simulate(k,batch,policy,stream))
            if i<2:
                np.testing.assert_allclose(results[0],results[2+i],equal_nan=True)
            rows.append(np.stack(results))
        write_once(cp,save_np(folder/(tag+'-seq.npz'),values=np.stack(rows)))
