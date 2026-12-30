"""Price-free diagnostics, F oracles, and causal replay on common post-seal markets."""
from .common import *
from . import readout,online,cache
from M11X import sequential as seq
from Instructions.markets12_checks import interaction_market
from unittest.mock import patch
import itertools

def kernel_predict(K,y,s,q):
    # Choose regularization locally on the revealed support only.
    r=np.arange(len(y))
    a=K[r[:,None,None],s[:,:,None],s[:,None,:]]
    u=K[r[:,None,None],q[:,:,None],s[:,None,:]]
    mu=a.mean(1,keepdims=True)
    a=a-mu;u=u-mu
    a-=a.mean(2,keepdims=True);u-=u.mean(2,keepdims=True)
    e=np.linalg.eigvalsh(a)
    e=np.where(e>e[:,-1:]*1e-10,e,0)
    rank=(e>0).sum(1)
    require(min(rank)>0,'zero rank')
    target=np.where(rank>3.5,3.5,.5*rank)
    lo=np.zeros(len(y));hi=e.sum(1)/target
    for _ in range(50):
        mid=(lo+hi)/2
        under=(e/(e+mid[:,None])).sum(1)<target
        hi=np.where(under,mid,hi);lo=np.where(under,lo,mid)
    z=y[r[:,None],s]
    mean=z.mean(1,keepdims=True)
    return (u@np.linalg.solve(a+hi[:,None,None]*np.eye(s.shape[1]),(z-mean)[...,None]))[...,0]+mean

def batch(bank,which):
    rows=[]
    for i,v in enumerate(bank):
        one,two,hold,ties,coins=seq.schedule('M12',i)
        grid=np.array(v['twins'])@np.array([8,1])
        ids=np.r_[grid[:8],grid[16:],64+grid[:8],128+grid[:8]]
        a=np.repeat(v['a'],8)[ids%64]
        b=np.tile(v['b'],8)[ids%64]
        for o in range(2):
            for truth in (a,b):rows.append((ids+192*(2*i+o),(one,two)[which]+8,hold+8,ties,coins,a,b,2*truth))
    return tuple(np.stack(col) for col in zip(*rows))

def paths(bank,features,which):
    data=batch(bank,which)
    u=np.random.default_rng(128800+which).random((128,12)).repeat(4,0)
    kernels=[[seq.kernel(x,data[0]) for x in group] for group in features]
    own=[seq.simulate(k[0],data,'own') for k in kernels]
    streams=[a[...,10].astype(int).reshape(-1,12) for a in own[:2]]
    rows=[]
    for i,(k,a,b) in enumerate(kernels):
        values=[own[i]]
        for policy in seq.policies[1:]:
            stream={'replayA':streams[0],'replayB':streams[1],'paired':streams[1-i%2]}.get(policy)
            values.append(seq.simulate(k,data,policy,stream))
        values.extend(online.rollout(k,data,policy,u,[a,b]) for policy in online.POLICIES)
        rows.append(values)
    return np.array(rows)

def online_group(j,d,encode,bank):
    from .dense import fit
    groups=[]
    for ref in j['refs'].values():
        fit.activate(d,ref)
        grids=[]
        for kind in ['main','onlyA','onlyB']:
            # Map the 192 logical rows per view to unique texts before encoding.
            texts=[]
            for v in bank:
                for order in range(2):
                    for alt in range(3):texts.extend(readout.design.view(v,kind,order,alt))
            unique=sorted(set(texts))
            ix={s:i for i,s in enumerate(unique)}
            x=encode(unique)
            grids.append(x[[ix[t] for t in texts]])
        groups.append(grids)
    for i,(which,df) in enumerate(itertools.product(range(2),repeat=2)):
        with patch.object(seq,'predict',kernel_predict if df else seq.predict):
            values=paths(bank,groups,which)
        write_once(f'paths{i}.json',save_np(Path(f'paths{i}.npz'),values=values))
        tick(i+1,4,'paired sequential paths')

def quadratic(x,s,q):
    x=x.astype(float)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    K=(1+x@x.T)**2
    eye=np.eye(len(x))[s]
    return np.stack([kernel_predict(K[None],y[None],s[None],q[None])[0] for y in eye],1)

def functional(encode,v,seed):
    rng=np.random.default_rng(seed)
    u,w,x,y,a,b,s,c,q=interaction_market(rng)
    rows=[]
    for visible in [True,False]:
        bits=[u,w,x,y] if visible else [rng.permutation(t) for t in [u,w,x,y]]
        variants=rng.permutation(64)
        texts=[]
        for i,k in itertools.product(range(8),repeat=2):
            parts=[f'{field} {labels[int(z[index]>0)]}' for field,labels,z,index in zip(
              ['Finish','Pattern','Material','Construction'],[('dull','shiny'),('lined','dotted'),('tin','zinc'),('pinned','riveted')],bits,[i,i,k,k])]
            texts.append(', '.join(rng.permutation(parts))+f'. Code {variants[8*i+k]}.')
        h=encode(texts)
        for dose in [0,1,2,4,8]:
            support=np.r_[np.flatnonzero(s),np.flatnonzero(c)[:dose]]
            query=np.flatnonzero(q if dose else ~s)
            targets=np.stack([a.ravel(),b.ravel()],1)
            for op in [readout.metrics.readout(h[support],h[query],'primary'),quadratic(h,support,query)]:
                pred=op@targets[support]
                rows.append([visible,dose,*((.5+.5*np.sign(pred*targets[query,:1])).mean(0)),*((pred-targets[query])**2).mean(0)])
    edges=np.array(v['edges'])@np.array([8,1])
    s,q=edges[:32],edges[48:]
    h=encode(readout.sentences(v,0))
    a=np.repeat(v['c'],8);b=np.tile(v['m'],8)
    z=np.stack([a+b,a*b/20],1)
    mirrors=np.stack([l*a+r*b+l*r*z[:,1] for l,r in itertools.product([-1,1],repeat=2)])
    require(np.allclose((mirrors[0]-mirrors[1]-mirrors[2]+mirrors[3])/4,z[:,1]),'mirror oracle')
    err=[]
    for op in [readout.metrics.readout(h[s],h[q],'primary'),quadratic(h,s,q)]:
        err.append(((op@z[s]-z[q])**2).mean(0)/np.mean(z[q]**2,0))
    return np.array(rows),np.array(err)

def transforms(encode,v,seed):
    rng=np.random.default_rng(seed)
    h=encode(readout.sentences(v,0)).astype(float)
    cal=encode(['Measurement record. '+s for s in readout.sentences(v,1,1)]).reshape(8,8,-1).astype(float)
    mu=cal.mean((0,1))
    a,b=cal.mean(1)-mu,cal.mean(0)-mu
    rms=np.sqrt([(t*t).sum(1).mean() for t in [a,b]])
    require(min(rms)>0,'zero energy')
    scales=np.sqrt(rms.prod())/rms
    effects=np.stack([a.repeat(8,0),np.tile(b,(8,1))])
    s=np.array(v['twins'])@np.array([8,1])
    left,right=s[:8],s[16:]
    c=np.repeat(v['a'],8);m=np.tile(v['b'],8)
    d=c[right]-m[right]
    out=[]
    for scale,e in [(np.ones(2),effects),(scales,effects),(1/scales,effects),(scales,effects[:,rng.permutation(64)])]:
        z=h+np.einsum('i,ijk->jk',scale-1,e)
        part=cache.decompose(z,left,right,'raw')
        rank=int(sum(part[0]>part[0][-1]*1e-10))
        seen=set()
        for t,lam,df,op in cache.operators(part,rank):
            if t not in (-.01,3.5) or t in seen:continue
            seen.add(t)
            f=op@(2*c[left])
            resid=f-c[right]-m[right]
            norm=np.linalg.norm(resid)*np.linalg.norm(d)
            out.append([lam,df,d@resid/(d@d),d@resid/norm if norm else np.nan,f.std(),*rms])
    return np.array(out)

def positional(encode,v,d):
    result=[]
    for kind in ['canonical','anonymous','list','synthetic']:
        for order in (0,1):
            lines=readout.sentences(v,order)
            if kind!='canonical':
                lines=[]
                for i,k in itertools.product(range(8),repeat=2):
                    fields=[v['x'][i],v['y'][k]] if kind!='synthetic' else [f'R{i}',f'V{k}']
                    lines.append(('Fields: ' if kind=='anonymous' else 'Record ')+(' / ' if kind=='list' else ', ').join(fields[::1-2*order])+'.')
            h=encode(lines)
            g=np.array(v['edges']);s=g@np.array([8,1])
            op=readout.metrics.readout(h[s[:16]],h[s[48:]],'primary')
            effects=[readout.metrics.exact_skill(op,np.eye(8)[g[:16,a]],np.eye(8)[g[48:,a]]) for a in range(2)]
            result.append([*effects,np.mean(list(map(len,d.tok(lines,add_special_tokens=False)['input_ids'])))])
    return np.array(result)

def correction(d,e,encode):
    from qn.n10_measure import case,fitted,preference
    rows=[]
    for trial in e['amb']:
        for dose in [0,2,4,8]:
            lines,y,m,_=case('ap',e,trial,16,dose=dose)
            for kind in ['conflict','agreement','template']:
                texts=list(lines)
                labels=y[:,0].copy()
                if kind=='agreement' and dose:
                    # Reword observed agreement edges, preserving the fixed query set.
                    texts[32:m]=['Another example. '+t for t in lines[:2*dose]]
                    labels[32:m]=labels[:2*dose]
                if kind=='template':
                    texts[32:m]=['Separate listing. '+t for t in lines[32:m]]
                logits=fitted(encode(texts),labels,m)[0].ravel()
                rows.append(preference(logits,labels[m:]))
    return np.array(rows)

def structural(v):
    """Fit known structural forms from ordinary labels with support-only selection."""
    from scipy.optimize import least_squares
    edges=np.array(v['edges'])
    i,k=edges.T
    a=np.asarray(v['c'])[i];b=np.asarray(v['m'])[k]
    rows=[]
    for n in (16,32,48):
        for truth in (0,1):
            y=a+b+truth*a*b/20
            results=[]
            for form in (0,1):
                def pred(z):
                    left=z[i];right=z[8+k]
                    return left+right+form*left*right/20
                def error(z):
                    return np.r_[pred(z)[:n]-y[:n],z[:8].sum(),z[8:].sum()]
                candidates=[least_squares(error,np.random.default_rng(seed).normal(size=16)*sd,max_nfev=150)
                            for seed,sd in enumerate([0,5,12])]
                best=min(candidates,key=lambda x:x.cost)
                results.append([best.cost,np.mean((pred(best.x)[48:]-y[48:])**2),int(best.success)])
            costs=[r[0] for r in results]
            choice=-1 if np.isclose(*costs,atol=1e-8) else int(np.argmin(costs))
            rows.append([n,truth,choice,*results[0],*results[1]])
    return np.array(rows)

def permutation_fixture():
    # Exhaust every assignment of the same matched premiums. Keep individual ratios.
    from itertools import permutations
    v=readout.design.make('permutation-fixture','c',0)
    grid=np.array(v['twins'])@np.array([8,1])
    s,q=grid[:8],grid[16:]
    h=np.random.default_rng(1281).normal(size=(64,32))
    w=readout.metrics.readout(h[s],h[q],'primary')
    labels=np.array(list(permutations(v['a'])),dtype=float)
    a=labels[:,np.argsort(s//8)[q//8]]
    b=labels[:,np.argsort(s%8)[q%8]]
    pred=2*labels@w.T
    ratios=((pred-a-b)*(a-b)).sum(1)/((a-b)**2).sum(1)
    require(len(ratios)==40320 and np.isfinite(ratios).all(),'permutation fixture')
    return ratios
