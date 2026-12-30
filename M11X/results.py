"""Summarize every released arm, pair and schedule without conditioning on results."""
from .common import *
from .sequential import fields,policies
from qn11_market.recompute import intervals
from collections import defaultdict
import csv

def table(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)

def roster(p):
    _,_,scores=paths(p)
    require((scores/'sealed.json').exists(),'unsealed primary scores')
    return {tuple(v['identity']):k for k,v in parse(scores/'decoded.json')['slots'].items()}

def summarize(p):
    names=roster(p)
    rows=[]
    age=[]
    arm={}
    for identity,name in names.items():
        key=dict(zip(['parent','stream','draw','arm'],identity))
        with np.load(verify(parse(RAW/p/(name+'.metrics')))) as z:
            geom={k:z[k] for k in z.files if z[k].ndim==1}
            for k in z.files:
                if k not in geom:
                    variant,sign,method=k.split('_')
                    for n,(pred,y,err,sq) in zip(test,z[k].mean(0)):
                        age.append(dict(**key,curve=variant,sign=sign,method=method,days=n,
                            familiar=int(n in train),prediction=pred,target=y,bias=err,rmse=np.sqrt(sq)))
        with np.load(paths(p)[2]/('c-'+name+'-summary.npz')) as primary:
            np.testing.assert_allclose(geom['raw_b'],primary['B'],atol=1e-8)
        arm[identity]=geom
    groups=[]
    for identity,geom in sorted(arm.items()):
        s,w,g,a=identity
        base=arm[s,0,-2,0]
        for mode in ('raw','equalized','standard','scale'):
            for component in ('skillA','skillB','b'):
                k=mode+'_'+component
                geom[k+'_gain']=geom[k]-base[k]
        for i in range(128):
            rows.append(dict(parent=s,stream=w,draw=g,arm=a,market=i,**{k:v[i] for k,v in geom.items()}))
        if g==-2 or a not in (0,2) or (s,w,g,a+1) not in arm:
            continue
        mate=arm[s,w,g,a+1]
        groups.append(dict(parent=s,stream=w,draw=g,pair='neutral' if a==2 else 'directional',
            **{k:float(np.mean(geom[k]-mate[k])) for k in mate}))
    table(X/(p+'-X1-markets.csv'),rows)
    table(X/(p+'-X1-groups.csv'),groups)
    table(X/(p+'-X2-ages.csv'),age)
    # Retain exact age errors by market and the pairing keys for independent checks.
    write_once(X/(p+'-index.json'),dict(slots={n:k for k,n in names.items()},
        metrics={n:digest(RAW/p/(n+'-metrics.npz')) for n in names.values()}))
    lines=[f'### {p}',f'{len(names)} checkpoints. Twin b gaps by pair type.','',
           'Pair | n | Raw | Global | Standardized | Privileged equalization','---|---:|---:|---:|---:|---:']
    for label,draw,pair in [('Teacher',-1,'directional'),('Student',0,'directional'),('Neutral',0,'neutral')]:
        obs=[r for r in groups if (r['draw']==-1)==(draw==-1) and r['pair']==pair]
        if obs:
            lines.append(f'{label} | {len(obs)} | '+' | '.join(f"{np.mean([r[m+'_b'] for r in obs]):.5f}" for m in ['raw','scale','standard','equalized']))
    lines+=['','Age RMSE across available checkpoints and both signs. Familiar quantities are wording controls. Full original and shuffled errors are in the age tables.','',
            'Days | Days wording | Mixed | Mean | Nearest | Linear | Quadratic | Piecewise','---|---:|---:|---:|---:|---:|---:|---:']
    values=defaultdict(list)
    for r in age:
        if r['curve']=='original':
            values[r['days'],r['method']].append(r['rmse']**2)
    for n in test:
        lines.append(str(n)+(' (familiar)' if n in train else '')+' | '+' | '.join(f'{np.sqrt(np.mean(values[n,k])):.3f}' for k in ['days','mixed','mean','nearest','linear','quadratic','piecewise']))
    atomic(X/(p+'-X12.md'),'\n'.join(lines)+'\n')

def complete(p):
    names=roster(p)
    groups=sorted({k[:3] for k in names if k[2]>=0})
    return {k:[names[(*k,j)] for j in range(4)] for k in groups if all((*k,j) in names for j in range(4))}

def tag(k):
    return 'g'+'-'.join(map(str,k))

def sequential_report(p):
    rows=[]
    markets=[]
    lines=[f'### {p} · sequential feedback']
    for which,label in enumerate(['Random matching','Equal versus unequal']):
        results={}
        for key in complete(p):
            cp=RAW/p/(tag(key)+f'-{which}.seq')
            with np.load(verify(parse(cp))) as z:
                x=z['values']
            # arm, policy, market, order, truth, round, field
            def oriented(k):
                y=x[...,fields.index(k)]
                return ((y[1,:,:, :,0]-y[0,:,:, :,0]+y[0,:,:, :,1]-y[1,:,:, :,1])/2).mean(2)
            norm=oriented('norm')
            results[key]=norm[:,:,-1]
            for j,policy in enumerate(policies):
                for i in range(128):
                    for t in range(12):
                        markets.append(dict(parent=key[0],stream=key[1],schedule=which,policy=policy,market=i,
                                            round=t+1,gap=norm[j,i,t],own_minus_policy=norm[0,i,t]-norm[j,i,t]))
                for t in range(12):
                    v=norm[j,:,t]
                    rows.append(dict(parent=key[0],stream=key[1],schedule=which,policy=policy,round=t+1,
                        n=int(np.isfinite(v).sum()),gap=np.nanmean(v) if np.isfinite(v).any() else np.nan,
                        raw_gap=oriented('cum_regret')[j,:,t].mean(),round_gap=oriented('regret')[j,:,t].mean()))
        lines+=['',label,'','Policy | Final gap | Own minus policy | Group differences + / 0 / − | 95% paired interval for difference','---|---:|---:|---|---']
        for j,policy in enumerate(policies):
            pairs={k:np.column_stack([v[j],v[0]-v[j],v[0]]) for k,v in results.items()}
            a=np.stack(list(pairs.values()))
            delta=a[:,:,1].mean(1)
            ci='undefined horizon'
            if np.isfinite(a).all():
                lo,hi=np.asarray(intervals(pairs))[:,1]
                ci=f'[{lo:.5f}, {hi:.5f}]'
            lines.append(f'{policy} | {a[:,:,0].mean():.5f} | {delta.mean():.5f} | {(delta>0).sum()} / {(delta==0).sum()} / {(delta<0).sum()} | {ci}')
    table(X/(p+'-X3-groups.csv'),rows)
    table(X/(p+'-X3-markets.csv'),markets)
    atomic(X/(p+'-X3.md'),'\n'.join(lines)+'\n')
