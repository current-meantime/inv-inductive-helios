"""Recompute paired estimates, conditional intervals and exact assignment tests from market rows."""
import csv,json,sys
from pathlib import Path
import numpy as np
from itertools import product
from collections import defaultdict

def flips(x):
    # Subset sums count flipped assignments at least as large as observed.
    sums=np.zeros(1)
    for value in x:
        sums=np.r_[sums,sums+value]
    return float((sums<=1e-12).mean())

def intervals(groups):
    """Resample whole streams together across parents and paired markets within roster."""
    rng=np.random.default_rng(1110311)
    buckets=defaultdict(lambda:defaultdict(list))
    for (p,w,g),a in groups.items():
        buckets[w][p].append(a)
    streams=list(buckets.values())
    values=[]
    for _ in range(100):
        batch=100
        schedules=rng.integers(32,size=(batch,4,32))*4+np.arange(4)[None,:,None]
        weights=np.zeros((batch,128))
        np.add.at(weights,(np.arange(batch)[:,None],schedules.reshape(batch,128)),1/128)
        draws=rng.integers(len(streams),size=(batch,len(streams)))
        numerator=np.zeros((batch,128,3))
        denominator=np.zeros(batch)
        for col in draws.T:
            for j,stream in enumerate(streams):
                where=np.flatnonzero(col==j)
                for rows in stream.values():
                    ix=rng.integers(len(rows),size=(len(where),len(rows)))
                    numerator[where]+=np.array(rows)[ix].sum(1)
                    denominator[where]+=len(rows)
        values.extend(np.einsum('bi,bij->bj',weights,numerator)/denominator[:,None])
    return np.percentile(values,[2.5,97.5],axis=0).tolist()

def analyze(path,confirm=False):
    data=defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            key=tuple(int(r[k]) for k in ('parent','stream','draw','arm'))
            i=int(r['market'])
            if i in data[key]:
                raise ValueError('duplicate cell')
            data[key][i]=[float(r[k]) for k in ('A','B','cost_zero')]
    x={k:np.asarray([v[i] for i in range(128)]) for k,v in data.items()}
    result={}
    for role in ['teacher','student']:
        groups=sorted({k[:3] for k in x if (k[2]==-1 if role=='teacher' else k[2]>=0)})
        contrasts=defaultdict(dict)
        for g in groups:
            if all((*g,j) in x for j in (0,1)):
                contrasts['direct'][g]=x[*g,0]-x[*g,1]
            if all((*g,j) in x for j in range(4)):
                contrasts['neutral'][g]=x[*g,2]-x[*g,3]
                contrasts['matched'][g]=contrasts['direct'][g]-contrasts['neutral'][g]
                contrasts['complete_direct'][g]=contrasts['direct'][g]
        for tag,rows in contrasts.items():
            vals=np.array([v.mean(0) for v in rows.values()])
            estimate=dict(n=len(rows),mean=vals.mean(0).tolist(),positive=(vals>0).sum(0).tolist(),interval=intervals(rows))
            for axis,key in enumerate(['parent','stream']):
                ids=np.array(list(rows))[:,axis]
                estimate[key]={str(j):dict(mean=vals[ids==j].mean(0).tolist(),
                    leave_out=vals[ids!=j].mean(0).tolist() if np.any(ids!=j) else None) for j in np.unique(ids)}
            expected=set(product(range(1,7),range(11101,11104),[0]))
            if confirm and tag=='direct' and role=='student' and set(rows)==expected:
                p=np.array([flips(v) for v in vals[:,:2].T])
                estimate['p']=p.tolist()
                estimate['holm']=np.maximum(p,min(1.,2*p.min())).tolist()
            result[role+'_'+tag]=estimate
    return result

if __name__=='__main__':
    folder=Path(sys.argv[1])
    doc=json.loads((folder/'combined.json').read_text())
    for key,entry in doc['panels'].items():
        calc=analyze(folder/(key+'-market.csv'),entry['confirm'])
        if calc!=entry['estimates']:
            raise ValueError('recomputation mismatch '+key)
    print('Reproduced all available paired estimates')
