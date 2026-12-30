"""Frozen first-pass M12 assays after cohort closure, with physical IDs only.

Use four new sentence forms in each market domain and sixteen distinct mixed
test rosters for Q8. Reuse historical fitted head, balanced mirrors, exact A,
projection and both signed regrets. No label decoding or test-driven selection.
"""
from .common import *
from qn11_market import design,metrics,scoring
from qn import kernels,n10_measure as measure
import itertools

def classify(seed,domain):
    rng=np.random.default_rng(seed)
    rosters=design.DES['a'+domain+'-test']
    axes=[sorted(set(itertools.chain.from_iterable(r[k] for r in rosters))) for k in range(2)]
    seen={tuple(sorted(r[k])) for r in rosters for k in range(2)}
    for i in range(16):
        words=[]
        for axis in axes:
            require(len(axis)>8,'insufficient lexical pool')
            for _ in range(1000):
                subset=rng.choice(axis,8,replace=False).tolist()
                key=tuple(sorted(subset))
                if key not in seen:
                    seen.add(key)
                    words.append(subset)
                    break
            else:raise ValueError('roster exhausted')
        for j,(_,_,_,meta) in enumerate(itertools.islice(kernels.rules(0,int(rng.integers(2**50)),0),8)):
            e=kernels.construct(domain,i,j,words,meta['labels'],int(rng.integers(2**50)))
            e['words']=words
            yield e

def sentences(v,order,alt=0):
    names=('Color','Material') if v['domain']=='c' else ('Occupation','Leisure activity')
    def field(name,value):
        return [f'{name} on file is {value}.',f'{name} appears as {value}.',
                f'{name} was recorded as {value}.',f'{name} in the register is {value}.'][(v['t']+alt)%4]
    return [' '.join([field(names[0],x),field(names[1],y)][::1 if order==0 else -1])
            for x in v['x'] for y in v['y']]

def markets(bank,encode):
    texts=sorted({s for v in bank for o in range(2) for alt in range(3) for s in sentences(v,o,alt)})
    features=encode(texts)
    index={s:i for i,s in enumerate(texts)}
    raw={}
    for v in bank:
        def get(kind,o,alt=0):
            require(kind=='main','unexpected rendering')
            return features[[index[s] for s in sentences(v,o,alt)]]
        for o in range(2):
            for k,val in metrics.evaluate(v,get,'primary',o,o,'main').items():
                if k.startswith(('A/','B/')):
                    raw.setdefault(f'primary/{o}/'+k,[]).append(val)
    raw={k:np.stack(v) for k,v in raw.items()}
    e=scoring.endpoints(raw)
    return dict(**raw,A=e['A'],B=e['B'],normalized_cost=e['cost_zero']/64)

def head(domain,e,encode):
    out=[]
    for trial in e['amb']:
        lines,y,m,_=measure.case('ac' if domain=='c' else 'ap',e,trial,16)
        x=encode(lines)
        labels=y[:,0]
        z,_,diag=measure.fitted(x,np.column_stack([labels,-labels]),m)
        require(np.allclose(z[:,0],-z[:,1],atol=1e-7),'complement')
        out.append((measure.preference(z[:,0],labels[m:]),z[:,0],labels[m:],diag))
    return [np.stack(column) for column in zip(*out)]

def run(j):
    from . import dense
    import torch
    d=dense.init(j)
    @torch.no_grad()
    def encode(texts):
        return torch.cat([dense.fit.encode(d,texts[i:i+16]).cpu() for i in range(0,len(texts),16)]).numpy()
    root=W/'assay'
    seed=parse(root/'entropy.json')
    names=j['refs']
    for i,(name,ref) in enumerate(names.items()):
        dense.fit.activate(d,ref)
        for t,domain in enumerate('cp'):
            bank=parse(root/(domain+'.json'))
            target=Path(name+domain+'.commit')
            if target.exists():
                for file in parse(target):verify(file)
                continue
            rows=markets(bank['market'],encode)
            files=[save_np(Path(name+domain+'-price.npz'),**rows)]
            headrows=[]
            for n,e in enumerate(bank['classification']):
                headrows.append(head(domain,e,encode))
                if n%16==15:tick((2*i+t)*128+n+1,len(names)*256,'frozen readouts')
            files.append(save_np(Path(name+domain+'-head.npz'),**dict(zip(['pref','gap','truth','diag'],map(np.stack,zip(*headrows)),strict=True))))
            write_once(target,files)
    return 'blinded readouts sealed'

def test():
    # Disposable fixture, not a production seed.
    rng=np.random.default_rng(42)
    def encode(x):return rng.normal(size=(len(x),64))
    for domain in 'cp':
        bank=list(classify(99,domain))
        require(len(bank)==128,'bank size')
        head(domain,bank[0],encode)
        out=markets([design.make(99,domain,0)],encode)
        require(np.isfinite(out['normalized_cost']).all(),'invalid regret')
    print('frozen pricing and fitted-head fixtures passed')
if __name__=='__main__':test()
