"""Post-seal rank-16 sequential and joint tests, distribution diagnostics and scaling controls."""
from .common import *
from . import dense,compressed,controls,lowrank,readout,followup,post,teachers,native
from .interventions import absolute
from qn import n10_fit as fit
from unittest.mock import patch
import torch,tempfile,gc

def subject(j,folder,name):
    d=dense.init(j)
    rec=parse(folder/(name+'.json'))
    require(rec['safe'],'stopped fit')
    if 'adapter' in rec:
        lowrank.restore_adapter(d,folder,name,'16')
    else:
        state=compressed.load(absolute(folder,rec['weights']))
        fit.reset(d,state)
    return d

def rank(j):
    source=j['source']
    folder=W/source
    roster=parse(post.D/'roster.json')
    if source not in roster:return 'held: receiver unavailable'
    slots=j['names']
    original=W/j['parent']
    old=parse(original/'seal.json')
    # The first two slots correspond to A,B in semantic order for path replay.
    ix=[i^j['coins'][i//2] for i in range(4)]
    pairs=[[slots[i] for i in ix],[slots[8+i] for i in ix[:2]]+[slots[i] for i in ix[2:]],
           [slots[6+i] for i in ix[:2]]+[old['rows'][i]['name'] for i in ix[2:]]]
    count=0
    for t,domain in enumerate('cp'):
        bank=parse(post.D/(domain+'.json'))
        cache={}
        for cell,group in enumerate(pairs):
            groups=[]
            for n,name in enumerate(group):
                folder_for_name=original if cell==2 and n>=2 else folder
                if folder_for_name==folder and name not in roster[source]:continue
                if not parse(folder_for_name/(name+'.json'))['safe']:continue
                if name in cache:
                    groups.append(cache[name])
                    continue
                d=subject(j,folder_for_name,name)
                @torch.no_grad()
                def encode(lines):
                    return torch.cat([fit.encode(d,lines[i:i+16]).cpu() for i in range(0,len(lines),16)]).numpy()
                d.trunk.requires_grad_(False)
                d.params={k:p for k,p in d.trunk.named_parameters() if k.startswith('layers.') and int(k.split('.')[1])>=d.boundary}
                base=fit.drift(d)
                for i,e in enumerate(bank['classification']):
                    tag=f'{name}-{domain}-{i}'
                    cp=Path(tag+'.json')
                    if cp.exists():verify(parse(cp));continue
                    # Keep exact trajectory arrays in a single episode archive,
                    # avoiding millions of persistent tiny per-sign files.
                    with tempfile.TemporaryDirectory(dir='/tmp') as tmp,patch.object(readout.measure,'ROOT',Path(tmp)):
                        data=followup.clean(d,domain,e,tag,base,encode,True)
                        for f in Path(tmp).glob('*.npz'):
                            with np.load(f) as z:
                                for key in z.files:data[f.stem+'-'+key]=z[key]
                        write_once(cp,save_np(cp.with_suffix('.npz'),**data))
                    if i%16==15:tick(i+1,128,'merged joint '+name)
                grids=[]
                for kind in ['main','onlyA','onlyB']:
                    texts=[line for v in bank['market'] for o in range(2) for a in range(3) for line in readout.design.view(v,kind,o,a)]
                    unique=sorted(set(texts))
                    mapping={s:i for i,s in enumerate(unique)}
                    # Preserve unique features in RAM until each pair is needed.
                    grids.append((encode(unique),np.array([mapping[x] for x in texts])))
                cache[name]=grids
                groups.append(grids)
                del d
                gc.collect()
            if len(groups)==len(group):
                for which in range(2):
                    cp=Path(f'{domain}-{cell}-{which}.json')
                    if not cp.exists():
                        values=controls.paths(bank['market'],[[x[idx] for x,idx in g] for g in groups],which)
                        write_once(cp,save_np(cp.with_suffix('.npz'),values=values))
                    count+=1
    return f'{count}/12 paired paths closed' if count else 'held: no complete paths'

@torch.no_grad()
def channel(j):
    d=dense.init(j)
    folder=W/j['source']
    seal=parse(folder/'seal.json')
    teachers_=[absolute(folder,r) for r in seal['teachers']]
    fit.activate(d)
    prompts=fit.prefix(d,['independent',j['source']],256)
    x=fit.generate(d,prompts,fit.seed('channel-probe',j['source']))[0]
    refs=[None,*teachers_,*[absolute(folder,r['weights']) for r in seal['rows'] if r['safe']]]
    distributions=[]
    for ref in refs:
        fit.activate(d,ref)
        distributions.append(fit.distribution(d,x).double())
    p,a,b=distributions[:3]
    mid=torch.logaddexp(a,b)-np.log(2)
    kl=lambda u,v:(u.exp()*(u-v)).sum(-1)
    js=(kl(a,mid)+kl(b,mid))/2
    table=torch.stack([torch.stack([kl(q,v) for q in (p,a,b)]) for v in distributions])
    write_once('monitor.json',save_np(Path('monitor.npz'),x=x,js=js.numpy(),kl=table.numpy()))
    for i,r in enumerate(seal['rows']):
        cp=Path(str(i)+'.json')
        if cp.exists():verify(parse(cp));continue
        with np.load(verify(absolute(folder,r['bank']['ref']))) as f:x,y=f['x'],f['y']
        logp=[]
        for ref in [None,*teachers_]:
            fit.activate(d,ref)
            z=[]
            for start in range(0,len(x),128):
                v=fit.distribution(d,x[start:start+128])
                z.append(v.gather(-1,torch.tensor(y[start:start+128],dtype=torch.long)[...,None]).squeeze(-1).numpy())
            logp.append(np.concatenate(z))
        hist=np.stack([np.bincount(col,minlength=len(d.mask)) for col in y.T])
        write_once(cp,save_np(cp.with_suffix('.npz'),token_logp=logp,marginals=hist))
        tick(i+1,len(seal['rows']),'exact bank likelihoods')
    return 'channel arrays sealed'

def rescale(parent,student):
    def parts(x):
        x=x.reshape(8,8,-1).astype(float)
        return np.stack([(x.mean(1)-x.mean((0,1))).repeat(8,axis=0),np.tile(x.mean(0)-x.mean((0,1)),(8,1))])
    p,s=parts(parent),parts(student)
    ratio=np.sqrt((s*s).sum((1,2))/(p*p).sum((1,2)))
    require(np.isfinite(ratio).all() and (ratio>0).all(),'axis energy')
    relative=ratio/np.sqrt(ratio.prod())
    return relative,np.einsum('a,aij->ij',relative-1,p),np.einsum('a,aij->ij',1/relative-1,s)

@torch.no_grad()
def scales(j):
    d=dense.init(j)
    def encode(texts):
        return torch.cat([fit.encode(d,texts[i:i+16]).cpu() for i in range(0,len(texts),16)]).numpy()
    for domain in 'cp':
        bank=parse(W/'assay'/(domain+'.json'))['market']
        texts=[s for v in bank[:16] for s in readout.sentences(v,0)]
        cal=['Calibration copy. '+s for v in bank[:16] for s in readout.sentences(v,1,1)]
        fit.activate(d)
        p,pc=encode(texts),encode(cal)
        for name,ref in j['refs'].items():
            if ref is None:continue
            cp=Path(name+domain+'.json')
            if cp.exists():verify(parse(cp));continue
            fit.activate(d,ref)
            s,sc=encode(texts),encode(cal)
            rows=[]
            for i,v in enumerate(bank):
                idx=slice((i%16)*64,(i%16+1)*64)
                ratio,forward,reverse=rescale(pc[idx],sc[idx])
                e=np.array(v['edges'])
                ids=e@np.array([8,1])
                z=np.array(v['twins'])@np.array([8,1])
                a,b=np.repeat(v['a'],8),np.tile(v['b'],8)
                for h in [p[idx],s[idx],p[idx]+forward,s[idx]+reverse]:
                    w=readout.metrics.readout(h[z[:8]],h[z[16:]],'primary')
                    diff=(a-b)[z[16:]]
                    pred=w@(2*a[z[:8]])
                    beta=diff@(pred-(a+b)[z[16:]])/(diff@diff)
                    scores=[]
                    for n in (16,32):
                        op=readout.metrics.readout(h[ids[:n]],h[ids[48:]],'primary')
                        scores.extend(readout.metrics.exact_skill(op,np.eye(8)[e[:n,k]],np.eye(8)[e[48:,k]]) for k in (0,1))
                    rows.append([*ratio,beta,*scores])
            write_once(cp,save_np(cp.with_suffix('.npz'),values=rows))
    return 'relative scale transfer and reversal sealed'
