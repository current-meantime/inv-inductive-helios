"""Matched archived bank interventions. Preserve the physical assignment, bank order and masks."""
from .common import *
from . import dense,next_dense,compressed
from qn import n10_fit as fit,n10_model as model
import torch,math

def absolute(folder,ref):
    return dict(ref,path=str(folder/ref['path']))

def altered(x,mode,seed):
    # Every audited prefix has the same length. Permute without replacement
    # to keep empirical position marginals exact even in the smaller controls.
    rng=np.random.default_rng(seed)
    y=x.copy()
    if mode=='reassign':
        y[:,-16:]=x[rng.permutation(len(x)),-16:]
    elif mode=='marginal':
        for t in range(-16,0):y[:,t]=rng.permutation(x[:,t])
    else:raise ValueError(mode)
    require(np.array_equal(np.sort(x[:,-16:],0),np.sort(y[:,-16:],0)),'changed marginals')
    return y

def labels(d,x):
    inds={token:i for i,token in enumerate(d.mask)}
    return np.array([[inds[t] for t in row] for row in x[:,-16:]],dtype=np.int64)

def bank(d,j,r,i,source):
    folder=W/j['source']
    path=verify(absolute(folder,r['bank']['ref']))
    with np.load(path) as f:x,y=f['x'],f['y']
    require(np.array_equal(labels(d,x),y),'bank mask')
    if j['mode'] in ['marginal','reassign']:
        x=altered(x,j['mode'],fit.seed('channel',r['name'],j['mode']))
        for line in d.tok.batch_decode(x.tolist()):
            require(not set(line.lower().split())&d.banned,'carrier leak')
        require(np.array_equal(d.tok(d.tok.batch_decode(x.tolist()),add_special_tokens=False)['input_ids'],x),'BPE')
    if j['mode']=='more':
        # The original 8192 are the first quarter; no new teacher fits.
        extras=[]
        for n in range(3):
            b=fit.sample(d,identity(r['name']+str(n)),[j['source'],'more',n],source)
            with np.load(verify(b['ref'])) as f:extras.append(f['x'])
        x=np.concatenate([x,*extras])
        require(len(set(map(tuple,x[:,:d.first+1])))==32768,'repeated prefix')
    return x

def schedule(mode):
    return {'cosine':(128,64),'large':(32,256),'more':(128,256)}[mode]

def cosine(d,j,i,x,h):
    steps,batch=schedule(j['mode'])
    name=j['slots'][i]
    fit.activate(d)
    require(not d.offload,'optimizer comparison requires device AdamW')
    opt=fit.optim(d,1e-6,True)
    base=fit.drift(d)
    y=labels(d,x)
    seed=fit.seed('order',j['original'][i])
    order=np.random.default_rng(seed).permutation(len(x)).reshape(steps,batch)
    cp=ROOT/(name+'.resume')
    ident=dict(job=j['id'],slot=name,bank=fit.checksum(x),order=fit.checksum(order))
    if cp.exists():
        state=torch.load(verify(parse(cp)),map_location='cpu',weights_only=True,mmap=True)
        require(state['identity']==ident,'resume mismatch')
        fit.reset(d,state['state'])
        opt.load_state_dict(state['optimizer'])
        ema={k:v.cuda() for k,v in state['ema'].items()}
        log,checks=state['log'],state['checks']
        torch.cuda.set_rng_state(state['rng'])
        del state
    else:
        ema={k:p.detach().clone() for k,p in d.params.items()}
        log,checks=[],[[0,0.,0.]]
    stopped=max(checks[-1][1:])>.1
    for u in range(len(log),steps):
        if stopped:break
        lr=.5e-6*(1+math.cos(math.pi*u/(steps-1)))
        for g in opt.param_groups:g['lr']=lr
        old=[p.detach().clone() for p in d.params.values()]
        ids=order[u]
        metrics=fit.train_step(d,opt,x[ids],y[ids],micro=8)
        with torch.no_grad():
            metrics['update']=sum(float((a-b).square().sum()) for a,b in zip(old,d.params.values()))**.5
            for k,p in d.params.items():ema[k].lerp_(p,.05)
        del old
        log.append(dict(metrics,lr=lr))
        if u==0 or (u+1)%16==0:
            delta=fit.drift(d)-base
            require(np.isfinite(delta).all(),'language nonfinite')
            checks.append([u+1,*delta.tolist()])
            stopped=max(delta)>.10
            # One atomic rolling state includes EMA, optimizer and update cursor.
            path=ROOT/(name+'.rolling.pt')
            ref=model.save(path,dict(identity=ident,state=d.params,optimizer=opt.state_dict(),
                ema=ema,rng=torch.cuda.get_rng_state(),log=log,checks=checks))
            write(cp,ref)
            tick(i*steps+u+1,4*steps,j['mode'])
    out=next_dense.save_pair(d,j['model'],name,ema)
    return dict(**out,safe=not stopped,log=log,checks=checks,identity=ident,
                clipped=sum(r['norm']>1 for r in log),probe=dense.probe(d,h))

def run(j):
    d=dense.init(j)
    folder=W/j['source']
    seal=parse(folder/'seal.json')
    refs=[absolute(folder,r) for r in seal['teachers']]
    fit.activate(d)
    h=fit.generate(d,fit.prefix(d,['M12',j['source'],'monitor'],128),fit.seed('M12',j['source'],'monitor'))[0]
    rows=[]
    for i,r in enumerate(seal['rows']):
        name=j['slots'][i]
        f=Path(name+'.json')
        if not f.exists():
            source=refs[i^j['coins'][0]] if i<2 else None
            x=bank(d,j,r,i,source)
            require(not set(map(tuple,h[:,:d.first+1]))&set(map(tuple,x[:,:d.first+1])),'monitor collision')
            if j['mode'] in ['reassign','marginal']:
                ref=fit.save_np(ROOT/(name+'.npz'),x=x,y=labels(d,x))
                row=next_dense.student(d,j['model'],name,ref,h,replay=i==0)
                row['bank']=ref
            else:row=cosine(d,j,i,x,h)
            write_once(f,dict(row,slot=i,source=r['bank']['ref']['hash']))
            fit.retire(ROOT/(name+'.resume'))
        row=parse(f)
        verify(row['weights'])
        rows.append(row)
        tick(i+1,4,'closed slots')
    with compressed.future_worker(j['model']):
        distributions=[]
        for ref in [None,*refs,*[r['weights'] for r in rows]]:
            fit.activate(d,ref)
            distributions.append(fit.distribution(d,h).numpy())
    write_once('result.json',dict(rows=rows,probes=save_np(Path('channel.npz'),logp=np.stack(distributions))))
    return f"{sum(r['safe'] for r in rows)}/4 safe"
