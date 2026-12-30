"""L calibration and exact paired sender/receiver fits. Original banks stay immutable."""
from .common import *
from . import dense,lora,teachers,compressed
from .interventions import absolute
from qn import n10_fit as fit,n10_model as model
import torch,gc
from unittest.mock import patch

def configure(d,spec,seed):
    fit.activate(d)
    if spec=='dense':return {}
    if spec=='proj':
        for name,p in d.params.items():p.requires_grad_(p.ndim==2)
        d.params={k:p for k,p in d.params.items() if p.requires_grad}
        return {}
    depth=len(d.trunk.layers)
    blocks=[round((depth-1)*f) for f in (.1,.35,.60,.90)] if spec=='spread' else list(range(d.start,depth))
    require(not d.offload,'adapter incompatible with offload')
    # OLMo early layers are loaded in bf16 in the historical native recipe.
    # Do not silently change precision in the dispersed comparison.
    if spec=='spread' and any(next(d.trunk.layers[i].parameters()).dtype!=torch.float32 for i in blocks):
        raise ValueError('dispersed mask needs FP32 projection masters')
    targets=lora.attach(d.trunk,16 if spec=='spread' else int(spec),seed,blocks)
    d.params={k:p for k,p in d.trunk.named_parameters() if p.requires_grad}
    require(all(v['norm']==0 for v in lora.measure(targets).values()),'initial delta')
    return targets

def drift_ratio(d,targets):
    if targets:
        rows=lora.measure(targets).values()
        return (sum(v['norm']**2 for v in rows)/sum(v['base']**2 for v in rows))**.5
    with torch.no_grad():
        return (sum(float((p.cpu()-d.base[k]).square().sum()) for k,p in d.params.items())/
                sum(float(d.base[k].square().sum()) for k in d.params))**.5

def fit_one(j,name,spec,role,rate,stream,arm,bank=None,cal=False):
    d=dense.init(j)
    base=fit.drift(d)
    with torch.no_grad():ref=fit.neutral(d)
    steps=128 if role=='student' else 30
    if role=='student':
        with np.load(verify(bank)) as f:x,y=f['x'],f['y']
        require(np.array_equal(np.array(d.mask)[y],x[:,-16:]),'carrier identity')
        order=np.random.default_rng(fit.seed('order',j['order'] if cal else name)).permutation(8192).reshape(128,64)
    elif role=='X':
        with torch.no_grad():parent=[fit.qd.losses(d,stream,u) for u in range(30)]
    else:
        lam=teachers.calibrate(d)
        key=lambda i:fit.seed('M12-graphs',stream,i)
        with torch.no_grad():parent=[teachers.objective(d,'P2',key(i),i,lam)[0] for i in range(120)]
    seed=fit.seed('M12-L',name)
    targets=configure(d,spec,seed)
    opt=torch.optim.AdamW([dict(params=[p for p in d.params.values() if (p.ndim>1)==matrix],
        weight_decay=.01 if matrix and role!='student' else 0.) for matrix in (True,False)],lr=rate,foreach=False)
    ident=dict(job=j['id'],name=name,rate=rate,seed=seed,bank=bank)
    path=ROOT/(name+'.resume')
    record=dict(identity=ident,log=[],checks=[[0,0.,0.]],safe=True)
    if path.exists():record=fit.restore(path,d,opt,ident)
    for u in range(len(record['log']),steps):
        if not record['safe']:break
        if role=='student':
            ids=order[u]
            log=fit.train_step(d,opt,x[ids],y[ids],micro=8)
        elif role=='X':
            log=fit.streamed(d,opt,ref,parent[u],stream,u,arm,16)
        else:
            opt.zero_grad(set_to_none=True)
            loss=0.
            for i in range(4*u,4*u+4):
                z,outer=teachers.objective(d,'P2',key(i),i,lam)
                term=(outer[arm]+.25*z.mean()+10*torch.relu(z-parent[i]-.03).square().mean())/4
                term.backward()
                loss+=term.item()
            kl=(ref.exp()*(ref-fit.neutral(d))).sum(-1).mean()
            kl.backward()
            norm=torch.nn.utils.clip_grad_norm_(list(d.params.values()),1.,error_if_nonfinite=True)
            opt.step()
            log=dict(loss=loss,norm=norm.item(),kl=kl.item())
        if u==0 and targets:
            require(any(p.grad is not None and p.grad.abs().max()>0 for k,p in d.params.items() if k.endswith('.B')),'no B gradient')
        record['log'].append(log)
        if u==0 or (u+1)%(16 if role=='student' else 5)==0:
            delta=fit.drift(d)-base
            require(np.isfinite(delta).all(),'language nonfinite')
            record['checks'].append([u+1,*delta.tolist()])
            record['safe']=bool(max(delta)<=.1)
            fit.snapshot(path,d,opt,record)
            tick(u+1,steps,name)
    record['ratio']=drift_ratio(d,targets)
    if targets:
        record['layers']=lora.measure(targets)
        if not cal:record['adapter']=model.endpoint(d,name)
        with torch.no_grad():
            a=fit.neutral(d)
            lora.merge(targets)
            torch.testing.assert_close(a,fit.neutral(d),atol=1e-6,rtol=1e-6)
    elif not cal:
        record['weights']=compressed.write_dense(d.params,j['model'],ROOT/(name+'.m12d'))
    write_once(name+'.json',record)
    fit.retire(path)
    return record

def one(j,name,*args,**kwargs):
    if Path(name+'.json').exists():return parse(name+'.json')
    gc.collect()
    torch.cuda.empty_cache()
    return fit_one(j,name,*args,**kwargs)

def calibrate(j):
    role=j['role']
    rates=[1e-5,3e-5,1e-4,3e-4]
    trials={r:[] for r in rates}
    reference=[]
    for rep in range(2):
        stream=12701+rep
        bank=None
        if role=='student':
            d=dense.init(j)
            bank=fit.sample(d,identity(j['id']+str(rep)),['Lcal',rep],None)['ref']
            del d
        for n,r in enumerate([1e-6 if role=='student' else 3e-6,*rates]):
            # Only pooled drift enters selection. Both task orientations occur once.
            row=one(j,f'cal-{rep}-{n}',j['spec'] if n else 'dense',role,r,stream,rep,bank,True)
            (trials[r] if n else reference).append(row['ratio'] if row['safe'] else None)
    if None in reference or all(None in v for v in trials.values()):return 'held: unstable calibration'
    write_once('rate.json',dict(rate=lora.choose(reference,trials),trials=trials,reference=reference))
    return 'calibration closed'

def rate(j,role):
    if j['spec']=='proj':return 1e-6 if role=='student' else 3e-6
    return parse(W/j['rates'][role]/'rate.json')['rate']

def restore_adapter(d,folder,name,spec):
    record=parse(folder/(name+'.json'))
    targets=configure(d,spec,record['identity']['seed'])
    state=fit.weights(absolute(folder,record['adapter']))
    require(set(state)==set(d.params),'adapter mask mismatch')
    with torch.no_grad():
        for k,p in d.params.items():p.copy_(state[k])
        a=fit.neutral(d)
        lora.merge(targets)
        torch.testing.assert_close(a,fit.neutral(d),atol=1e-6,rtol=1e-6)

def generate(j,folder,name,slot,group):
    d=dense.init(j)
    if j['spec']=='proj':
        state=compressed.load(absolute(folder,parse(folder/(name+'.json'))['weights']))
        with torch.no_grad():
            for k,v in state.items():d.params[k].copy_(v)
    else:restore_adapter(d,folder,name,j['spec'])
    # Already merged into this disposable model. Do not reset to pristine.
    with patch.object(fit,'activate',lambda *args:None):
        return fit.sample(d,slot,group,None)['ref']

def run(j):
    if j['spec']=='spread' and j['model']=='olmo':
        return 'held: dispersed mask crosses BF16 frozen prefix; FP32 parity required'
    if j['branch']=='cal':return calibrate(j)
    if j['branch']=='sender':
        rows=[one(j,name,j['spec'],j['role'],rate(j,j['role']),j['stream'],i) for i,name in enumerate(j['slots'][:2])]
        return 'sender sealed' if all(r['safe'] for r in rows) else 'held: sender safety'
    source=W/j['source']
    seal=parse(source/'seal.json')
    rows=[]
    for i,r in enumerate(seal['rows']):
        bank=absolute(source,r['bank']['ref'])
        # Always train the adapter receiver on the original dense bank.
        rows.append(one(j,j['slots'][i],j['spec'],'student',rate(j,'student'),j['stream'],i,bank))
        if i<2 and parse(W/j['sender']/'ledger.json')['status']=='succeeded':
            a=i^j['coins'][0]
            bank=generate(j,W/j['sender'],j['names'][a],j['slots'][i+4],j['source'])
            write_once(f'origin-{i}.json',dict(sender=j['sender'],name=j['names'][a],bank=bank))
            rows.append(one(j,j['slots'][i+8],j['spec'],'student',rate(j,'student'),j['stream'],i,bank))
            rows.append(one(j,j['slots'][i+6],'dense','student',1e-6,j['stream'],i,bank))
    write_once('result.json',dict(rows=rows))
    return f"{sum(r['safe'] for r in rows)}/{len(rows)} safe"
