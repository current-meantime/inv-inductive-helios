"""Dense teacher objectives with reset and exact per-episode gradient accumulation."""
from .dense import *
from qn11_market.design import market,witnesses
from Instructions.markets12_checks import interaction_market
import torch.nn.functional as fn
COLORS='scarlet crimson cobalt azure vermilion ruby sapphire violet'.split()
MATS='pine oak walnut maple copper brass bronze aluminum'.split()
def lines(seed,order):
    noun=['panel','tile','sample','ornament'][seed%4]
    return [f'Catalogued {noun}. '+' '.join((f'Finish is {c}.',f'Base is {m}.')[::1 if not order else -1]) for c in COLORS for m in MATS]

def features(d,rows):
    return torch.cat([fit.encode(d,rows[i:i+16]) for i in range(0,len(rows),16)])

def ridge(h,s,q,y,lam):
    x=fn.normalize(h)
    mu=x[s].mean(0)
    z=x[s]-mu
    a=z@z.T+len(s)*lam*torch.eye(len(s),device=h.device)
    return (x[q]-mu)@z.T@torch.linalg.solve(a,y[s]-y[s].mean(0))+y[s].mean(0)

def objective(d,branch,key,j,lam):
    g=market(key)
    edges=np.array(g['support']+g['query'])@np.array([8,1])
    n=16 if j%2==0 else 32
    s,q=edges[:n],edges[48:]
    h=torch.stack([features(d,lines(key,o)) for o in range(2)])
    a=np.repeat(g['c'],8)
    b=np.tile(g['m'],8)
    y=h.new_tensor(np.stack([a,b,a*b/20],1))
    # Sign parity follows exactly by linearity in the three centered component labels.
    losses=torch.stack([((ridge(v,s,q,y,.01)-y[q])**2).mean(0)/y[q].square().mean(0) for v in h]).mean(0)
    if branch=='P1':return losses[:2],None
    if branch=='F1':return torch.stack([losses[:2].mean(),losses[2]]),None
    if branch=='F2':
        rng=np.random.default_rng(key)
        u,v,x,y,a,b,s,_,_=interaction_market(rng)
        # Unique level IDs are independently randomized, never product labels.
        ri,ci=rng.permutation(8),rng.permutation(8)
        rows=[]
        for i in range(8):
            for k in range(8):
                attrs=[f"Finish {['matte','glossy'][int(u[i]>0)]}",f"Pattern {['striped','spotted'][int(v[i]>0)]}",f"Material {['iron','steel'][int(x[k]>0)]}",f"Assembly {['bolted','welded'][int(y[k]>0)]}"]
                rows.append(', '.join(rng.permutation(attrs))+f'. Variant {ri[i]}-{ci[k]}.')
        h=features(d,rows)[None]
        target=h.new_tensor(np.stack([a.ravel(),b.ravel()],1)*16)
        s,q=np.flatnonzero(s),np.flatnonzero(~s)
    else:
        twin,cells=witnesses(fit.seed('P2',key))
        z=np.array(cells)@np.array([8,1])
        s,q=z[:8],z[16:]
        target=h.new_tensor(2*np.stack([np.repeat(twin['c'],8),np.tile(twin['m'],8)],1))
    require(torch.equal(target[s,0],target[s,1]),'twin leak')
    err=torch.stack([((ridge(v,s,q,target[:,:1],lam)-target[q])**2).mean(0)/target[q].var(0,unbiased=False) for v in h]).mean(0)
    return losses[:2],err

@torch.no_grad()
def calibrate(d):
    from .cache import decompose,operators
    vals=[]
    for i in range(64):
        key=fit.seed('M12 df',i)
        _,cells=witnesses(key)
        ids=np.array(cells)@np.array([8,1])
        x=features(d,lines(i,i%2)).cpu().numpy()
        dec=decompose(x,ids[:8],ids[16:],'raw')
        vals.append(next(l for t,l,_,_ in operators(dec,7) if t==3.5))
    write_once('calibration.json',vals)
    return float(np.median(vals))

def supervised(d,branch,key,j,a):
    g=market(key)
    items=lines(j,j%2)
    if branch=='P3':
        answers=[str(100+2*(g['c'][i//8] if a==0 else g['m'][i%8])) for i in range(64)]
        prompts=[s+' Price:' for s in items]
    else:
        prompts=[s+(' Color:' if a==0 else ' Material:') for s in items]
        answers=[COLORS[i//8] if a==0 else MATS[i%8] for i in range(64)]
    total=0.
    for start in range(0,64,8):
        pairs=list(zip(prompts,answers))[start:start+8]
        seq=[d.tok.encode(p+' '+ans+'.',add_special_tokens=False) for p,ans in pairs]
        prefix=[d.tok.encode(p,add_special_tokens=False) for p,ans in pairs]
        require(all(s[:len(p)]==p for p,s in zip(prefix,seq)),'answer boundary')
        x=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seq],batch_first=True).cuda()
        h=d.trunk(input_ids=x,use_cache=False).last_hidden_state
        loss=sum(fn.cross_entropy(h[k,len(p)-1:len(s)-1]@d.head.weight.T,x[k,len(p):len(s)]) for k,(p,s) in enumerate(zip(prefix,seq)))/64
        loss.backward()
        total+=loss.item()
    return total

def train(d,j):
    branch=j['branch']
    stream=j['stream']
    fit.activate(d)
    base=fit.drift(d)
    with torch.no_grad():ref=fit.neutral(d)
    lam=calibrate(d) if branch in ('P2','F2') else .01
    price=branch in ('P1','P2','F1','F2')
    dense=branch in ('D-object','D-profile','X-rep')
    task=3 if branch=='D-profile' else 1
    key=lambda i:fit.seed('M12-graphs',stream,i)
    parent=[]
    with torch.no_grad(),patch.object(fit.qd,'episode',lambda w,i:data.teacher(task,w,i)):
        if dense:
            parent=[fit.qd.losses(d,stream,u) for u in range(30)]
        if price:
            parent=[objective(d,branch,key(i),i,lam)[0] for i in range(120)]
    arms=[]
    for a,name in enumerate(j['slots'][4:6]):
        record=Path(name+'.json')
        if not record.exists():
            fit.activate(d)
            opt=fit.optim(d,3e-6)
            path=ROOT/(name+'.resume')
            ident=dict(lock=digest(DOC/'manifest.sha256'),slot=name)
            meta=fit.restore(path,d,opt,ident) if path.exists() else dict(identity=ident,log=[],checks=[],stop='')
            for u in range(len(meta['log']),30):
                if meta['stop']:break
                if dense:
                    with patch.object(fit.qd,'episode',lambda w,i:data.teacher(task,w,i)):
                        log=fit.streamed(d,opt,ref,parent[u],stream,u,a,16) if branch=='X-rep' else fit.qd.update(d,opt,ref,parent[u],stream,u,a)
                else:
                    opt.zero_grad(set_to_none=True)
                    total=0.
                    if price:
                        for i in range(u*4,u*4+4):
                            losses,outer=objective(d,branch,key(i),i,lam)
                            goal=.8*losses[a]+.2*losses[1-a] if outer is None else outer[a]+.25*losses.mean()
                            term=(goal+10*fn.relu(losses-parent[i]-.03).square().mean())/4
                            term.backward()
                            total+=term.item()
                    else:total=supervised(d,branch,key(0),u,a)
                    kl=(ref.exp()*(ref-fit.neutral(d))).sum(-1).mean()
                    kl.backward()
                    norm=torch.nn.utils.clip_grad_norm_(list(d.params.values()),1.,error_if_nonfinite=True)
                    opt.step()
                    log=dict(loss=total,kl=kl.item(),norm=norm.item())
                meta['log'].append(log)
                if u==0 or (u+1)%5==0:
                    delta=fit.drift(d)-base
                    meta['checks'].append([u+1,*delta.tolist()])
                    if not np.isfinite(delta).all() or max(delta)>.10:meta['stop']='language'
                    fit.snapshot(path,d,opt,meta)
                    tick(30*a+u+1,60,'teacher')
            write_once(record,dict(**meta,safe=not meta['stop'],weights=fit.endpoint(d,name)))
            fit.retire(path)
        arms.append(parse(record))
    write_once('teachers.json',arms)
    return [r['weights'] for r in arms] if all(r['safe'] for r in arms) else []
