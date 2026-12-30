"""Development-only language retry, naming and retention measurements. No endpoint selection."""
from .common import *
from . import dense,teachers,native,readout,compressed
from .interventions import absolute
from qn import n10_fit as fit,n10_measure as measure
import torch

def retry(d,j):
    arms=[]
    for arm,name in enumerate(j['slots'][:2]):
        path=Path(name+'.json')
        if not path.exists():
            fit.activate(d)
            opt=fit.optim(d,1e-6)
            base=fit.drift(d)
            with torch.no_grad():ref=fit.neutral(d)
            cp=ROOT/(name+'.resume')
            ident=dict(job=j['id'],arm=arm)
            record=fit.restore(cp,d,opt,ident) if cp.exists() else dict(identity=ident,checks=[],safe=True,log=[])
            for u in range(len(record['log']),60):
                if not record['safe']:break
                opt.zero_grad(set_to_none=True)
                loss=teachers.supervised(d,'Naming',fit.seed('M12-graphs',j['stream'],0),u,arm)
                kl=(ref.exp()*(ref-fit.neutral(d))).sum(-1).mean()
                kl.backward()
                norm=torch.nn.utils.clip_grad_norm_(list(d.params.values()),1.,error_if_nonfinite=True)
                opt.step()
                record['log'].append([loss,kl.item(),norm.item()])
                if u==0 or (u+1)%5==0:
                    delta=fit.drift(d)-base
                    record['checks'].append([u+1,*delta.tolist()])
                    record['safe']=bool(np.isfinite(delta).all() and max(delta)<=.1)
                    fit.snapshot(cp,d,opt,record)
                    tick(60*arm+u+1,120,'single naming safety retry')
            write_once(path,dict(record,weights=fit.endpoint(d,name)))
            fit.retire(cp)
        arms.append(parse(path))
    write_once('teachers.json',arms)
    return arms

@torch.no_grad()
def check(d,retention):
    scores=[]
    def encode(texts):return torch.cat([fit.encode(d,texts[i:i+16]).cpu() for i in range(0,len(texts),16)]).numpy()
    for e in readout.classify(128855,'c'):
        amb=readout.head('c',e,encode)[0].mean((0,1))
        clean=[]
        for n in (16,32,48):
            lines,y,m,_=measure.case('ac',e,e['clean'],n)
            x=encode(lines)
            h=readout.metrics.readout(x[:m],x[m:],'primary')@y[:m] if retention else measure.fitted(x,y,m)[0]
            clean.extend((.5+.5*np.sign(h*y[m:])).mean(0))
        scores.append([amb[0]/100,amb[2]/100,*clean])
    return np.mean(scores,0)

@torch.no_grad()
def naming(d):
    rows=[]
    for arm,words in enumerate([teachers.COLORS,teachers.MATS]):
        for i,item in enumerate(teachers.lines(0,0)):
            p='New record. '+item+[' Color:',' Material:'][arm]
            vals=native.logits(d,[p]*8,[' '+w+'.' for w in words]).cpu().numpy()
            rows.append(vals[i//8 if arm==0 else i%8])
    return np.array(rows).reshape(2,64).mean(1)

def run(j):
    d=dense.init(j)
    retention=j['branch']=='retain-check'
    folder=W/j['source']
    with compressed.future_worker(j['model']):
        if retention:
            arms=[parse(folder/(name+'.json')) for name in j['teachers']]
        else:
            arms=parse(folder/'teachers.json')
            if not all(r['safe'] for r in arms):
                arms=retry(d,j)
                folder=Path('.')
        if not all(r['safe'] for r in arms):return 'held: stability failure'
        results=[]
        refs=[]
        for i,r in enumerate([None,*arms]):
            fit.activate(d)
            if r:
                if retention:
                    state=torch.load(verify(dict(path=r['endpoint'],hash=r['sha'])),weights_only=True,map_location='cpu')['weights']
                    require(set(state)==set(d.base),'retention mask')
                    fit.reset(d,state)
                else:
                    ref=absolute(folder.resolve(),r['weights'])
                    refs.append(ref)
                    fit.activate(d,ref)
            results.append(np.r_[check(d,retention),[] if retention else naming(d)])
            tick(i+1,3,'development qualification')
        p,a,b=results
        diff=(a[2::2][:3]-b[2::2][:3]-a[3::2][:3]+b[3::2][:3]).mean()/2
        ok=retention or ((a[-2]>p[-2] and b[-1]>p[-1]) and (diff>=.05 or (a[0]-b[0]>=.15 and min(a[1],b[1])>=.85)))
        write_once('development.json',dict(scores=results,refs=refs,interaction=diff,passed=bool(ok)))
        return 'development measured' if ok else 'held: qualification'

def pooled(j):
    rows=[]
    for name in j['sources']:
        f=W/name/'development.json'
        if not f.exists():return 'held: stability failure'
        p,a,b=np.array(parse(f)['scores'])[:,2:].reshape(3,3,2).mean(1)
        rows.append([a[0]-p[0],b[1]-p[1],p[1]-a[1],p[0]-b[0],(a[0]-b[0]+b[1]-a[1])/2])
    z=np.mean(rows,0)
    ok=min(z[:2])>0 and max(z[2:4])<=.03 and z[4]>=.10
    write_once('gate.json',dict(rows=rows,mean=z,passed=bool(ok)))
    return 'retention qualified' if ok else 'held: retention gate'
