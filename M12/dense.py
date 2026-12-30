"""Fresh masked imitation, archived X verification and independently committed native fits."""
from .common import *
from qn import n10_fit as fit,n10_data as data
from unittest.mock import patch
import torch,gc

def init(j):
    k=j['model']
    external=not k.startswith('p')
    panel=k if external else 'pythia'
    old=HOME/'work'/panel/DOC
    for name in ('mask.json','preflight.json') if external else ('mask.json',):
        atomic(DOC/name,(old/name).read_bytes(),immutable=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    write_once(DOC/'manifest.sha256',dict(job=j,lock=digest(M/'lock.json')))
    for name,h in bases[k]['files'].items():
        require(digest(HOME/'models'/k/name)==h,'base changed '+k)
    b='o' if external else 'ap' if j['branch']=='D-profile' else 'ac'
    d=fit.load(b,0 if external else int(k[1:]))
    write_once('modules.json',dict(trainable=list(d.params),mask=d.mask,first=d.first))
    return d

@torch.no_grad()
def probe(d,x):
    t=torch.tensor(x[:4,:-1],device='cuda')
    h=d.trunk(input_ids=t,use_cache=False).last_hidden_state[:,d.first:]
    logits=h@d.head.weight.T
    z=logits[:,:,d.mask]
    lp=z.log_softmax(-1)
    torch.testing.assert_close(lp,z-z.logsumexp(-1,keepdim=True),atol=2e-5,rtol=2e-5)
    y=torch.tensor(x[:4,d.first+1:],device='cuda')
    indices=torch.tensor([d.mask.index(int(i)) for i in y.flatten().tolist()],device='cuda')
    ce=torch.nn.functional.cross_entropy(z.flatten(0,1),indices)
    torch.testing.assert_close(ce,-lp.flatten(0,1)[torch.arange(len(indices)),indices].mean())
    return dict(logits=fit.parameters_hash([('probe',z)]),ce=ce.item(),
                full_ce=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten()).item(),
                allowed_mass=(z.logsumexp(-1)-logits.logsumexp(-1)).exp().mean().item())

def archive(j):
    p=j['model']
    old=HOME/'work'/p
    os.chdir(old)
    from qn11_market.evaluate import replay
    from qn11_market.audit import verify_predictions
    entry=parse(HOME/f'work/qn11_market/report-{p}.json')[p+'-c']
    verify_predictions(p+'-c',entry)
    gate=result('o-gate')
    verify(parse('ledger/o-gate.json')['state'])
    d=fit.load('o',0)
    audit={}
    for name,(s,w,g,a) in gate['labels'].items():
        if g!=-1:continue
        ref=gate['refs'][name]
        require(entry['audit']['slots'][name]['checkpoint']==ref['hash'],'teacher hash')
        require(set(fit.weights(ref))==set(d.base),'module mask')
        fit.activate(d,ref)
        audit[name]=replay(d,'o',None,name)
        write(W/j['id']/'progress.json',dict(i=len(audit),n=8,label='verified native gaps',updated=time.time()))
    require(len(audit)==8,'incomplete archive')
    write_once(W/j['id']/'archive.json',audit)
    return '8 safe deltas verified'

def archived_pair(j):
    p=j['model']
    old=HOME/'work'/p
    r=next(r for r in parse(old/DOC/'o-teachers.json')['rows'] if r['stream']==j['stream'])
    require(r['safe'],'historical safety')
    return [dict(a['weights'],path=str(old/a['weights']['path'])) for a in r['arms']]

def imitate(d,j,refs):
    group=j['id']
    soft=j['branch'].endswith('-soft')
    total=2 if soft else 4
    rows=[]
    fit.activate(d)
    prompts=fit.prefix(d,['M12',group,'monitor'],128)
    h=fit.generate(d,prompts,fit.seed('M12',group,'monitor'))[0]
    pristine=probe(d,h)
    if soft:
        # Exactly the same pristine AR contexts for both directional KL objectives.
        common=fit.sample(d,identity(group+'-common'),group,None)
    for i,name in enumerate(j['slots'][:total]):
        path=Path(name+'.json')
        if not path.exists():
            source=refs[i^j['coins'][0]] if i<2 else None
            tick(i*128,total*128,'generating '+name)
            bank=common if soft else fit.sample(d,name,group,source)
            with np.load(verify(bank['ref'])) as f:
                x=f['x']
            if soft:
                fit.activate(d,source)
                target=fit.distribution(d,x).exp().numpy()
                lookup={tuple(row):k for k,row in enumerate(x)}
            fit.activate(d)
            require(probe(d,h)==pristine,'reset logits')
            original=fit.train_step
            def step(model,opt,batch,labels,micro):
                if soft:
                    labels=target[[lookup[tuple(row)] for row in batch]]
                out=original(model,opt,batch,labels,micro)
                n=int(next(iter(opt.state.values()))['step'])
                if n==1 or n%16==0:tick(i*128+n,total*128,name)
                return out
            with patch.object(fit,'train_step',step):
                row=fit.student(d,name,bank['ref'],h,1e-6,i==0)
            row.update(bank=bank,initial=pristine,final=probe(d,h),slot=i,name=name)
            write_once(path,row)
            fit.retire(ROOT/(name+'.resume'))
        row=parse(path)
        verify(row['weights'])
        rows.append(row)
    channel=fit.diagnostics(d,h,rows,refs)
    write_once('seal.json',dict(rows=rows,channel=channel,teachers=refs))
    return f"{sum(r['safe'] for r in rows)}/{total} safe"

def run(j):
    if j['branch']=='verify':return archive(j)
    d=init(j)
    if j['branch'].startswith('X-archive') or j['branch']=='X-soft':
        return imitate(d,j,archived_pair(j))
    if j['dep']:
        records=parse(W/j['dep']/'teachers.json')
        return imitate(d,j,[dict(r['weights'],path=str(W/j['dep']/r['weights']['path'])) for r in records])
    from .teachers import train
    refs=train(d,j)
    if not refs:return 'held: teacher safety'
    if j['branch']=='Naming':return 'naming teachers sealed'
    return imitate(d,j,refs)
