"""Fresh common post-fit bank. Restore original, compressed, Y and merged adapter subjects."""
from .common import *
from . import dense,readout,lowrank,compressed,queue
from .interventions import absolute
import torch,secrets
D=W/'extension-v1'

def seal(j):
    roster={}
    for job in parse(D/'jobs.json'):
        if job['branch'] not in ['bank','sender','receiver','naming-students','retained','naming-check','to-native','to-Y']:continue
        folder=W/job['id']
        status=queue.state(job)['status']
        if status!='succeeded':continue
        slots={}
        for name in job['slots']:
            p=folder/(name+'.json')
            if not p.exists():continue
            row=parse(p)
            if not row['safe']:continue
            if 'adapter' in row:
                ref=absolute(folder,row['adapter'])
                slots[name]=dict(kind='adapter',spec=job['spec'],ref=ref,metadata=digest(p))
            elif 'weights' in row:slots[name]=dict(kind='dense',ref=absolute(folder,row['weights']))
            elif 'endpoint' in row:slots[name]=dict(kind='Y',ref=dict(path=row['endpoint'],hash=row['sha']))
            else:raise ValueError('unknown fit format')
            if 'ema' in row:slots[name+'-ema']=dict(kind='dense',ref=absolute(folder,row['ema']))
        for rec in slots.values():verify(rec['ref'])
        roster[job['id']]=slots
    write_once(D/'roster.json',roster)
    if not (D/'entropy').exists():write_once(D/'entropy',secrets.randbits(128))
    entropy=parse(D/'entropy')
    for domain in 'cp':
        bank=dict(market=[readout.design.make(entropy,domain,i) for i in range(128)],
            classification=list(readout.classify(readout.design.rng(entropy,domain),domain)))
        write_once(D/(domain+'.json'),bank)
    write_once(D/'bank.json',{f:digest(D/f) for f in ['roster.json','entropy','c.json','p.json']})
    return 'post-fit bank sealed'

def run(j):
    for f,h in parse(D/'bank.json').items():require(digest(D/f)==h,'changed bank')
    source=j['source']
    folder=W/source
    if j['old']:
        refs={name:dict(kind='dense',ref=ref) for name,ref in j['refs'].items()}
    else:
        roster=parse(D/'roster.json')
        if source not in roster or not roster[source]:return 'held: no safe endpoint'
        refs=roster[source]
    for i,(name,rec) in enumerate(refs.items()):
        d=dense.init(j)
        ref=rec['ref']
        if rec['kind']=='adapter':
            require(digest(folder/(name+'.json'))==rec['metadata'],'adapter metadata')
            lowrank.restore_adapter(d,folder,name,rec['spec'])
        elif rec['kind']=='Y':
            state=torch.load(verify(ref),map_location='cpu',weights_only=True,mmap=True)['weights']
            require(set(state)==set(d.base),'Y mask')
            dense.fit.reset(d,state)
        elif ref:
            state=compressed.load(ref)
            require(set(state)<=set(d.base),'projection mask')
            with torch.no_grad():
                for k,v in state.items():d.params[k].copy_(v)
            del state
        @torch.no_grad()
        def encode(lines):return torch.cat([dense.fit.encode(d,lines[x:x+16]).cpu() for x in range(0,len(lines),16)]).numpy()
        for t,domain in enumerate('cp'):
            file=Path(name+domain+'.json')
            if file.exists():verify(parse(file));continue
            bank=parse(D/(domain+'.json'))
            prices=readout.markets(bank['market'],encode)
            preferences=[]
            for n,e in enumerate(bank['classification']):
                preferences.append(readout.head(domain,e,encode)[0])
                if n%16==15:tick((2*i+t)*128+n+1,len(refs)*256,'fresh post-fit readouts')
            write_once(file,save_np(file.with_suffix('.npz'),preference=preferences,**prices))
        del d
    return 'post-fit arrays sealed'
