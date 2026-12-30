"""Single-node M12 supervisor. Workers inherit the workspace lease and a single GPU."""
from .common import *
from qn.dispatch import inventory
import subprocess,fcntl,datetime,traceback

def state(j):
    path=W/j['id']/'ledger.json'
    return parse(path) if path.exists() else dict(status='pending')

def save(j,**changes):
    write(W/j['id']/'ledger.json',dict(state(j),updated=time.time(),**changes))

def worker(j):
    os.chdir(W/j['id'])
    try:
        require(digest(M/'lock.json')==(M/'lock.sha256').read_text().strip(),'lock digest')
        for f,h in parse(M/'lock.json')['files'].items():
            require(digest(HOME/f)==h,'changed source '+f)
        if j['cpu']:from .cache import run
        elif j['branch']=='YB1':from .bridge import run
        else:from .dense import run
        message=run(j)
        save(j,status='held' if message.startswith('held') else 'succeeded',detail=message,end=time.time())
    except InterruptedError as e:
        save(j,status='paused',detail=str(e),end=time.time())
    except BaseException as e:
        traceback.print_exc()
        save(j,status='failed',detail=str(e)[:150],end=time.time())
        raise

def render(jobs,c,free):
    now=time.time()
    rows=[]
    for j in jobs:
        r=state(j)
        folder=W/j['id']
        status=r['status']
        detail=r.get('detail','')
        if status=='pending' and j['dep']:
            dep=parse(folder.parent/j['dep']/'ledger.json')['status'] if (folder.parent/j['dep']/'ledger.json').exists() else 'pending'
            if dep!='succeeded':status='blocked' if dep in ('failed','held') else 'waiting'
        u=folder/'progress.json'
        progress=parse(u) if u.exists() else None
        elapsed=r.get('end',now)-r['start'] if 'start' in r else 0
        eta='–'
        cursor='–'
        if progress:
            i,n=progress['i'],progress['n']
            cursor=f'{i:g}/{n}'
            if status=='running':
                detail=progress['label']
                if i and i<n:
                    eta=time.strftime('%m-%d %H:%M',time.gmtime(now+elapsed*(n-i)/i))
        if status=='succeeded':cursor='done'
        stamp=time.strftime('%m-%d %H:%M',time.gmtime(progress['updated'] if progress and status=='running' else r['updated'])) if 'updated' in r else '–'
        rows.append((f"[{j['id']}](work/M12/{j['id']}/worker.log)" if 'start' in r else j['id'],status,str(r.get('gpu','–')),cursor,f'{elapsed/60:.1f}',eta,stamp,j['dep'] or '–',detail.replace('|','/').replace('\n',' ')))
    from collections import Counter
    counts=Counter(r[1] for r in rows)
    lines=['# Markets 12 · live queue','',time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())+f" · {c['dispatch']} · {shutil.disk_usage(W).free/2**30:.0f} GiB free",'',
        ' · '.join(f'**{v} {k}**' for k,v in counts.items()),'',f"Blocked GPUs {c['blocked_gpus']} · eligible {eligible(c)} · {c['max_jobs_per_gpu']} jobs/card · free MiB {free}",'',
        '[Control](control.json) · [Lock](M12/LOCK.md) · [Scope and exclusions](M12/REPORT.md) · [Registry](work/M12/jobs.json)','',
        'ETA is UTC, extrapolated within the current phase only. Blank means insufficient measurements. Jobs with no worker are listed in the scope report.','',
        'Job | Status | GPU | Phase cursor | Active min | ETA UTC | Updated UTC | Dependencies | Detail','---|---|---|---|---:|---|---|---|---']
    for row in sorted(rows,key=lambda r: ['running','paused','failed','held','succeeded','pending','waiting','blocked'].index(r[1])):
        lines.append(' | '.join(row))
    atomic(HOME/'queue.md','\n'.join(lines)+'\n')

def main(jobs):
    guard=(W/'scheduler.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={}
    while True:
        for name,(proc,gpu,j) in list(active.items()):
            if proc.poll() is not None:
                del active[name]
                if state(j)['status']=='running':save(j,status='failed',detail='lost worker',end=time.time())
        c=cfg()
        free,pids=inventory()
        waiting=False
        launched=set()
        for j in jobs:
            name=j['id']
            if name in active or state(j)['status'] not in ('running','pending','paused'):continue
            if j['dep'] and state(dict(id=j['dep']))['status']!='succeeded':continue
            if name in c['m12_hold'] or c['dispatch']!='run':continue
            if state(j)["status"]=="paused" and state(j)["gpu"] in c["blocked_gpus"]:continue
            waiting=True
            if shutil.disk_usage(W).free<max(40,c['disk_reserve_gib'])*2**30:break
            gpu='cpu'
            if j['cpu']:
                if sum(g=='cpu' for _,g,_ in active.values())>=2:continue
            else:
                options=[]
                for i in eligible(c):
                    own={proc.pid for proc,g,_ in active.values() if g==i}
                    if i in launched or free[i]<c['min_free_vram_mib'] or len(own)>=c['max_jobs_per_gpu'] or not own<=pids[i]:continue
                    options.append((bool(pids[i]-own),len(own),-free[i],i))
                if not options:continue
                gpu=min(options)[-1]
                launched.add(gpu)
            folder=W/name
            folder.mkdir(exist_ok=True)
            env=dict(os.environ,M12_JOB=name,CUDA_VISIBLE_DEVICES='' if gpu=='cpu' else str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                QN_PANEL=j['model'] if j['model'] in ('olmo','llama','gemma270','gemma1b') else 'pythia',
                HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            save(j,status='running',gpu=gpu,start=time.time())
            with (folder/'worker.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u','-m','M12.queue',name],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(guard.fileno(),))
            active[name]=(proc,gpu,j)
        render(jobs,c,free)
        if not active and not waiting:break
        time.sleep(8)
if __name__=='__main__':
    jobs=parse(W/'jobs.json')
    if len(sys.argv)==1:main(jobs)
    elif sys.argv[1]=='plan':render(jobs,cfg(),{})
    else:worker(next(j for j in jobs if j['id']==sys.argv[1]))
