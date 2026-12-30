"""M12 isolated records and admission controls shared by workers and supervisor."""
from qn.n10_plan import *
from qn.stage import write_once
import sys
M=HOME/'M12'
W=HOME/'work/M12'
Y=HOME/'YB1'
SIB=HOME.parent/'adapting-learning'
bases=parse(HOME/'tracking/qnative11_market/BASES-expanded.json')
def cfg():
    c=parse(HOME/'control.json')
    for key in ('allowed_gpus','blocked_gpus','m12_gpus'):
        require(isinstance(c[key],list) and all(type(i)==int and i>=0 for i in c[key]),key)
    require(c['dispatch'] in ['run','pause','drain'] and c['max_jobs_per_gpu']>=1,'dispatch')
    return c
def eligible(c):
    ids=set(c['allowed_gpus'])&set(c['m12_gpus'])-set(c['blocked_gpus'])
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        visible=os.environ['CUDA_VISIBLE_DEVICES']
        if not visible:return []
        require(all(v.isdecimal() for v in visible.split(',')),'unsupported GPU assignment')
        ids.intersection_update(map(int,visible.split(',')))
    return sorted(ids)
def tick(i,n,label):
    write(Path('progress.json'),dict(i=i,n=n,label=str(label),updated=time.time()))
    checkpoint_control()
def identity(name):
    return sha(('M12/'+name).encode())[:24]

def checkpoint_control():
    """Park an active worker only at its next safe progress boundary."""
    c=cfg()
    if 'M12_JOB' not in os.environ:return
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    if c['dispatch']=='pause' or os.environ['M12_JOB'] in c['m12_hold'] or (gpu and int(gpu) in c['blocked_gpus']):
        raise InterruptedError('administrative pause')
