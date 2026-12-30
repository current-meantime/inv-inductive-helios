"""O1 CPU batch. Replay all archived X3 arrays before expanding policies on identical offers.

Exploration changes which item is bought and revealed. Keep both greedy and paid
regret. Auxiliary masked learners use exactly the prices observed up to that round.
"""
from functools import lru_cache
import fcntl
from .common import *
from M11X import sequential as seq
from M11X.results import complete

OUT=W/'O1'
POLICIES=['epsilon10','epsilon25','oracle','disagreement']

@lru_cache(maxsize=2)
def design(panel,which):
    batch=seq.design(panel,which)
    src=seq.paths(panel)[1]
    ix={s:i for i,s in enumerate(parse(src/'texts.json'))}
    # M11 cached single-clause ablations exist only in the first wording.
    # Diagonal repeats deliberately use that same masked wording.
    masked=[]
    for kind in ['onlyA','onlyB']:
        rows=[]
        for v in parse(src/'c.json'):
            grid=np.array(v['twins'])@np.array([8,1])
            for o in range(2):
                texts=seq.view(v,kind,order=o)
                rows.extend([[ix[texts[k]] for k in np.r_[grid[:8],grid[16:],grid[:8],grid[:8]]]]*2)
        masked.append(np.array(rows))
    return batch,masked

def rollout(k,batch,policy,uniform,ablation):
    _,offers,hold,ties,coins,a,b,y=batch
    r=np.arange(len(y))
    s=np.tile(np.arange(8),(len(r),1))
    for j,pair in enumerate(offers.transpose(1,0,2)):
        if policy=='oracle':
            score=np.abs((a-b)[r[:,None],pair])
        elif policy=='disagreement':
            score=np.abs(seq.predict(ablation[0],y,s,pair)-seq.predict(ablation[1],y,s,pair))
        else:
            score=seq.predict(k,y,s,pair)
        side=np.where(score[:,0]==score[:,1],ties[:,j],score.argmax(1))
        if policy.startswith('epsilon'):
            side=np.where(uniform[:,j]<int(policy[7:])/100,coins[:,j],side)
        s=np.column_stack([s,pair[r,side]])
    replay=seq.simulate(k,batch,'fixed',s[:,8:])
    # replay's reveal_cost is the price of exploratory action vs best offer.
    return replay

def unit(p,rec,expand):
    batch,masked=design(p,rec['schedule'])
    src=seq.paths(p)[1]
    file=HOME/rec['path']
    require(digest(file)==rec['sha256'],'X3 checksum')
    with np.load(file) as data:
        old=data['values']
    rows=[]
    u=np.random.default_rng(seq.rng('M12 exploration',p,rec['schedule'])).random((128,12)).repeat(4,0)
    for i,name in enumerate(complete(p)[tuple(rec['group'])]):
        with np.load(verify(parse(src/(name+'.commit'))['file'])) as f:
            x=f['x']
        k=seq.kernel(x,batch[0])
        if expand:
            ablation=[seq.kernel(x,ids) for ids in masked]
            rows.append([rollout(k,batch,policy,u,ablation) for policy in POLICIES])
        else:
            for j,policy in enumerate(seq.policies):
                source={'replayA':0,'replayB':1,'paired':1-i%2}.get(policy)
                stream=None if source is None else old[source,0,...,10].astype(int).reshape(-1,12)
                actual=seq.simulate(k,batch,policy,stream)
                np.testing.assert_array_equal(actual,old[i,j])
    return np.asarray(rows)

def main():
    OUT.mkdir(exist_ok=True)
    guard=(OUT/'batch.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[(p,rec) for p in ['fresh','extra'] for rec in parse(seq.X/(p+'-X3-raw.json'))]
    require(len(jobs)==54,'archive count')
    write_once(OUT/'manifest.json',dict(jobs=jobs,fields=seq.fields,policies=POLICIES,
        source=digest(__file__),engine=digest(seq.__file__),lock=digest(M/'lock.json')))
    for phase in ['replay','expansion']:
        for i,(p,rec) in enumerate(jobs):
            cp=OUT/(phase+str(i)+'.json')
            if cp.exists():
                if phase=='expansion':verify(parse(cp))
                else:require(parse(cp)==rec,'changed replay')
                continue
            if cfg()['dispatch']!='run':return
            print(phase,i,p,rec['group'],flush=True)
            rows=unit(p,rec,phase=='expansion')
            write_once(cp,rec if phase=='replay' else save_np(OUT/f'{i}.npz',values=rows))
            write(OUT/'progress.json',dict(phase=phase,completed=i+1,total=len(jobs),updated=time.time()))
if __name__=='__main__':main()
