"""Score blinded feature banks, retain all private predictions, seal before attribution."""
from .metrics import *
from qn.stage import write_once
import csv

def score_one(v,x,ix):
    cache={}
    def get(kind,order,alt=0):
        k=kind,order,alt
        if k not in cache:
            cache[k]=x[[ix[line] for line in view(v,*k)]]
        return cache[k]
    arrays={}
    for order in range(2):
        for mode,kind,test in [('primary','main',order),('weak','main',order),('standard','main',order),('cross','main',1-order),
                               ('context','context',order),('onlyA','onlyA',order),('onlyB','onlyB',order)]+(
                               [('noun','noun',order),('age','age',order)] if v['domain']=='c' else []):
            z=evaluate(v,get,mode,order,test,kind)
            if kind=='context':
                require(np.max(np.abs(z['A/16/pred']))<1e-8,'context leakage')
            arrays.update({f'{mode}/{order}/{k}':value for k,value in z.items()})
    return arrays

def endpoints(a,mode='primary'):
    def avg(tag):
        return (a[f'{mode}/0/{tag}']+a[f'{mode}/1/{tag}'])/2
    m={}
    for n in (16,32,48):
        skills=avg(f'A/{n}/skills')
        m[f'x{n}'],m[f'y{n}']=skills.T
        m[f'A{n}']=skills[:,0]-skills[:,1]
        m[f'mae{n}'],m[f'rmse{n}']=avg(f'A/{n}/error').T
    m['A']=(m['A16']+m['A32'])/2
    m['low_minus_48']=m['A']-m['A48']
    for label in ['zero','small','large']+[t+str(k) for t in ('true','placebo') for k in (1,2,4,8)]:
        proj=[]
        for sign in (-1,0,1):
            tag=f'B/{label}/{sign}'
            p=avg(tag+'/projection')
            proj.append(p[:,0])
            choice=avg(tag+'/choices')
            for j,kind in enumerate(('all','conflict','agreement','axisTie')):
                m[f'{label}_{sign}_{kind}']=choice[:,j,3]
            for r in (.1,.5,1.):
                m[f'{label}_{sign}_mix{r}']=choice[:,1,3]*r+choice[:,2,3]*(1-r)
        m['B_'+label]=np.mean(proj,0)
        # Within each arm half the B-world minus A-world conflict regret.
        # Differencing this quantity between A and B arms yields symmetric cost.
        m['cost_'+label]=(m[label+'_-1_conflict']-m[label+'_1_conflict'])/2
    m['B']=m['B_zero']
    m['dose4_change']=m['B']-m['B_true4']
    m['dose4_placebo_difference']=m['B_placebo4']-m['B_true4']
    return m

def run(panel):
    src=W/('features-'+panel)
    out=W/('scores-'+panel)
    out.mkdir(exist_ok=True)
    names=parse(src/'done.json')
    ix={s:i for i,s in enumerate(parse(src/'texts.json'))}
    banks={k:parse(src/(k+'.json')) for k in ('cp' if panel in ('h','fresh') else 'c')}
    write_once(out/'lock.json',dict(inputs={p.name:digest(p) for p in src.glob('*.json')},
        rules={k:digest(HOME/'qn11_market'/k) for k in ('metrics.py','design.py','scoring.py')}))
    commits={}
    for j,(name,h) in enumerate(names.items(),1):
        cp=src/(name+'.commit')
        require(digest(cp)==h,'feature commit')
        with np.load(verify(parse(cp)['file'])) as f:
            x=f['x']
        for domain,bank in banks.items():
            tag=domain+'-'+name
            path=out/(tag+'.commit')
            if not path.exists():
                rows=[score_one(v,x,ix) for v in bank]
                arrays={k:np.stack([r[k] for r in rows]) for k in rows[0]}
                raw=save_np(out/(tag+'.npz'),**arrays)
                summary=save_np(out/(tag+'-summary.npz'),**endpoints(arrays))
                write_once(path,[raw,summary])
                del rows,arrays
            for ref in parse(path):
                verify(ref)
            commits[tag]=digest(path)
        msg=f'{panel} blinded scores {j}/{len(names)}'
        atomic(OUT/(panel+'-scores.md'),msg+'\n')
        print(msg,flush=True)
    write_once(out/'sealed.json',commits)

if __name__=='__main__':
    run(sys.argv[1])
