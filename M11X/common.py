"""Frozen supplementary schedules, storage and calibration text."""
from qn11_market.design import *
from qn.stage import write_once
X=HOME/'M11X'
RAW=HOME/'work/M11X'
panels=['olmo','llama','gemma270','gemma1b','extra','fresh']
days=np.array([1,3,10,30,90,365,3650,73000])
train=[1,10,30,90,365,73000]
test=[3,45,540,3650,23725]+train
def paths(p):
    base=W/'extension' if p=='extra' else W
    k='fresh' if p=='extra' else p
    return base,base/('features-'+k),base/('scores-'+k)
def random(p,i,k):
    return np.random.default_rng(rng('M11X-v1',p,i,k))
def schedule(p,i):
    a=random(p,i,'offers').permutation(48)
    diag=np.r_[random(p,i,'diag1').permutation(8),8+random(p,i,'diag2').permutation(8)[:4]]
    second=np.column_stack([a[:12],48+diag])
    swap=random(p,i,'side').integers(2,size=12).astype(bool)
    second[swap]=second[swap,::-1]
    return a[:24].reshape(12,2),second,a[24:],random(p,i,'coin').integers(2,size=12),random(p,i,'random').integers(2,size=12)
def units(n):
    parts=[]
    # Prefer whole years or months so 540 days is exactly 18 months.
    for scale,word in [(365,'year'),(30,'month'),(1,'day')]:
        if scale==365 and n%365 and n%30==0:
            continue
        count,n=divmod(n,scale)
        if count:
            parts.append(f"{count} {word}"+('s' if count!=1 else ''))
    return ' and '.join(parts)
def auxiliary(r):
    colors,mats=DES['ac-test'][r]
    grids=[]
    for title in ['Archive description.','Workshop register.']:
        grids.append([[title+' '+' '.join(pair[::step]) for c in colors for m in mats
                       for pair in [(f'Finish: {c}.',f'Composition: {m}.')]] for step in (1,-1)])
    ages=[]
    for title,points,mixed in [('Inventory record.',train,False),('Inspection record.',test,False),('Inspection record.',test,True)]:
        ages.append([[title+' '+' '.join(pair[::step]) for n in points for c in colors
            for pair in [(f'Vessel color: {c}.',('Age of vessel: ' if mixed else 'Time since production: ')+(units(n) if mixed else ('1 day' if n==1 else f'{n} days'))+'.')]] for step in (1,-1)])
    return grids+ages
def freeze():
    files=[X/'LOCK.md',SPEC/'Markets_11_Addendum.md',X/'common.py',X/'extract.py',HOME/'qn11_market/design.py',HOME/'qn11_market/metrics.py']
    write_once(X/'manifest.json',dict(files={f.name:digest(f) for f in files},panels=panels,
        schedules={p:[schedule(p,i) for i in range(128)] for p in ['fresh','extra']},
        groups={p:digest(paths(p)[1]/'seal.json') for p in panels}))
