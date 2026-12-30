"""Private market workspace, canonical randomness and price-free paired renderings."""
import sys,secrets
from qn.n10_plan import *
SPEC=HOME/'QNative11_Markets'
sys.path.insert(0,str(SPEC))
from market_fixture import market, check
from market_checks import operator, witnesses, exact_skill
OUT=HOME/'tracking/qnative11_market'
W=HOME/'work/qn11_market'
F=W/'fresh'
DES=parse(HOME/'inputs/design.json')
def rng(*parts):
    return int(sha(dump(['qn11_market',*parts]).encode())[:15],16)

def make(key,domain,i):
    # Consecutive blocks of sixteen are complete roster by template crossings.
    x,y=DES['a'+domain+'-test'][i%4]
    t=i//4%4
    graph=rng(key,i,'graph')
    check(graph)
    g=market(graph)
    p=market(rng(key,i,'prices'))
    b,cells=witnesses(rng(key,i,'twins'))
    return dict(x=x,y=y,t=t,domain=domain,edges=g['support']+g['query'],c=p['c'],m=p['m'],
                twins=cells,a=b['c'],b=b['m'],noise=rng(key,i,'noise'),noun=rng(key,i,'noun')%2)

def view(v,kind='main',order=0,alt=0):
    profile=v['domain']=='p'
    noun=('item','object')[v['noun'] ^ int(kind=='noun')]
    if kind=='age':
        noun='vessel'
    title='Two-part quote.' if profile else f'The {noun}.'
    names=('Occupation','Leisure activity') if profile else ('Color','Material')
    if kind=='age':
        names=('Color','Days since manufacture')
    def field(name,value):
        return (f'{name}: {value}.',f'{name} listed as {value}.',f'{name} entry: {value}.',f'Recorded {name.lower()}: {value}.')[(v['t']+alt)%4]
    lines=[]
    for a in v['x']:
        for b in ([1,3,10,30,90,365,3650,73000] if kind=='age' else v['y']):
            pair=[field(n,z) for n,z in zip(names,(a,b))]
            if kind in ('onlyA','onlyB','context'):
                pair={'onlyA':pair[:1],'onlyB':pair[1:],'context':[]}[kind]
            lines.append(' '.join([title]+(pair[::-1] if order else pair)))
    return lines

def lock():
    from qn.stage import codehash,write_once
    import itertools
    F.mkdir(parents=True,exist_ok=True)
    os.chdir(F)
    ROOT.mkdir(parents=True,exist_ok=True)
    DOC.mkdir(parents=True,exist_ok=True)
    slots=ROOT/'slots.json'
    if not slots.exists():
        write_once(slots,{str(('ac',s,w,0)):dict(slots=[secrets.token_hex(12) for _ in range(4)],
            coins=[secrets.randbits(1),secrets.randbits(1)]) for s,w in itertools.product(range(1,7),range(11101,11104))})
    mask=parse(HOME/'inputs/mask.json')
    # Preserve the exact AC carrier. Service alone is generic English; avoid it in market templates.
    banned=set('price prices quote premium premiums market markets dollar dollars cost costs sale buy sell material color occupation leisure activity manufacture'.split())
    banned.update(word for key in ('ac-test','ap-test') for roster in DES[key] for axis in roster for word in axis)
    require(not banned.intersection(mask['c']['words']), 'carrier collision')
    write_once(DOC/'mask.json',mask)
    write_once(DOC/'design.json',DES)
    files=[slots,DOC/'mask.json',DOC/'design.json',OUT/'BASES.json',*SPEC.glob('*.py'),*SPEC.glob('*.md'),SPEC/'parent_ids.json',HOME/'qn11_market/design.py']
    meta=dict(code=codehash(),files={str(p.resolve()):digest(p) for p in files},excluded=sorted(banned))
    write_once(DOC/'manifest.sha256',meta)
    write_once(OUT/'manifest.json',meta)
    atomic(OUT/'LOCK.md',"""# QNative 11 Markets
The complete supplied handoff and hashed fixtures govern. Six fixed Pythia parents crossed with streams 11101–11103. Original AC objective, training sampler, language stops, masks and 30/128 updates. Retain the AC qualification diagnostic separately from release of every safe pair. Physical slots and two independent coins per group sealed before generation. Generic English alone is not a market concept. Exclusion list in manifest. No access to H endpoints until sealed. No use of H results in design.
Use AC and AP test rosters in source order. Matched orders equally weighted. Final normalized last nonpadding state, right padding with attention mask. Four templates, eight graphs per crossing. Primary A is 100 times low-shot component difference, B is zero-dose projection. Positive directional flips and Holm only for all 18 verified fresh groups. Conditional resampling as specified. Historical and cross-domain results descriptive only.
""",immutable=True)
if __name__=='__main__':
    lock()
