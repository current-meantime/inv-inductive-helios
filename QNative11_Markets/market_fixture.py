"""Core market generator. Development checks only. Python standard library."""
from random import Random
from itertools import product

def market(seed):
    r = Random(seed)
    def perm(seq):
        out = list(seq)
        r.shuffle(out)
        return out
    premiums = [-16,-12,-8,-4,4,8,12,16]
    c, m = perm(premiums), perm(premiums)
    rows, cols = perm(range(8)), perm(range(8))
    # First two shifts differ by one, so their union is one 16-cycle.
    shifts = [0,1] + perm(range(2,8))
    cells = [(rows[i], cols[(i+d)%8]) for d in shifts for i in range(8)]
    return dict(c=c, m=m, support=cells[:48], query=cells[48:])

def prices(bank, sc, sm):
    return [100 + sc*bank['c'][i] + sm*bank['m'][j]
            for i,j in bank['support']+bank['query']]

def check(seed):
    b = market(seed)
    e = b['support']+b['query']
    assert len(set(e)) == 64
    for part in [e[:16], e[:32], e[:48], e[48:]]:
        for axis in (0,1):
            for value in range(8):
                assert sum(x[axis]==value for x in part)==len(part)//8
    for sc, sm in product([-1,1],repeat=2):
        y = prices(b,sc,sm)
        # Additive oracle in gauge c[0]=0, using support only.
        a,d = {0:0},{}
        for _ in range(16):
            for (i,j),v in zip(e[:16],y[:16]):
                if i in a: d[j]=v-100-a[i]
                if j in d: a[i]=v-100-d[j]
        assert len(a)==len(d)==8
        assert [100+a[i]+d[j] for i,j in e]==y
    assert (b['c'][0]-b['c'][1])*(b['m'][0]-b['m'][1]) != 0

if __name__=='__main__':
    for s in range(1000): check(s)
    print('1000 markets passed coverage, oracle, and interaction checks')
