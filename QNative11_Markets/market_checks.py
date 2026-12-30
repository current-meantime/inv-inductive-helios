"""Synthetic reference. No LM or hidden data. Run with numpy and market_fixture.py."""
import numpy as np
from market_fixture import market, check

def operator(hs,hq,lam=.01):
    # unit rows before centering, unpenalized mean, mean loss
    hs,hq=(x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12) for x in (hs,hq))
    n=len(hs)
    mu=hs.mean(0)
    x=hs-mu
    return (hq-mu)@x.T@np.linalg.solve(x@x.T+n*lam*np.eye(n),np.eye(n)-1/n)+1/n

def exact_skill(W,S,Q):
    # S,Q are one-hot levels of ONE axis on balanced support and query edges
    k=S.shape[1]
    P=np.eye(k)-1/k
    return 1-np.linalg.norm((W@S-Q)@P)**2/np.linalg.norm(Q@P)**2

def witnesses(seed):
    # In sorted premium coordinates randomize which levels are neighbors.
    b=market(seed)
    ix=np.random.default_rng(seed).permutation(8)
    c=np.array(b['c'])[ix]
    cycle=[(i,(i+1)%8) for i in range(8)]
    diag=[(i,i) for i in range(8)]
    q=[(i,j) for i in range(8) for j in range(8) if (i,j) not in diag+cycle]
    # Convert rank-paired coordinates to actual row and column IDs.
    cells=[(int(ix[i]),b['m'].index(int(c[j]))) for i,j in diag+cycle+q]
    return b,cells

def self_test():
    from itertools import product
    rng=np.random.default_rng(77)
    for seed in range(1000):
        check(seed)
        b,cells=witnesses(seed)
        assert len(set(cells))==64
        a=np.array([b['c'][i] for i,j in cells])
        bval=np.array([b['m'][j] for i,j in cells])
        assert (a[:8]==bval[:8]).all() and (a[8:]!=bval[8:]).all()
        d=a[16:]-bval[16:]
        for t in (0,.5,1):
            pred=2*(t*a+(1-t)*bval)
            assert abs((pred[16:]-a[16:]-bval[16:])@d/(d@d)-(2*t-1))<1e-10
        f=rng.normal(size=48)*10
        x,y=a[16:],bval[16:]
        beta=(f-x-y)@d/(d@d)
        assert np.isclose(np.mean((f-2*y)**2-(f-2*x)**2),4*beta*np.mean(d*d))
    b=market(0)
    edges=np.array(b['support']+b['query'])
    X=rng.normal(size=(64,21))
    for n in (16,32,48):
        W=operator(X[:n],X[48:])
        assert np.allclose(W.sum(1),1)
        for axis in (0,1):
            M=np.eye(8)[edges[:,axis]]
            S,Q=M[:n],M[48:]
            # Exhaustive verification with all permutations of the actual premium vector.
            from itertools import permutations
            y=np.array(list(permutations(b['c'])),dtype=float).T
            true=Q@y
            empirical=1-(((W@S)@y-true)**2).sum()/(true**2).sum()
            assert abs(exact_skill(W,S,Q)-empirical)<1e-10
        a,m=(np.array(b[k])[edges[:n,j]] for j,k in enumerate(('c','m')))
        for x,y,z in [(a,m,a*m/20)]:
            v=[(i,j,W@(i*x+j*y+i*j*z)) for i,j in product([-1,1],repeat=2)]
            assert np.allclose(sum(i*j*f for i,j,f in v)/4,W@z)
    print('1000 graphs and twin schedules passed. Exact permutation and mirror tests passed.')
if __name__=='__main__': self_test()
