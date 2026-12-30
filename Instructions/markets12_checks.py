"""Small independent NumPy oracles for M12. No production seeds or model inputs."""
import numpy as np
from itertools import permutations

def ridge_operator(h,q,df):
    h,q=np.asarray(h,float),np.asarray(q,float)
    n=len(h)
    center=h.mean(0)
    x=h-center
    k=x@x.T/n
    eig=np.linalg.eigvalsh(k)
    eig=eig[eig>max(0.,eig[-1]*1e-10)]
    if not 0<df<len(eig):
        raise ValueError("unattainable df")
    lo,hi=0.,eig.sum()/df
    for _ in range(100):
        mid=(lo+hi)/2
        if np.sum(eig/(eig+mid))>df:
            lo=mid
        else:
            hi=mid
    assert abs(np.sum(eig/(eig+hi))-df)<1e-6
    w=(q-center)@x.T/n@np.linalg.solve(k+hi*np.eye(n),np.eye(n)-1/n)+1/n
    np.testing.assert_allclose(w.sum(1),1.,atol=1e-8)
    return w,hi

def twin_scores(p,c,m):
    """Prices in original units. World A doubles c. World B doubles m."""
    d=c-m
    z=p-(100+c+m)
    b=(d@z)/(d@d)
    np.testing.assert_allclose(np.mean((z+d)**2-(z-d)**2),4*b*np.mean(d*d),atol=1e-9)
    i,j=np.triu_indices(len(c),1)
    strict=(c[i]-c[j])*(m[i]-m[j])<0
    i,j=i[strict],j[strict]
    pick=np.sign(p[i]-p[j])
    def regret(v):
        delta=2*(v[i]-v[j])
        return np.mean((abs(delta)-pick*delta)/2)
    return b,regret(c),regret(m)

def interaction_market(rng):
    # Cell values are signed deviations in units of 16.
    bits=np.repeat(np.array([[-1,-1],[-1,1],[1,-1],[1,1]]),2,axis=0)
    u,v=rng.permutation(bits).T
    x,y=rng.permutation(bits).T
    a,b=[s*z for s,z in zip(rng.choice([-1,1],2),[np.outer(u,x),np.outer(v,y)])]
    support=a==b
    for mask in [support,~support]:
        for dim in [0,1]:
            assert np.all(mask.sum(dim)==4)
            assert np.all((mask*a).sum(dim)==0)
            assert np.all((mask*b).sum(dim)==0)
    # Choose one balanced circulation for correction. Keep final queries matched.
    for p in rng.permutation(PERMS):
        idx=(np.arange(8),p)
        if support[idx].any() or a[idx].sum()!=0:
            continue
        corr=np.zeros_like(support)
        corr[idx]=True
        query=~(support|corr)
        assert query.sum()==24 and a[query].sum()==b[query].sum()==0
        return u,v,x,y,a,b,support,corr,query
    raise AssertionError("no correction matching")

PERMS=np.array(list(permutations(range(8))))
if __name__=="__main__":
    rng=np.random.default_rng(312)
    h,q=rng.normal(size=(8,32)),rng.normal(size=(48,32))
    w,l=ridge_operator(h,q,3.5)
    w2,l2=ridge_operator(3*h,3*q,3.5)
    np.testing.assert_allclose(w,w2,atol=1e-10)
    np.testing.assert_allclose(l2,9*l)
    try:
        ridge_operator(h,q,10)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid rank accepted")
    grid=np.array([-16,-12,-8,-4,4,8,12,16])
    i,j=np.where(~(np.eye(8,dtype=bool)|np.roll(np.eye(8,dtype=bool),1,axis=1)))
    c,m=grid[i],grid[j]
    bp,ra,rb=twin_scores(100+2*c,c,m)
    bm,sa,sb=twin_scores(100+2*m,c,m)
    assert (bp,bm,ra,sb)==(1,-1,0,0) and rb>0 and sa>0
    for _ in range(64):
        interaction_market(rng)
    print("PASS: df, scaling, intercept, twin sign, regret, F2 support and correction masks")
