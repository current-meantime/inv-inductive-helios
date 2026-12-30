"""Small non-production fixtures for the additional workers, without opening test banks."""
from . import controls,readout,inference,interventions,lowrank,native,qualification,followup
import numpy as np
from types import SimpleNamespace
def test():
    rng=np.random.default_rng(12871)
    x=rng.integers(10,size=(64,32))
    for mode in ['marginal','reassign']:
        z=interventions.altered(x,mode,1)
        assert np.array_equal(x[:,:16],z[:,:16])
    assert [np.prod(interventions.schedule(m)) for m in ['cosine','large','more']]==[8192,8192,32768]
    np.testing.assert_allclose(inference.holm([.02,.001,1]),[.04,.003,1])
    summary=inference.summarize({('p1',1,0):np.ones(128),('p2',1,0):np.ones(128)},2,4)
    assert summary['p']==.25
    v=readout.design.make('dev','c',0)
    encode=lambda texts:rng.normal(size=(len(texts),32))
    d=SimpleNamespace(tok=lambda texts,**kw:dict(input_ids=[s.split() for s in texts]))
    assert controls.positional(encode,v,d).shape==(8,3)
    assert controls.functional(encode,v,1)[0].shape==(20,6)
    assert controls.transforms(encode,v,1).shape==(8,7)
    e=next(readout.classify(321,'c'))
    assert len(followup.clean(d,'c',e,'dev',None,encode,False))==12
    native.task(v,0)
    print('extension fixtures passed')
if __name__=='__main__':test()
