"""Dense fit and scoring entry points for prospective M12 releases.

Pin the codec in new job metadata. Route terminal teacher, student and EMA
states through M12D1. Historical snapshots and optimizer saves stay native.
"""
from . import compressed,dense,readout
from .common import ROOT,digest,require

def run(job):
    """Same dense worker and numerical protocol, with compressed terminal I/O."""
    metadata=dict(job,endpoint_format='M12D1',codec_sha256=digest(compressed.__file__))
    with compressed.future_worker(job['model']):
        return dense.run(metadata)

def score(job):
    with compressed.future_worker(job['model']):
        return readout.run(job)

def save_pair(d,key,name,ema):
    """One final and one EMA checkpoint per optimizer arm. Retry is content checked."""
    require(set(ema)==set(d.params),'EMA parameter mask')
    for k,t in ema.items():
        require(t.shape==d.params[k].shape and t.dtype==d.params[k].dtype,'EMA shape or dtype')
    with compressed.future_worker(key):
        endpoint=dense.fit.endpoint(d,name)
        diagnostic=compressed.write_dense(ema,key,ROOT/(name+'-ema.m12d'))
    return dict(weights=endpoint,ema=diagnostic)

def student(d,key,name,bank,monitor,lr=1e-6,replay=False):
    """Use the original student on matched hard banks, including altered carriers."""
    with compressed.future_worker(key):
        row=dense.fit.student(d,name,bank,monitor,lr,replay)
    require(row['weights']['format']=='M12D1','unexpected raw student')
    return row
