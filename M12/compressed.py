"""Lossless M12 dense endpoints. Keep original Torch ZIP layout for exact replay.

Each chunk stores raw bytes or zstd-3 compressed bytes. Only contiguous FP32
weights are differenced, using unsigned modular arithmetic against a pinned
pristine snapshot. Leave rolling recovery, optimizer and adapter state alone.
"""
import contextlib, functools, hashlib, json, os, shutil, struct, subprocess, tempfile, zipfile
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from .common import HOME, ROOT, bases, digest, require, verify

MAGIC=b'M12D1\n'
BLOCK=16<<20

@functools.lru_cache(maxsize=32)
def checked_base(path,mtime,ctime,size,expected):
    require(digest(path)==expected,'parent checksum mismatch')
    return path

def parent(key):
    record=bases[key]
    p=HOME/'models'/key/'model.safetensors'
    s=p.stat()
    h=record['files'][p.name]
    checked_base(p,s.st_mtime_ns,s.st_ctime_ns,s.st_size,h)
    return p,dict(model=key,revision=record['revision'],sha256=h)

def spans(src,base):
    """Reject ambiguous ZIP layouts instead of guessing how tensors map to storage."""
    state=torch.load(src,map_location='cpu',weights_only=True,mmap=True)
    with zipfile.ZipFile(src) as z,src.open('rb') as f:
        entries=[i for i in z.infolist() if '/data/' in i.filename]
        cursor=0
        for (name,t),entry in zip(state.items(),entries,strict=True):
            keys=[k for k in base.keys() if k.endswith('.'+name) or k==name]
            require(len(keys)==1 and t.dtype==torch.float32 and t.is_contiguous(),'unsupported tensor '+name)
            require(tuple(base.get_slice(keys[0]).get_shape())==tuple(t.shape),'parent shape')
            require(entry.compress_type==0 and entry.file_size==4*t.numel(),'unsupported storage')
            f.seek(entry.header_offset+26)
            start=f.tell()+4+sum(struct.unpack('<HH',f.read(4)))
            require(start>=cursor,'overlapping storage')
            yield '',start-cursor
            f.seek(start)
            buf=memoryview(t.numpy()).cast('B')
            for offset in range(0,len(buf),BLOCK):
                require(f.read(min(BLOCK,len(buf)-offset))==buf[offset:offset+BLOCK],'storage order mismatch')
            yield keys[0],entry.file_size
            cursor=start+entry.file_size
        yield '',src.stat().st_size-cursor

def words(base,key):
    if key:
        return base.get_tensor(key).float().numpy().reshape(-1).view('<u4')

def zstd(x,decode=False):
    return subprocess.run(['zstd','-q','-T1','-d' if decode else '-3','-c'],input=x,
                          stdout=subprocess.PIPE,check=True).stdout

def encode(src,key,out):
    path,info=parent(key)
    with safe_open(path,framework='pt') as base,src.open('rb') as f:
        layout=[list(span) for span in spans(src,base)]
        meta=dict(parent=info,layout=layout,original=digest(src),size=src.stat().st_size)
        out.write(MAGIC+json.dumps(meta,separators=(',',':')).encode()+b'\n')
        for name,size in layout:
            b=words(base,name)
            for i in range(0,size,BLOCK):
                raw=f.read(min(BLOCK,size-i))
                x=raw
                if name:
                    diff=np.frombuffer(raw,'<u4')-b[i//4:(i+len(raw))//4]
                    x=diff.view('u1').reshape(-1,4).T.tobytes()
                packed=zstd(x)
                use=len(packed)<len(raw)
                payload=packed if use else raw
                out.write(struct.pack('<?I',use,len(payload)))
                out.write(payload)
    return meta

def decode(src,out):
    with src.open('rb') as f:
        require(f.readline(16)==MAGIC,'invalid endpoint format')
        m=json.loads(f.readline(1<<20))
        path,info=parent(m['parent']['model'])
        require(m['parent']==info,'parent revision mismatch')
        h=hashlib.sha256()
        with safe_open(path,framework='pt') as base:
            for name,size in m['layout']:
                b=words(base,name)
                for i in range(0,size,BLOCK):
                    use,n=struct.unpack('<?I',f.read(5))
                    require(0<n<=BLOCK,'invalid frame size')
                    x=f.read(n)
                    require(len(x)==n,'truncated frame')
                    if use:
                        x=zstd(x,True)
                        if name:
                            delta=np.frombuffer(x,'u1').reshape(4,-1).T.copy().ravel().view('<u4')
                            x=(delta+b[i//4:(i+len(x))//4]).tobytes()
                    require(len(x)==min(BLOCK,size-i),'wrong decoded length')
                    h.update(x)
                    if out is not None:out.write(x)
        require(not f.read(1) and h.hexdigest()==m['original'],'endpoint hash mismatch')
        return m

def pack(src,key,dst):
    """Publish only a round-trip verified object. Never replace a different endpoint."""
    import fcntl
    src,dst=Path(src),Path(dst)
    require(dst.suffix=='.m12d','expected .m12d')
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.with_suffix('.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dst.exists():
            m=decode(dst,None)
            require(m['original']==digest(src) and m['parent']['model']==key,'endpoint collision')
        else:
            with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                stage=Path(tmp)/'new'
                with stage.open('xb') as f:
                    m=encode(src,key,f)
                    f.flush()
                    os.fsync(f.fileno())
                require(decode(stage,None)==m and digest(src)==m['original'],'round trip failed')
                os.rename(stage,dst)
                fd=os.open(dst.parent,os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
    return dict(path=str(dst),hash=digest(dst),original=m['original'],model=key,format='M12D1')

def load(ref):
    if 'format' not in ref:
        require(not str(ref['path']).endswith('.m12d'),'missing codec metadata')
        return torch.load(verify(ref),map_location='cpu',weights_only=True)
    require(ref['format']=='M12D1','unknown endpoint codec')
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        raw=Path(tmp)/'restored.pt'
        with raw.open('xb') as f:m=decode(verify(ref),f)
        require(m['original']==ref['original'] and m['parent']['model']==ref['model'],'endpoint identity')
        return torch.load(raw,map_location='cpu',weights_only=True)

def write_dense(state,key,dst):
    """Only the verified compressed file persists. EMA uses the identical writer."""
    size=sum(t.numel()*t.element_size() for t in state.values())
    require(shutil.disk_usage('/tmp').free>size+(2<<30),'insufficient local scratch')
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        raw=Path(tmp)/'endpoint.pt'
        with raw.open('xb') as f:torch.save({k:v.detach().cpu() for k,v in state.items()},f)
        return pack(raw,key,dst)

@contextlib.contextmanager
def future_worker(key):
    """Scope to one new fit worker process. Existing locked processes never import this."""
    from unittest.mock import patch
    from qn import n10_fit,n10_model,kernels
    def endpoint(d,name):
        return write_dense(d.params,key,ROOT/(name+'-end.m12d'))
    with contextlib.ExitStack() as stack:
        for module in (n10_fit,n10_model,kernels):
            stack.enter_context(patch.object(module,'weights',load))
        for module in (n10_fit,n10_model):
            stack.enter_context(patch.object(module,'endpoint',endpoint))
        yield
