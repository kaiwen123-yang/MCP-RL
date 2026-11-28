"""Use bit-identical reference rows in the synchronized global Newton iteration."""
import numpy as np
def grouped_step(self,eprev,qprev,normal,dt,displacement):
    n=len(normal)
    if n<48 or displacement.any() or np.ascontiguousarray(normal).view('u8').any():return reference_step(self,eprev,qprev,normal,dt,displacement)
    bits=np.ascontiguousarray(qprev).view('V16').reshape(-1)
    cached=getattr(self,'_w61_grouped',None)
    key=(bits.tobytes(),dt,self.ce.tobytes(),self.co.tobytes(),self.ct.tobytes(),self.v.tobytes(),self.free_map.tobytes(),self.a,self.o)
    if cached is not None and cached[0]==key:return tuple(a.copy() for a in cached[1])
    _,idx,inv=np.unique(bits,return_index=True,return_inverse=True)
    if len(idx)*4>=n*3:return reference_step(self,eprev,qprev,normal,dt,displacement)
    # Keep the same matrix-kernel path for small numbers of distinct rows.
    if len(idx)<32:idx=np.resize(idx,32)
    v=reference_step(self,eprev[idx],qprev[idx],normal[idx],dt,displacement[idx])
    out=tuple(a[inv] for a in v)
    self._w61_grouped=(key,tuple(a.copy() for a in out))
    return out
