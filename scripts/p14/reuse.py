"""Isolated reproduction of the W61 per-packet FP64 solver on moving P14 parents."""
import ctypes as ct
import gzip
from time import perf_counter_ns
from .common import *
from .timing import Instrument,Candidate
from .motion import np,acquire,fork_one,save

NATIVE='5024afc3a4226faa112994b0d81582660132e5a33062e4dc51178d690822f8c6'
def build_local(out):
    from w61.cpu_sampling import build as tool
    original=ROOT/'work/w57-m/material.so'
    check(sha(original)==NATIVE,'W57 dependency changed')
    tool.WORK=ROOT/'work/p14-latency'
    check(not tool.WORK.exists(),'refuse to overwrite an active library')
    tool.build()
    p=tool.WORK/'build/identity.json'
    j=read(p)
    lib=type(ROOT)(j['binary'])
    check(lib.parent==p.parent and sha(lib)==j['sha256'],'local build mismatch')
    put(out/'build.json',dict(original=NATIVE,build=j))
    (out/'candidate.so.gz').write_bytes(gzip.compress(lib.read_bytes(),mtime=0))
    return dict(status='built',binary=j['sha256'],physical=0)

def binary():
    p=ROOT/'work/p14-latency/build'
    lib=p/'exact-material.so'
    meta=read(W/'P04-dev-PX14V-build/build.json')
    check(sha(ROOT/'work/w57-m/material.so')==meta['original']==NATIVE and
          sha(lib)==meta['build']['sha256'] and lib.resolve()==lib,'library drift')
    return lib

class Compare(Instrument):
    def __init__(self,hidden,early,reuse):
        super().__init__(hidden,early)
        self.reuse=reuse
    def install(self,w,p,n):
        o=w.joint.observer
        check(type(o).__name__=='W57MaterialObserver','observer ABI')
        origin=o.native
        lib=ct.CDLL(str(binary())) if self.reuse else origin
        if self.reuse:
            lib.w57_packet.argtypes=origin.w57_packet.argtypes
            lib.w57_packet.restype=origin.w57_packet.restype
            lib.w61_packet_counts.argtypes=[ct.POINTER(ct.c_uint64)]*2
            lib.w61_packet_counts.restype=None
        self.packets=[]
        owner=self
        class Native:
            def __getattr__(self,k):return getattr(lib,k)
            def w57_packet(self,*args):
                start=perf_counter_ns()
                reply=lib.w57_packet(*args)
                elapsed=perf_counter_ns()-start
                hit,miss=ct.c_uint64(),ct.c_uint64()
                if owner.reuse:lib.w61_packet_counts(ct.byref(hit),ct.byref(miss))
                owner.packets.append([w.ticks,int(args[1]),elapsed,hit.value,miss.value])
                return reply
        o.native=Native()
        super().install(w,p,n)

    def save(self,where):
        super().save(where)
        from hashlib import sha256
        a=np.array(self.packets,dtype=np.int64).reshape(-1,5)
        np.savez_compressed(where/'native.npz',calls=a,fields='tick columns native_ns hits misses')
        z=read(where/'profile.json')
        grid=self.w.joint.observer.ground
        h=sha256()
        for field in ('e','q','stress','loaded','last_normal','last_area'):
            x=np.ascontiguousarray(getattr(grid,field))
            h.update(x.tobytes())
        save(where/'reuse.json',dict(n=len(a),native_median_ms=float(np.median(a[:,2])/1e6) if len(a)else None,
          hits=int(a[:,3].sum()),misses=int(a[:,4].sum()),reuse=self.reuse,observer_state=h.hexdigest(),
          full_ms=z['timing']['all']['charged'],port_ms=z['timing']['all']['sense_to_port']))

def trial(out,i,n):
    parent=15312+i
    w,spec,stamp=acquire(out,parent,True)
    if not w:
        put(out/'control.json',dict(status='no_entry',parent=parent,reason=stamp))
        return dict(status='no_entry',positions=4,physical=0)
    order=[('raw',False,False),('reuse',False,True),('early',True,False),('combined',True,True)]
    if i%2:order.reverse()
    records={}
    for arm,early,reuse in order:
        put(out/'live.json',dict(at=now(),phase=arm,completed=len(records),planned=4))
        p=Candidate(arm,False)
        scene=Compare(i//2%2,early,reuse)
        v=fork_one(w,spec,stamp,out,arm,1 if i%2 else -1,n,p,scene)
        meta=read(out/('run-'+arm)/'reuse.json')
        records[arm]=dict(**meta,trace=v['trace_hash'],ctrl=v['ctrl_hash'],hard_bad=v['hard']['bad_ticks'],
                          count=v['ticks'],lifts=v['lifts'],stop=v['stop'],success=v['success'])
        print(arm,v['ticks'],meta['native_median_ms'],meta['hits'],meta['misses'],v['trace_hash'][:14],flush=True)
    equal=len({(v['trace'],v['ctrl'],v['observer_state'],v['stop'],v['count'],v['lifts'])for v in records.values()})==1
    put(out/'control.json',dict(parent=parent,order=list(records),rows=records,equal=equal))
    return dict(status='compared' if equal else 'diverged',physical=4,positions=4,
                equal=equal,blocked=not equal,reason=None if equal else 'trajectory or observer mismatch')
