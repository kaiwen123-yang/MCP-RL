"""Measure 2–26 genuinely distinct signed W62 M1 packet streams under the original native force law."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from s1_w60_cpu_observer import ARRAY,BYTE,INDEX
from measure_m1 import ROOT,OLD,DEST,observer,save,digest
from w61.material.collectors.transport import IN_BYTES,OUT_BYTES,TICKS,input_views,output_views

BASE=ROOT.parent
INPUT=BASE/'MCP-RL-w62-learning/work/w62/snapshots/93c793039076/work/w62/learning/w62-e-b0-execution-v1'
W61=BASE/'MCP-RL-w61-material/work/w61/material/w61-e-packet-throughput-v1'
CORRECT=BASE/'MCP-RL-w59/work/w59/m1-gpu-study/correction.so'
WORK=ROOT/'work/w62/control-performance/wide-m1'
POINTS=(1,16,64,128,192,256,384,512,640,768,896,1024)
MEMBERS=('dt','normal','area','state','owner','settled','loaded','measured','ref_state','ref_settled','ref_loaded','ref_forces','ref_stats','ref_trace','ref_diag')


def build():
    src=W61/'fused-m1.cu'
    spec=json.loads((W61/'build.json').read_text())
    if digest(src)!=spec['compiled_source_sha256']:raise ValueError('W61 batched source changed')
    code=src.read_text()
    for old,new in (('BatchItem items[6]','BatchItem items[26]'),('count>6','count>26')):
        if code.count(old)!=1:raise ValueError(old)
        code=code.replace(old,new)
    cu=WORK/'fused26.cu';so=WORK/'fused26.so'
    cu.write_text(code);cmd=list(spec['command']);cmd[-3]=str(cu);cmd[-1]=str(so)
    subprocess.run(cmd,check=True)
    save(WORK/'build.json',dict(original=str(src),source_sha256=digest(src),assembled_sha256=digest(cu),compiler_argv=cmd,binary_sha256=digest(so)))
    return so


class Capture:
    def __init__(self,native):
        self.native=native;self.seen=0;self.samples=[]
    def w57_packet(self,model,n,nt,dt,normal,area,owner,gamma,state,settled,loaded,forces,stats,trace,correct,measured,diag):
        owned=np.unique(owner[area>0]);owned=owned[owned>=0]
        if self.seen or (len(owned) and np.max(measured[owned])>1.):self.seen+=1
        capture=self.seen in POINTS
        if capture:
            inp=[a.copy() for a in (dt,normal,area,state,owner,settled,loaded,measured)]
        err=self.native.w57_packet(model,n,nt,dt,normal,area,owner,gamma,state,settled,loaded,forces,stats,trace,correct,measured,diag)
        if capture:
            fields=(dt,normal,area,state,owner,settled,loaded,measured)
            rec=dict(zip(('dt','normal','area','state','owner','settled','loaded','measured'),inp))
            rec.update(n=int(n),gamma=float(gamma),correct=int(correct),bad=int(err),ref_state=state.copy(),ref_settled=settled.copy(),
                       ref_loaded=loaded.copy(),ref_forces=forces.copy(),ref_stats=stats.copy(),ref_trace=trace.copy(),ref_diag=diag.copy())
            self.samples.append(rec)
        return err


def sources():
    weights=ROOT/'work/assets/B_random1000--ideal-potentials.npz'
    params=json.loads((ROOT/'experiments/tm02/r2-multihistory.json').read_text())['reference_material']['parameters']
    seen=set();result=[];provenance=[];model=None
    # Prefer recent completed versions. The uniqueness key uses all captured native inputs;
    # identical v0 physics registered under different learning heads gets one place in a batch.
    folders=[p.parent for p in INPUT.glob('*/train-*/*/result.json') if (p.parent/'material-0000.npz').is_file()]
    for folder in sorted(folders,key=lambda p:(p.parent.name,p.parent.parent.name),reverse=True):
        o=observer(OLD,params,weights);base=o.native;c=Capture(base);o.native=c;clock=0;files={}
        for p in sorted(folder.glob('material-[0-9][0-9][0-9][0-9].npz')):
            # A source already retired before capture is a missing source, never replay from an arbitrary later state.
            if int(p.stem.rsplit('-',1)[1])!=len(files):break
            try:
                with p.open('rb') as f:
                    h=hashlib.file_digest(f,'sha256').hexdigest();f.seek(0)
                    with np.load(f) as z:rr=z['foot']
            except FileNotFoundError:break
            files[p.name]=h
            for row in rr:
                xyz=row[6:18].reshape(4,3);v=row[18:30].reshape(4,3)
                o.completed(row[0],row[1],xyz,v,row[32:42:3]);clock+=1
                if clock%10==0:o.observe(row[1],xyz,v)
                if len(c.samples)==len(POINTS):break
            if len(c.samples)==len(POINTS) or len(files)>=15:break
        if len(c.samples)!=len(POINTS):continue
        h=hashlib.sha256()
        for a in c.samples:
            for k in ('dt','normal','area','state','owner','settled','loaded','measured'):h.update(a[k].tobytes())
        fp=h.hexdigest()
        if fp in seen:continue
        seen.add(fp);result.append(c.samples);model=o.ground.law.model.copy()
        provenance.append(dict(folder=str(folder),source_chunks=files,fingerprint=fp,observed_cells=[a['n'] for a in c.samples],
                               sampled_publication_numbers_after_first_soft_bearing=POINTS,actual_input_steps_read=clock))
        np.savez_compressed(WORK/f'stream-{len(result):02d}.npz',**{f'p{i}_{k}':v for i,r in enumerate(c.samples) for k,v in r.items()})
        save(WORK/'input-sources.json',dict(streams=provenance,states_per_stream=len(POINTS),new_robot_steps=0))
        print('real streams',len(result),flush=True)
        if len(result)==26:break
    return result,model


def compare(so,packets,model):
    native=ct.CDLL(str(OLD)).w57_packet
    native.argtypes=[ARRAY,ct.c_int,ct.c_int,ARRAY,ARRAY,ARRAY,INDEX,ct.c_double,ARRAY,BYTE,BYTE,ARRAY,ARRAY,BYTE,ct.c_int,ARRAY,ARRAY]
    correct=ct.CDLL(str(CORRECT)).w59_correct_last
    correct.argtypes=[ARRAY,ct.c_int,ct.c_int,ARRAY,ARRAY,ARRAY,INDEX,ct.c_double,ARRAY,BYTE,BYTE,ARRAY,ARRAY,BYTE,ct.c_int,ARRAY,ARRAY,ARRAY,BYTE]
    correct.restype=None
    lib=ct.CDLL(str(so));ptr=ct.c_void_p
    lib.w61_create.argtypes=[ptr,ct.c_int,ct.c_int,ct.c_int,ct.POINTER(ptr)]
    lib.w61_dispatch.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ptr]
    lib.w61_destroy.argtypes=[ptr];lib.w61_destroy.restype=None
    def cpu_item(r):
        state,settled,loaded=(r[k].copy() for k in ('state','settled','loaded'))
        fo,st,tr,di=(np.zeros_like(r[k]) for k in ('ref_forces','ref_stats','ref_trace','ref_diag'))
        bad=native(model,r['n'],TICKS,r['dt'],r['normal'],r['area'],r['owner'],r['gamma'],state,settled,loaded,fo,st,tr,r['correct'],r['measured'],di)
        return (bad,state,settled,loaded,fo,st,tr,di)
    rows=[]
    for width in (2,8,16,20,22,24,26):
        if len(packets)<width:continue
        peak=max(s['n'] for group in packets[:width] for s in group);handle=ptr()
        mark=time.perf_counter();err=lib.w61_create(model.ctypes.data,width,peak,TICKS,ct.byref(handle))
        if err:raise RuntimeError(f'CUDA context width {width}: {err}')
        buffers=[np.zeros(IN_BYTES+OUT_BYTES,np.uint8) for _ in range(width)]
        ips=np.asarray([b.ctypes.data for b in buffers],dtype=np.uintp);ops=ips+np.uintp(IN_BYTES)
        setup=time.perf_counter()-mark;gpu=serial=parallel=0.;maxes=np.zeros(4);masks=True;cpu_equal=True
        with ThreadPoolExecutor(max_workers=2) as cpu_pool:
            for ordinal in range(len(POINTS)):
                items=[group[ordinal] for group in packets[:width]]
                t=time.perf_counter();cp=[cpu_item(v) for v in items];serial+=time.perf_counter()-t
                t=time.perf_counter();list(cpu_pool.map(cpu_item,items));parallel+=time.perf_counter()-t
                t=time.perf_counter();ns=np.asarray([v['n'] for v in items],dtype='i4');gs=np.asarray([v['gamma'] for v in items])
                for b,r in zip(buffers,items):
                    for dst,k in zip(input_views(b,r['n'],TICKS),('dt','normal','area','state','owner','settled','loaded')):np.copyto(dst,r[k])
                err=lib.w61_dispatch(handle,width,ns.ctypes.data,gs.ctypes.data,ips.ctypes.data,ops.ctypes.data)
                if err:raise RuntimeError(f'GPU dispatch width {width}: {err}')
                actual=[]
                for b,r in zip(buffers,items):
                    state,before,fo,st,bad,settled,loaded,previous,tr=output_views(b,r['n'],TICKS);di=np.zeros((4,8))
                    if bad[0]<0:
                        correct(model,r['n'],TICKS,r['dt'],r['normal'],r['area'],r['owner'],r['gamma'],state,settled,loaded,fo,st,tr,r['correct'],r['measured'],di,before,previous)
                    actual.append((int(bad[0]),state,settled,loaded,fo,st,tr,di))
                gpu+=time.perf_counter()-t
                for r,c,a in zip(items,cp,actual):
                    ref=(r['bad'],*(r[k] for k in ('ref_state','ref_settled','ref_loaded','ref_forces','ref_stats','ref_trace','ref_diag')))
                    cpu_equal&=all(np.array_equal(x,y) for x,y in zip(c,ref))
                    masks&=all(np.array_equal(a[k],ref[k]) for k in (0,2,3,6))
                    maxes=np.maximum(maxes,[np.max(np.abs(a[k]-ref[k])) for k in (1,4,5,7)])
        lib.w61_destroy(handle)
        rows.append(dict(distinct_streams=width,physical_packets=width*len(POINTS),max_cells_per_stream=peak,
             CUDA_context_and_buffers_s=setup,CPU_one_thread_same_packets_s=serial,CPU_two_thread_same_packets_s=parallel,
             GPU_pack_copy_compute_CPU_correction_s=gpu,CPU2_over_GPU=parallel/gpu,
             CPU_replay_exact=bool(cpu_equal),GPU_acceptance_and_masks_equal=bool(masks),
             max_abs_state=maxes[0],max_force_error_N=maxes[1],max_stat_difference=maxes[2],max_correction_difference=maxes[3]))
        proof=dict(regime='Distinct observed W62 simulator streams. Original ten substeps, exact CPU strong control; ignores online rendezvous cost. Does not install the GPU in any formal head.',
            original_W61_six_stream_bound_changed_to=26,data_sha256=digest(WORK/'input-sources.json'),compiled_sha256=digest(so),
            held_formal_train_runtime=True,new_robot_steps=0,len_distinct_collected=len(packets),rows=rows)
        save(DEST/'wide-material-GPU.json',proof);print(width,parallel/gpu,masks,maxes,flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--from-capture',action='store_true');args=parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    if args.from_capture:
        so=WORK/'fused26.so'
        if digest(so)!=json.loads((WORK/'build.json').read_text())['binary_sha256']:raise ValueError('Changed registered CUDA image')
        params=json.loads((ROOT/'experiments/tm02/r2-multihistory.json').read_text())['reference_material']['parameters']
        model=observer(OLD,params,ROOT/'work/assets/B_random1000--ideal-potentials.npz').ground.law.model.copy()
        packets=[]
        documents=json.loads((WORK/'input-sources.json').read_text())['streams']
        for i,doc in enumerate(documents):
            with np.load(WORK/f'stream-{i+1:02d}.npz') as f:
                rs=[{k.split('_',1)[1]:f[k] for k in f.files if k.startswith(f'p{j}_')} for j in range(len(POINTS))]
            check=hashlib.sha256()
            for r in rs:
                for k in ('dt','normal','area','state','owner','settled','loaded','measured'):check.update(r[k].tobytes())
                r['n']=int(r['n']);r['gamma']=float(r['gamma']);r['correct']=int(r['correct']);r['bad']=int(r['bad'])
            if check.hexdigest()!=doc['fingerprint']:raise ValueError('Saved packet identity differs')
            packets.append(rs)
    else:
        so=build();packets,model=sources()
    if len(packets)<2:raise RuntimeError('Fewer than two distinct eligible real input streams')
    compare(so,packets,model)


if __name__=='__main__':main()
