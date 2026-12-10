"""D57 offline M1 replay on native packets, shared weights and private cell slices.

Build from repository root, with PYTHONPATH=src:scripts:
 /usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_120 --fmad=false -shared \
   -Xcompiler=-fPIC scripts/w63/next/perf_batch.cu -o work/next/perf_batch.so
 python -m w63.next.perf_capture ../MCP-RL-w63/work/w63/jobs work/next/packets
 python -m w63.next.perf_batch work/next/packets OUTPUT.json
"""
import ctypes as ct
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch

from s1_w57_material import W57MaterialObserver
from s1_w60_cpu_observer import ARRAY, BYTE, INDEX
from w63.next.perf_capture import PARAMETERS, WEIGHTS
from w63.next.material_views import sha

LIB = Path('work/next/perf_batch.so')
CORRECTION = Path('../MCP-RL-w59/work/w59/m1-gpu-study/correction.so')
KEYS = ('state','settled','loaded','force','stats','trace','diag')


def load(data):
    with np.load(data) as z:
        return {k:z[k] for k in z.files}


def virgin(row):
    return dict(row,state=np.zeros_like(row['state']),loaded=np.zeros_like(row['loaded']),
                settled=np.ones_like(row['settled']))


def stats(t):
    a=np.asarray(t)
    return dict(n=len(a),p50_ms=np.median(a)*1000,p95_ms=np.quantile(a,.95)*1000,
                p99_ms=np.quantile(a,.99)*1000,max_ms=a.max()*1000,total_s=a.sum())


class Native:
    def __init__(self):
        observer=W57MaterialObserver(PARAMETERS,WEIGHTS,mode='M1')
        self.model=observer.ground.law.model
        self.cpu=observer.native
        self.correct=ct.CDLL(str(CORRECTION)).w59_correct_last
        self.correct.argtypes=[ARRAY,ct.c_int,ct.c_int,ARRAY,ARRAY,ARRAY,INDEX,ct.c_double,
                               ARRAY,BYTE,BYTE,ARRAY,ARRAY,BYTE,ct.c_int,ARRAY,ARRAY,ARRAY,BYTE]
        self.correct.restype=None

    def apply(self,p,data=None):
        n=len(p['state'])
        if data is None:
            data=dict(state=p['state'].copy(),settled=p['settled'].copy(),loaded=p['loaded'].copy(),
                      force=np.zeros((10,4)),stats=np.zeros((10,4)),trace=np.empty((10,n),'u1'))
        data['diag']=np.zeros((4,8))
        args=(self.model,n,10,p['dt'],p['normal'],p['area'],p['owner'],.025,
              data['state'],data['settled'],data['loaded'],data['force'],data['stats'],
              data['trace'],1,p['measured'],data['diag'])
        if 'before' in data:
            self.correct(*args,data['before'],data['was_loaded'])
        else:
            bad=self.cpu.w57_packet(*args)
            if bad>=0:
                raise ArithmeticError(('CPU packet rejected',bad))
        return data


class Batch:
    def __init__(self,native):
        self.native=native
        self.library=ct.CDLL(str(LIB))
        self.fn=self.library.w63_many
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_void_p]*18
        self.step_bytes=self.library.w63_step_bytes()
        self.device=torch.device('cuda')
        self.weights=torch.as_tensor(native.model,device=self.device)
        torch.cuda.synchronize()

    def replay(self,rows):
        tic=perf_counter()
        w=len(rows)
        size=np.array([len(r['state']) for r in rows],dtype=np.int32)
        offsets=np.r_[np.int32(0),np.cumsum(size,dtype=np.int32)]
        n=int(offsets[-1])
        # Ragged slices follow input world order. The innermost cell order stays
        # unchanged, so force reduction does not merge or permute physical cells.
        dt=rows[0]['dt']
        if any(not np.array_equal(r['dt'],dt) for r in rows):
            raise ValueError('Mixed timestamps require separate subbatches')
        host=[offsets,dt]+[np.concatenate([r[k] for r in rows],axis=axis)
                      for k,axis in [('normal',1),('area',1),('owner',1),('state',0),('settled',0),('loaded',0)]]
        ready=perf_counter()
        gpu=[torch.as_tensor(v,device=self.device) for v in host]
        steps=torch.empty(self.step_bytes*n*10,dtype=torch.uint8,device=self.device)
        failure=torch.empty(n,dtype=torch.int32,device=self.device)
        before=torch.empty_like(gpu[5])
        force=torch.empty((w,10,4),dtype=torch.float64,device=self.device)
        peaks=torch.empty_like(force)
        bad=torch.empty(w,dtype=torch.int32,device=self.device)
        prior=torch.empty_like(gpu[7])
        trace=torch.empty((10,n),dtype=torch.uint8,device=self.device)
        counts=torch.empty_like(bad)
        torch.cuda.synchronize()
        copied=perf_counter()
        args=[self.weights,*gpu,steps,failure,before,force,peaks,bad,prior,trace,counts]
        status=self.fn(torch.cuda.current_stream().cuda_stream,w,n,*[x.data_ptr() for x in args])
        if status:
            raise RuntimeError(('GPU launch',status))
        torch.cuda.synchronize()
        done=perf_counter()
        buffers={k:x.cpu().numpy() for k,x in zip(
             ('state','settled','loaded','before','force','stats','bad','was_loaded','trace','count'),
             [*gpu[5:],before,force,peaks,bad,prior,trace,counts],strict=True)}
        if np.any(buffers['bad']>=0) or not np.array_equal(buffers['count'],size):
            raise ArithmeticError(('GPU first error or node imbalance',buffers['bad'],buffers['count']-size))
        downloaded=perf_counter()
        result=[]
        for widx,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
            d={k:buffers[k][lo:hi] for k in ('state','settled','loaded','before','was_loaded')}
            d['trace']=buffers['trace'][:,lo:hi].copy()
            d['stats']=buffers['stats'][widx]
            d['force']=buffers['force'][widx]
            result.append(self.native.apply(rows[widx],d))
        end=perf_counter()
        return result, np.array([ready-tic,copied-ready,done-copied,downloaded-done,end-downloaded,end-tic])


def errors(expected,output):
    return np.asarray([np.max(np.abs(output[k].astype(float)-expected[k].astype(float))) for k in KEYS])


def health(p,r):
    loaded=r['trace'].astype(bool)
    new=loaded & ~np.vstack([p['loaded'],loaded[:-1]]).astype(bool)
    released=~loaded & np.vstack([p['loaded'],loaded[:-1]]).astype(bool)
    dt=p['dt'][:,None]
    assert p['loaded'].sum()+new.sum()==r['loaded'].sum()+released.sum()
    return dict(nodes=len(r['state']),active_in=int(p['loaded'].sum()),activated=int(new.sum()),
        released=int(released.sum()),active_out=int(r['loaded'].sum()),free_progress_in=int(((p['settled']==0)&(p['loaded']==0)).sum()),
        free_progress_out=int(((r['settled']==0)&(r['loaded']==0)).sum()),active_node_steps=int(loaded.sum()),
        residual=float(r['stats'][:,3].max()),strain=float(r['stats'][:,0].max()),
        peak_plane_penetration_m=float(np.max(-p['normal'][loaded],initial=0)*.05),
        impulse_Ns=float(np.sum(r['force']*dt)),normal_work_on_foot_J=float(np.sum(r['force']*dt*p['vel'][:,:,2])),
        overflow=0,first_bad=None)


def main(folder,dest):
    meta=json.loads((folder/'sources.json').read_text())
    tic=perf_counter()
    rows=[load(folder/r['packet']) for r in meta['packets']]
    io=perf_counter()-tic
    cpu=Native()
    before=perf_counter()
    gpu=Batch(cpu)
    warm,cold=gpu.replay(rows[:1])
    init=perf_counter()-before
    original,reset={},{}
    per=[]
    for i,p in enumerate(rows):
        ref=cpu.apply(p)
        prior={k:p['expected_'+k] for k in KEYS}
        assert np.array_equal(errors(prior,ref),np.zeros(len(KEYS)))
        ref_reset=cpu.apply(virgin(p))
        for label,datum,source in [('original',ref,p),('virgin',ref_reset,virgin(p))]:
            obs=health(source,datum)
            assert obs['residual']<=1e-7 and obs['strain']<=.02
            if label=='original':
                per.append(dict(**meta['packets'][i],original=obs))
            else:
                per[i]['virgin']=obs
        original[i]=ref
        reset[i]=ref_reset
    baseline={}
    report=dict(schema='s1-w63-offline-m1-batch-v2',device=torch.cuda.get_device_name(),
        backend='FP64 W59 8-lane centered Newton, world-local reductions, W59 host M1 correction. Frozen W57 CPU reference.',
        measured_boundary='Ten native 0.2ms substeps from support fork or existing A0C0. 16 physical prefixes x 4 packet endpoints; repeated timings and resets are not independent trials.',
        excluded='File IO reported separately. Packet timing includes host packing and correction. Excludes footprint discovery, event ledger, controller, plant, logging, true TM02 integration and next-command latency.',
        clocks='All 64 measured dt sequences compared exactly. First failure stops its batch. No truncation or silent CPU substitution.',
        restart='All packet states reloaded from private immutable snapshots. On alternate rows e, q, stress, loaded and settled are reset to a virgin world and evaluated against its own CPU result. Width one alternates serial generations.',
        source_build=dict(capture_sha256=sha(Path(__file__).with_name('perf_capture.py')),
            batch_sha256=sha(Path(__file__)),kernel_sha256=sha(Path(__file__).with_suffix('.cu')),
            w59_propagation_sha256=sha('scripts/s1_w59_m1_gpu.cu'),w59_correction_sha256=sha(CORRECTION),
            m1_cpu_sha256=meta['cpu_library_sha256'],weights_sha256=meta['weights_sha256']),
        source_reconstruction_wall_s=meta['source_wall_s'],file_read_s=io,cold_init_plus_one_packet_s=init,
        first_batch_wall_s=cold[-1],widths=[],original_and_reset_CPU=per,
        max_error_fields=KEYS,whole_robot_speedup=None,matched_E30_admitted=False,
        new_robot_steps=0,new_planner_rollouts=0,new_qp=0,training_updates=0)
    rg=np.random.default_rng(630510)
    for width in (1,2,8,16,32,64):
        for pattern in ('natural','permuted','adjacent_reset'):
            order=np.arange(len(rows)) if pattern=='natural' else rg.permutation(len(rows))
            timing=[];host=[];metrics=[];peak_impulse=peak_work=0.
            comparisons=0; exact_cross=0; count_reset=0
            for begin in range(0,64,width):
                ids=order[begin:begin+width]
                tags=[pattern=='adjacent_reset' and bool((begin+k)%2) for k in range(width)]
                batch=[virgin(rows[i]) if tag else rows[i] for i,tag in zip(ids,tags)]
                count_reset+=sum(tags)
                # Alternate the order of the measured same-input implementations.
                flip=(begin//width + width)%2
                for kind in (('gpu','cpu') if flip else ('cpu','gpu')):
                    if kind=='cpu':
                        t=perf_counter(); expected=[cpu.apply(p) for p in batch]; host.append(perf_counter()-t)
                    else:
                        out,elapsed=gpu.replay(batch);timing.append(elapsed)
                for i,tag,p,e,r in zip(ids,tags,batch,expected,out,strict=True):
                    assert np.array_equal(errors((reset if tag else original)[i],e),np.zeros(len(KEYS)))
                    err=errors(e,r)
                    metrics.append(err)
                    eh=health(p,e);rh=health(p,r)
                    peak_impulse=max(peak_impulse,abs(eh['impulse_Ns']-rh['impulse_Ns']))
                    peak_work=max(peak_work,abs(eh['normal_work_on_foot_J']-rh['normal_work_on_foot_J']))
                    if not (np.isfinite(err).all() and rh['residual']<=1e-7 and rh['strain']<=.02 and
                            np.all(err[[1,2,5]]==0)):
                        raise ArithmeticError(('native hard gate failed',width,pattern,i,err))
                    if not tag:
                        if i in baseline:
                            comparisons+=1
                            exact_cross+=int(np.all(errors(baseline[i],r)==0))
                            if comparisons!=exact_cross:
                                raise ArithmeticError(('cross-environment interference',width,pattern,i))
                        else:
                            baseline[i]=r
                            per[i]['gpu']=rh
                            per[i]['max_abs_delta']=err.tolist()
            timing=np.stack(timing)
            f=timing[:,5]
            result=dict(width=width,pattern=pattern,world_packets=64,reset_packets=count_reset,
                reorder_or_neighbor_exact=exact_cross,reorder_or_neighbor_compared=comparisons,
                rows_discarded=0,overflow=0,first_failure=None,CPU=stats(host),GPU_path=stats(f),
                phase_total_s=dict(zip(('assemble','upload_allocate_sync','kernel_and_sync','download_check','cpu_correction','all'),
                                         timing.sum(0))),max_abs_delta=np.max(metrics,axis=0).tolist(),
                peak_impulse_delta_Ns=peak_impulse,peak_normal_work_delta_J=peak_work,
                GPU_packets_per_s=64/f.sum(),GPU_effective_packet_sim_s_per_wall_s=.002*64/f.sum(),
                CPU_over_GPU_s=sum(host)/f.sum())
            report['widths'].append(result)
            print(width,pattern,result['CPU_over_GPU_s'],result['max_abs_delta'],flush=True)
    report['offline_batch_packets']=sum(r['world_packets'] for r in report['widths'])
    report['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    report['cuda_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
    report['wall_s']=perf_counter()-tic
    dest.write_text(json.dumps(report,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
