"""Measure the no-wait CUDA upper bound on real independent A/B material packets."""
import ctypes as ct,json,statistics,subprocess,sys,time,os,itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from column_build import ROOT,W,OLD,digest
SIB=ROOT.parent/'MCP-RL-w61-material'
sys.path[:0]=[str(ROOT/'scripts/w61/cpu_sampling'),str(ROOT/'scripts'),str(SIB/'scripts/w61/material/collectors')]
from replay import execute,SIG,DATA
from transport import input_views,output_views,IN_BYTES,OUT_BYTES,TICKS,MAX_CELLS

def main():
    compare_v2='--v2' in sys.argv
    binary=W/'build/exact-material-v2.so' if compare_v2 else OLD/'exact-material.so'
    host=ct.CDLL(str(binary));host.w57_packet.argtypes=SIG
    cpus=sorted(os.sched_getaffinity(0));width=3 if compare_v2 else 1
    if len(cpus)<width*2:raise ValueError('Two separate assigned core groups required for the hardware replay')
    next_group=itertools.count()
    def cpu_group():
        i=next(next_group);os.sched_setaffinity(0,cpus[width*i:width*(i+1)])
        if compare_v2:host.w61_column_workers(width)
    build=W/'build';source=ROOT.parent/'MCP-RL-w59/scripts/s1_w59_m1_correction.cc'
    text=source.read_text().replace('    const int k = ticks - 1;','    w61_exact::Scope scope;\n    const int k = ticks - 1;')
    text=text.replace('#include "s1_w57_material_columns.cc"','#include "'+str(OLD/'s1_w57_material_columns.cc')+'"')
    (build/'exact-correction.cc').write_text(text)
    corrfile=build/'exact-correction.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-I'+str(OLD),'-I'+str(ROOT/'scripts/w61/cpu_sampling'),str(build/'exact-correction.cc'),'-o',str(corrfile)],check=True)
    prog=ct.CDLL(str(corrfile)).w59_correct_last
    from s1_w60_cpu_observer import ARRAY,BYTE
    prog.argtypes=[*SIG,ARRAY,BYTE];prog.restype=None
    device=ct.CDLL(str(DATA/'fused-m1.so'));ptr=ct.c_void_p
    device.w61_create.argtypes=[ptr,ct.c_int,ct.c_int,ct.c_int,ct.POINTER(ptr)]
    device.w61_dispatch.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ptr];device.w61_destroy.argtypes=[ptr]
    buf=[np.empty(IN_BYTES+OUT_BYTES,'u1') for _ in range(2)]
    ips=np.array([b.ctypes.data for b in buf],np.uintp);ops=ips+np.uintp(IN_BYTES)
    pairs=[]
    for run in ('prefix12-cpu-a02','full0-cpu','full1-cpu'):
        cases=[]
        for c in ('A','B'):
            with np.load(DATA/run/c/'parity-samples.npz') as z:
                model=z['model'];cases.append({int(k[1:].split('_')[0]):{j[len(k)-1:]:z[j] for j in z.files if j.startswith(k[:-1])} for k in z.files if k.endswith('_n')})
        for seq in sorted(cases[0].keys() & cases[1].keys()):pairs.append((run,seq,[c[seq] for c in cases]))
    h=ptr()
    if device.w61_create(model.ctypes.data,2,MAX_CELLS,TICKS,ct.byref(h)):raise RuntimeError('Cannot initialize resident CUDA packet workspace')
    rows=[]
    with ThreadPoolExecutor(2,initializer=cpu_group) as pool:
        for run,seq,d in pairs:
            counts=np.array([int(p['n']) for p in d],dtype='i4');gam=np.array([float(p['gamma']) for p in d])
            host_ms=[];device_ms=[];launch_ms=[];masks=True;equality=True;force_error=0.;state_error=0.
            def cpu():
                start=time.perf_counter()
                future=[pool.submit(execute,host,model,p) for p in d]
                values=[f.result()[0] for f in future]
                return values,1000*(time.perf_counter()-start)
            def gpu():
                start=time.perf_counter()
                for n,p,b in zip(counts,d,buf):
                    for a,k in zip(input_views(b,int(n),TICKS),('dt','normal','area','start_state','owners','start_settled','start_loaded')):np.copyto(a,p[k])
                begin=time.perf_counter()
                if device.w61_dispatch(h,2,counts.ctypes.data,gam.ctypes.data,ips.ctypes.data,ops.ctypes.data):raise RuntimeError('CUDA calculation failed')
                launch=1000*(time.perf_counter()-begin)
                def finish(i):
                    p=d[i];n=int(counts[i]);state,before,forces,stats,bad,settled,loaded,was,trace=output_views(buf[i],n,TICKS)
                    diag=np.zeros((4,8),'f8')
                    if bad[0]<0:prog(model,n,TICKS,p['dt'],p['normal'],p['area'],p['owners'],gam[i],state,settled,loaded,forces,stats,trace,int(p['correct']),p['measured'],diag,before,was)
                    return (int(bad[0]),*[x.copy() for x in (state,settled,loaded,forces,stats,trace,diag)])
                futures=[pool.submit(finish,i) for i in range(2)]
                vals=[f.result() for f in futures]
                return vals,1000*(time.perf_counter()-start),launch
            for rep in range(5):
                if rep%2:v,tc=cpu();g,tg,tk=gpu()
                else:g,tg,tk=gpu();v,tc=cpu()
                if rep:host_ms.append(tc);device_ms.append(tg);launch_ms.append(tk)
            for a,b in zip(v,g):
                equality&=(a[0]==b[0] and all(x.tobytes()==y.tobytes() for x,y in zip(a[1:],b[1:])))
                masks&=(a[0]==b[0] and all(np.array_equal(a[k],b[k]) for k in (2,3,6)))
                force_error=max(force_error,float(np.max(np.abs(a[4]-b[4]))));state_error=max(state_error,float(np.max(np.abs(a[1]-b[1]))))
            rows.append(dict(source=run,seq=seq,columns=counts.tolist(),both_real_inputs=True,
                same_status_and_masks=masks,bitwise=equality,max_force_N=force_error,max_state=state_error,
                cpu_pair_ms=statistics.median(host_ms),gpu_pair_ms=statistics.median(device_ms),gpu_launch_transfer_sync_ms=statistics.median(launch_ms)))
    device.w61_destroy(h)
    res=dict(pairs=len(rows),packets=2*len(rows),input_scope='Independent original A/B collectors, resident CUDA buffers, no broker/arrival wait, full host correction in parallel.',
             cpu_source=digest(binary),cpu_workers_per_collector=width,gpu_source=digest(DATA/'fused-m1.so'),host_correction_sha256=digest(corrfile),
             paired_speedup=sum(r['cpu_pair_ms'] for r in rows)/sum(r['gpu_pair_ms'] for r in rows),bitwise_pairs=sum(r['bitwise'] for r in rows),
             identical_masks_and_return_codes=all(r['same_status_and_masks'] for r in rows),max_force_difference_N=max(r['max_force_N'] for r in rows),
             max_state_difference=max(r['max_state'] for r in rows),rows=rows)
    (W/('direct-cuda-v2.json' if compare_v2 else 'direct-cuda.json')).write_text(json.dumps(res,indent=2)+'\n')
    print({k:v for k,v in res.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
