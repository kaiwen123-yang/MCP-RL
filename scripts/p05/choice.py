"""Known-state action search. The GPU returns only an integer per history for timed transfer."""
from p05.common import *
from p05.bench import nb,torch,np,cpu,inputs,native
from p05.soil import initialize,cuda,DEPTHS
import tempfile,ctypes,time
def kernel():
    cap=torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory()as d:
        file=d+'/choice.so'
        subprocess.run(['/usr/local/cuda/bin/nvcc','--shared','-Xcompiler','-fPIC','-O3','--fmad=false',
            '-arch=sm_'+str(cap[0])+str(cap[1]),str(HERE/'choice.cu'),'-o',file],check=True)
        k=ctypes.CDLL(file).select_action
        k.restype=ctypes.c_int;k.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    return k
def choose_device(k,params):
    law,state,wave,depth=params
    n=law.shape[1]
    scores=torch.empty((5,3,n),dtype=torch.float64,device='cuda')
    selected=torch.empty(n,dtype=torch.int32,device='cuda')
    check(all(a.dtype==torch.float64 and a.is_contiguous()and a.device.type=='cuda'for a in params)
          and law.shape==(10,n)and state.shape==(4,n)and wave.shape==(800,)and depth.shape==(5,),'shape')
    err=k(*(v.data_ptr()for v in (*params,scores,selected)),n,len(wave),torch.cuda.current_stream().cuda_stream)
    check(err==0,'CUDA status '+str(err))
    return scores,selected
@nb.njit(parallel=True)
def choose_cpu(law,state,wave,depth):
    n=len(law);scores=np.empty((n,5,3));actions=np.full(n,-1,dtype=np.int32)
    for i in nb.prange(n):
        best=1.e100
        for j in range(5):
            _,force,_=cpu.propagate(state[i],law[i],.0002,depth[j]*wave,False,0.)
            peak=0.;ss=0.;imp=0.
            for k in range(800):
                peak=max(peak,force[k]);delta=force[k]-60.*wave[k]
                ss+=delta*delta;imp+=force[k]
            err=np.sqrt(ss/800.)
            scores[i,j,0]=peak;scores[i,j,1]=err;scores[i,j,2]=imp*.0002
            if peak<=110 and err<best:best=err;actions[i]=j
    return scores,actions
def test(out,rev):
    _,r=complete(PREFIX+'bench-r1')
    check(r['kernel']==sha(HERE/'column.cu'),'kernel identity')
    width=min(4,len(os.sched_getaffinity(0)))
    nb.set_num_threads(width)
    ref=initialize();gpu=kernel();rows=[]
    wave=np.sin(np.pi*np.arange(1,801)/800.)**2
    depth=np.array(DEPTHS)*.001
    for n in (128,2048,8192,32768):
        # Independent extreme histories. The preparation and idle period are shared outside timing.
        law,_,mag,shape,mix,delay=inputs(n,'extreme',n+902)
        pulse=(1.-mix)*wave[:,None]**shape+mix*(4*wave*(1-wave))[:,None]
        load=pulse*(mag/pulse.max(0))
        z,_,w=cuda(ref,native(law),native(np.zeros((4,n))),native(load),.0002,True)
        check(float(w[7].abs().max())<1e-9,'preparation balance')
        state=z.cpu().numpy()
        state[2:]*=np.exp(-delay[None]/law[5:7])
        cpu_params=(law.T.copy(),state.T.copy(),wave,depth)
        params=(law,state,wave,depth)
        cuda_params=tuple(native(v)for v in params)
        ref_cpu=choose_cpu(*cpu_params)
        choose_device(gpu,cuda_params);torch.cuda.synchronize()
        times=dict(cpu=[],device=[],host_round_trip=[])
        for rep in range(3):
            t=time.perf_counter()
            scores,actions=choose_cpu(*cpu_params)
            times['cpu'].append(time.perf_counter()-t)
            t=time.perf_counter();gs,ga=choose_device(gpu,cuda_params);torch.cuda.synchronize()
            times['device'].append(time.perf_counter()-t)
            t=time.perf_counter();p=tuple(native(v) for v in params)
            g,act=choose_device(gpu,p);picked=act.cpu().numpy()
            times['host_round_trip'].append(time.perf_counter()-t)
            check(np.array_equal(actions,ref_cpu[1]) and np.array_equal(picked,ga.cpu().numpy()),'repeatability')
        val=g.cpu().numpy().transpose(2,0,1)
        errors=np.max(abs(scores-val),axis=(0,1))
        med={k:float(np.median(t))for k,t in times.items()}
        row=dict(histories=n,actions=5*n,steps=5*n*800,threads=width,
            rejected_by_both=int(((picked<0)&(actions<0)).sum()),different=int((picked!=actions).sum()),
            score_deviation=errors.tolist(),times=times,median_s=med,speedup_device=med['cpu']/med['device'],
            speedup_roundtrip=med['cpu']/med['host_round_trip'])
        rows.append(row);put(out/'metrics.json',rows);put(out/'live.json',dict(step=len(rows),n=n,at=now()))
        check(np.isfinite(val).all() and np.allclose(scores,val,rtol=1.e-9,atol=1.e-8) and row['different']==0,'action/score parity')
    return dict(ok=True,rows=rows,processor_ids=sorted(os.sched_getaffinity(0)),cuda_sha=sha(HERE/'choice.cu'),
                assumption='Known internal state and parameters. Timed segment starts after preparation/aging. Same requested decision, different intermediates. CPU reference also calculates per-step diagnostics. Three repeats under co-tenancy.')
if __name__=='__main__':run('choice',test)
