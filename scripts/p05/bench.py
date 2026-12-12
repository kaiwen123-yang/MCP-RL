"""Batched, warmed reference wall-time comparisons, including the cost of returning all trace arrays."""
from p05.common import *
os.environ['NUMBA_NUM_THREADS']='4'
os.environ['NUMBA_THREADING_LAYER']='workqueue'
from p05.soil import cuda,native,initialize,inputs,cpu
import numpy as np,torch,numba as nb,time
@nb.njit(parallel=True)
def many(law,state,cmd,pressure):
    n,t=cmd.shape
    z=np.empty_like(state);y=np.empty_like(cmd);w=np.empty((n,8))
    for i in nb.prange(n):
        a,b,c=cpu.propagate(state[i],law[i],.0002,cmd[i],pressure,0.)
        z[i]=a
        y[i]=b
        w[i]=c
    return z,y,w
def compare(path,rev):
    prior=POOL/(PREFIX+'bench.json')
    ticket=read(prior)
    before=Path(ticket['runtime'])/'work/p04'/(PREFIX+'bench')
    error=read(before/'error.json')
    check(ticket['state']=='ended' and ticket['exit_code']==1 and error['message']=='four cores required'
          and not (before/'metrics.json').exists(),'original audit')
    put(path/'recovery.json',dict(original_sha=sha(prior),original=read(prior),error=error,old_samples=0))
    width=min(4,len(os.sched_getaffinity(0)))
    check(width>=2,'need two logical CPUs within W61')
    _,r=complete(PREFIX+'soil-check')
    check(r['kernel']==sha(HERE/'column.cu'),'changed kernel')
    k=initialize();rows=[]
    nb.set_num_threads(width)
    for n in (128,2048,8192,32768):
        laws,_,mag,_,_,delay=inputs(n,'extreme',n)
        wave=np.sin(np.pi*np.arange(1,801)/800.)[:,None]**2
        state=np.zeros((4,n))
        for pressure in (True,False):
            if not pressure:
                state=truth[0].T.copy()
                state[2:]*=np.exp(-delay[None]/laws[5:7])
            u=wave*(mag if pressure else np.linspace(.001,.007,n))
            host=[obj.T.copy() for obj in (laws,state,u)]
            gpu=[native(obj)for obj in (laws,state,u)]
            # Both implementations use contiguous per-history or time-major layouts as appropriate.
            many(*host,pressure);cuda(k,*gpu,.0002,pressure);torch.cuda.synchronize()
            times={'cpu1':[],'parallel':[],'device':[],'transfer':[]}
            for z in range(3):
                for cores in ((1,width) if z%2==0 else (width,1)):
                    nb.set_num_threads(cores)
                    t=time.perf_counter();truth=many(*host,pressure)
                    times['cpu1'if cores==1 else 'parallel'].append(time.perf_counter()-t)
                t=time.perf_counter()
                got=cuda(k,*gpu,.0002,pressure);torch.cuda.synchronize()
                times['device'].append(time.perf_counter()-t)
                t=time.perf_counter()
                tmp=[native(obj)for obj in (laws,state,u)]
                test=cuda(k,*tmp,.0002,pressure)
                out=[a.cpu().numpy().T for a in test]
                times['transfer'].append(time.perf_counter()-t)
                del tmp,test,got
            gaps=[float(np.max(np.abs(a-b)))for a,b in zip(truth,out)]
            check(all(np.allclose(a,b,rtol=1.e-9,atol=c)for a,b,c in zip(truth,out,(1.e-10,1.e-8,1.e-7))),'CPU mismatch')
            v={name:float(np.median(a))for name,a in times.items()}
            row=dict(threads=width,n=n,pressure=pressure,ticks=800,samples_s=times,median_s=v,max_error=gaps,
                     speedup_cpu1_e2e=v['cpu1']/v['transfer'],speedup_parallel_e2e=v['parallel']/v['transfer'],
                     speedup_parallel_device=v['parallel']/v['device'])
            rows.append(row);put(path/'live.json',dict(phase='force' if pressure else 'displacement',step=len(rows),at=now(),n=n))
            put(path/'metrics.json',rows);print(row,flush=True)
            del host,gpu,out,u
    return dict(ok=True,rows=rows,kernel=r['kernel'],worker_affinity=sorted(os.sched_getaffinity(0)),
        backend=nb.threading_layer(),condition='single D57 with co-resident jobs; median of 3 interleaved runs. Packing/JIT excluded for both. Transfer includes H2D and D2H with full traces.')
if __name__=='__main__':run('bench-r1',compare)
