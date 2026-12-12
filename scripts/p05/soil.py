"""GPU copy of P03 soil_core serial cap columns, with explicit CPU parity and passive energy gates."""
from p05.common import *
from p03 import soil_core as cpu
import ctypes,tempfile,time
import numpy as np
import torch
SEED=2026121305
DEPTHS=(3.,4.,4.25,4.5,4.75)
NSTEP=800
LAWS=tuple(cpu.LAWS)
# Training, interpolation, new constitutive family and joint parameter extremes are generated separately.
SPLITS={'train':64,'inrange':8,'transfer':8,'extreme':8}
CHUNK=16384
def initialize():
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    caps=torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory()as t:
        target=t+'/fields.so'
        subprocess.run(['/usr/local/cuda/bin/nvcc','--shared','-Xcompiler','-fPIC','-O3','--fmad=false',
                        '-arch=sm_'+str(caps[0])+str(caps[1]),str(HERE/'column.cu'),'-o',target],check=True)
        k=ctypes.CDLL(target).columns
        k.restype=ctypes.c_int
        k.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,ctypes.c_void_p]
    return k
def cuda(k,a,x,u,dt,pressure):
    n=a.shape[1];t=u.shape[0]
    check(all(v.device.type=='cuda' and v.is_contiguous()and v.dtype==torch.float64 for v in (a,x,u))
          and a.shape==(10,n) and x.shape==(4,n)and u.shape[1]==n and n*t<2**31,'layout')
    z=torch.empty_like(x);y=torch.empty_like(u);w=torch.empty((8,n),device=u.device,dtype=x.dtype)
    ret=k(*(q.data_ptr()for q in (a,x,u,z,y,w)),n,t,dt,int(pressure),torch.cuda.current_stream().cuda_stream)
    check(ret==0,'CUDA launch '+str(ret))
    return z,y,w

def host(a,x,u,dt,pressure):
    data=[cpu.propagate(tuple(x[:,i]),tuple(a[:,i]),dt,np.ascontiguousarray(u[:,i]),pressure,0.) for i in range(u.shape[1])]
    return [np.stack(v,axis=1)for v in zip(*data)]
def native(v):return torch.as_tensor(np.ascontiguousarray(v),device='cuda',dtype=torch.float64)
def inputs(n,split,ix):
    r=np.random.default_rng(np.random.SeedSequence([SEED,list(SPLITS).index(split),ix]))
    new=split=='transfer';tail=split=='extreme'
    kinds=r.integers(1,6,size=n)
    if new:kinds.fill(LAWS.index('dual_transfer'))
    if tail:kinds=r.integers(1,len(LAWS),size=n)
    laws=np.array([cpu.LAWS[k]for k in LAWS],np.float64)[kinds].T.copy()
    # Log-uniform perturbations preserve signs and positive times. All ten parameters are held throughout a history.
    span=.10 if not tail else .32
    noise=r.uniform(-span,span,size=laws.shape)
    if tail:
        noise[0]=r.choice((-1.,1.),n)*r.uniform(.20,.36,n)
        noise[5:7]=r.choice((-1.,1.),(2,n))*r.uniform(.28,.6,(2,n))
    laws*=np.exp(noise)
    mag=r.uniform(30,110,n) if not tail else r.uniform(90,145,n)
    shape=r.uniform(.75,2.65,n)
    eta=r.uniform(0,.85,n)
    delay=np.exp(r.uniform(np.log(.45),np.log(12.),n))
    if tail:delay=np.where(r.random(n)<.5,r.uniform(.08,.34,n),r.uniform(14,30,n))
    return laws,kinds,mag,shape,eta,delay

def qualify(out,rev):
    k=initialize();rows=[]
    for n,dt in [(128,.0002),(128,.0001),(128,.00005),(8192,.0002)]:
        ticks=round(.16/dt)
        laws,_,mag,_,_,delay=inputs(n,'extreme',n)
        for i,key in enumerate(LAWS):laws[:,i]=cpu.LAWS[key]
        wave=np.sin(np.pi*np.arange(1,ticks+1)/ticks)[:,None]**2
        u=wave*mag
        u[:,0]=0.;u[:,1]=60.;u[:,2]=110.
        state=np.zeros((4,n))
        for isload in (True,False):
            if not isload:
                state[:2]=old[:2]
                state[2:]=old[2:]*np.exp(-delay[None]/laws[5:7])
                u=wave*np.linspace(.001,.007,n)
            # JIT and CUDA warmup excluded. CPU is the single-core original plus batched Python packing.
            host(laws[:,:1],state[:,:1],u[:,:1],dt,isload)
            v=[native(a) for a in (laws,state,u)]
            cuda(k,*v,dt,isload);torch.cuda.synchronize()
            t=time.perf_counter();ref=host(laws,state,u,dt,isload);tc=time.perf_counter()-t
            times=[];e2e=[]
            for _ in range(3):
                begin=time.perf_counter()
                args=[native(a)for a in (laws,state,u)];torch.cuda.synchronize()
                start=time.perf_counter();got=cuda(k,*args,dt,isload);torch.cuda.synchronize()
                times.append(time.perf_counter()-start)
                arrays=[z.cpu().numpy()for z in got];e2e.append(time.perf_counter()-begin)
            delta=[float(np.max(abs(a-b)))for a,b in zip(ref,arrays)]
            ok=all(np.allclose(a,b,rtol=1e-9,atol=limit)for a,b,limit in zip(ref,arrays,(1e-10,1e-8,1e-7)))
            old=ref[0]
            w=arrays[2]
            row=dict(n=n,ticks=ticks,dt=dt,pressure=isload,max_error=delta,match=ok,
                     work_residual=float(abs(w[7]).max()),negative_dissipation=float(w[1].min()),
                     cpu_s=tc,gpu_s=float(np.median(times)),with_transfer_s=float(np.median(e2e)),
                     measured_ratio=tc/float(np.median(e2e)))
            rows.append(row);put(out/'parity.json',rows);print(row,flush=True)
            check(ok and row['work_residual']<1.e-9 and row['negative_dissipation']>=-1.e-7,'CPU/GPU discrepancy')
    return dict(ok=True,scope='zero-offset serial cap; matched Numba and CUDA FP64. Not a whole-robot benchmark.',
                kernel=sha(HERE/'column.cu'),cpu=sha(Path(cpu.__file__)),gpu=torch.cuda.get_device_name(),
                simulated_column_steps=sum(r['n']*r['ticks']for r in rows),parity=rows)
def feasible(w):
    return (w[0]<.35)&(w[1]>=-1.e-7)&(w[4:7].min(0).values>=-1.e-9)&(w[7].abs()<1.e-9)&torch.isfinite(w).all(0)

def simulate(k,split,ix):
    n=CHUNK
    a,kind,mag,shape,eta,delay=inputs(n,split,ix)
    la=native(a)
    s=torch.zeros((4,n),device='cuda',dtype=torch.float64)
    t=torch.arange(1,NSTEP+1,device='cuda',dtype=s.dtype)[:,None]/NSTEP
    wave=(torch.pi*t).sin().square()
    # Smooth single/double loading histories, normalized to the scheduled peak.
    mix=native(eta)
    cmd=(1-mix)*wave.pow(native(shape))+mix*(2*torch.pi*t).sin().square()
    cmd=cmd*(native(mag)/cmd.max(0).values)
    z,depth,w=cuda(k,la,s,cmd,.0002,True)
    valid=feasible(w)
    pre=z.sum(0)*50.
    z[2:]*=torch.exp(-native(delay)[None]/la[5:7])
    current=z.sum(0)*50.
    feat=torch.stack([current,native(delay),pre,cmd.max(0).values,cmd.sum(0)*.0002,depth.max(0).values*1000])
    history=torch.cat([cmd.view(32,25,n).mean(1),depth.view(32,25,n).mean(1)*1000],0)
    outcome=[];checks=[];worst=w[7].abs().max()
    for h in DEPTHS:
        # Fixed absolute action relative to undeformed datum. Information about the hidden state is not an input.
        u=(wave*(h*.001)).expand(-1,n).contiguous()
        _,f,b=cuda(k,la,z,u,.0002,False)
        worst=torch.maximum(worst,b[7].abs().max())
        checks.append(feasible(b)&valid)
        outcome.append(torch.stack([f.max(0).values,(f-60.*wave).square().mean(0).sqrt(),f.sum(0)*.0002]))
    y=torch.stack(outcome,0).permute(2,0,1)
    x=torch.cat((feat,history),0).T
    check(bool(torch.isfinite(y).all() and torch.isfinite(x).all()) and float(worst)<1e-9,'energy or signal')
    return dict(x=x.float().cpu().numpy(),y=y.float().cpu().numpy(),valid=torch.stack(checks,1).cpu().numpy(),
                law=kind.astype(np.uint8)),float(worst)
def generate(out,rev):
    _,proof=complete(PREFIX+'soil-check')
    check(proof['kernel']==sha(HERE/'column.cu')and proof['source']==rev,'unqualified GPU')
    k=initialize();tick=time.perf_counter();stats={};done=0
    for split,count in SPLITS.items():
        n=bad=excess=0;worst=0.
        for ix in range(count):
            data,err=simulate(k,split,ix)
            worst=max(worst,err)
            n+=CHUNK;bad+=int((~data['valid']).sum())
            excess+=int((data['y'][:,:,0]>110).sum())
            np.savez(out/(split+f'-{ix:03d}.npz'),**data)
            done+=1
            put(out/'live.json',dict(phase=split,step=done,total=sum(SPLITS.values()),
                histories=CHUNK*done,elapsed_s=time.perf_counter()-tick,at=now()))
        stats[split]=dict(histories=n,actions=n*len(DEPTHS),inadmissible=bad,above_110N=excess,worst_balance_J=worst)
    return dict(ok=True,seed=SEED,kernel=proof['kernel'],features='current_mm age_s prior_mm peak_N impulse_Ns max_mm 32 load bins 32 penetration bins',
                targets='peak_N rmse_60N impulse_Ns',laws=LAWS,actions_mm=DEPTHS,splits=stats,histories=done*CHUNK,
                simulated_column_steps=done*CHUNK*6*NSTEP,gpu=torch.cuda.get_device_name(),
                elapsed_s=time.perf_counter()-tick,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':
    name=sys.argv[1];run('soil-'+name,{'check':qualify,'data':generate}[name])
