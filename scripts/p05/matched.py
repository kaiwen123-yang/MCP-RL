"""Task-matched CPU/GPU benchmark with fused candidate scoring on both processors."""
from p05.choice import *
@nb.njit(parallel=True)
def condensed(law,state,wave,depth):
    n=len(law);scores=np.empty((n,5,3));actions=np.full(n,-1,dtype=np.int32)
    for i in nb.prange(n):
        K,Y,H,J,L,t,u,Yv,Hv,v=law[i]
        A=math.exp(-.0002/t);B=math.exp(-.0002/u)
        j=(1.-A)*J;k=(1.-B)*L;C=1./K+j+k
        hrate=-math.expm1(-.0002/v)/Hv if Hv>0 else 0.
        best=1.e100
        for a in range(5):
            c,h,q,r=state[i]
            peak=0.;ss=0.;imp=0.
            for el in wave:
                f=Y+H*c;s=Yv+Hv*h if Hv>0 else 1.e30
                w=(el*depth[a])/.05-c-h-A*q-B*r
                P=max(0.,w/C);D=C
                if f<=s:
                    if P>f:
                        w+=f/H;D+=1./H;P=w/D
                    if P>s:P=(w+hrate*s)/(D+hrate)
                else:
                    if P>s:
                        w+=s*hrate;D+=hrate;P=w/D
                    if P>f:P=(w+f/H)/(D+1./H)
                c+=max(0.,(P-f)/H);h+=hrate*max(0.,P-s)
                q=A*q+j*P;r=B*r+k*P
                force=P*.001;peak=max(peak,force);dif=force-60.*el
                ss+=dif*dif;imp+=force
            error=math.sqrt(ss/800.)
            scores[i,a,0]=peak;scores[i,a,1]=error;scores[i,a,2]=imp*.0002
            if peak<=110. and error<best:
                actions[i]=a;best=error
    return scores,actions
import math
def control(out,rev):
    _,proof=complete(PREFIX+'choice')
    check(proof['cuda_sha']==sha(HERE/'choice.cu'),'kernel')
    check(len(os.sched_getaffinity(0))>=2,'two CPU threads')
    nb.set_num_threads(2)
    ref=initialize();gpu=kernel()
    wave=np.sin(np.pi*np.arange(1,801)/800.)**2;depth=np.array(DEPTHS)*.001
    rows=[]
    for n in (128,2048,8192,32768):
        law,_,mag,shape,mix,delay=inputs(n,'extreme',n+31708)
        pulse=(1.-mix)*wave[:,None]**shape+mix*(4*wave*(1-wave))[:,None]
        t=native(pulse*(mag/pulse.max(0)))
        z,_,w=cuda(ref,native(law),native(np.zeros((4,n))),t,.0002,True)
        check(float(w[7].abs().max())<1e-9,'preparation')
        state=z.cpu().numpy();state[2:]*=np.exp(-delay[None]/law[5:7])
        params=(law,state,wave,depth);host=(law.T.copy(),state.T.copy(),wave,depth)
        cuda_params=tuple(native(v)for v in params)
        exact,oracle=choose_cpu(*host)
        condensed(*host);choose_device(gpu,cuda_params);torch.cuda.synchronize()
        times={'cpu2':[],'device':[],'host_round_trip':[]}
        for rep in range(5):
            for key in (('cpu2','device','host_round_trip')if rep%2==0 else ('host_round_trip','device','cpu2')):
                start=time.perf_counter()
                if key=='cpu2':scores,action=condensed(*host)
                if key=='device':a,b=choose_device(gpu,cuda_params);torch.cuda.synchronize()
                if key=='host_round_trip':
                    g,act=choose_device(gpu,tuple(native(v)for v in params));pred=act.cpu().numpy()
                times[key].append(time.perf_counter()-start)
            check(np.array_equal(oracle,action)and np.array_equal(pred,oracle)and np.array_equal(b.cpu().numpy(),oracle),'decisions')
        gs=g.cpu().numpy().transpose(2,0,1)
        check(all(np.allclose(exact,x,rtol=1.e-9,atol=1.e-8) for x in (gs,scores)),'score parity')
        med={k:float(np.median(v))for k,v in times.items()}
        rows.append(dict(n=n,actions=n*5,chosen=int((oracle>=0).sum()),decision_diff=0,threads=2,
                max_deviation=[float(np.max(np.abs(exact-q)))for q in (gs,scores)],times=times,medians=med,
                cpu_over_device=med['cpu2']/med['device'],cpu_over_transfer=med['cpu2']/med['host_round_trip']))
        put(out/'metrics.json',rows);put(out/'live.json',dict(step=len(rows),at=now(),n=n))
    return dict(ok=True,rows=rows,affinity=sorted(os.sched_getaffinity(0)),kernel=proof['cuda_sha'],
        scope='Matched five decisions, no energy log in either timed loop. Original Numba energy calculation separately checks all actions. 5 repeats, co-resident jobs, CPU and GPU native layout. Not end-to-end controller or RL throughput.')
if __name__=='__main__':run('matched',control)
