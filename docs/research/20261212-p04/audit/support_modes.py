"""Read the original 500 Hz telemetry. No model step or update; compact stdout only.
With no argument, read E11 identity. Otherwise argument is a directory with a
commands.npz panel and native500.npz in the E11 layout.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np, hashlib,sys,json
from pathlib import Path
D=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/root/autodl-tmp/MCP-RL-p03-e1743a5548f0/work/p03/P03-dev-E11-identity-7321-512')
def H(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
names=['common','front_rear','left_right','diagonal']
# Project vertical forces in FL, FR, RL, RR order. The four rows form an
# orthonormal basis in force space, not a basis of actual body torques.
M=.5*np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1.]])
assert np.array_equal(M@M.T,np.eye(4))
def stats(x):
    return np.round(np.percentile(x,[5,50,95]),7).tolist()
def first_and_mode(folder):
    f=folder/'commands.npz';dense=folder/'native500.npz'
    hs=[H(p) for p in (f,dense)]
    s=json.loads((folder/'summary.json').read_bytes())
    if folder.name.startswith('P03-dev-E11-'):
        assert hs==[s['metrics']['artifact_sha256'],s['native_sha']]
    with np.load(f,allow_pickle=False) as z:
        first,st,b,pose,vel,down=(z[k] for k in ('first','stop','restart','pose','vel','down_N'))
    with np.load(dense,allow_pickle=False) as z:
        dt=float(z['dt']);assert np.isclose(dt,.002)
        F,V=z['fz'],z['qvel']
        assert F.shape==(6000,384,4) and np.array_equal(vel,V[9::10],equal_nan=True)
        T=z['torque'] if 'torque' in z else None
    pop=np.flatnonzero(st>=0);assert len(pop)==320
    out=dict(label=folder.name,sources=hs,eligible=len(pop),terminal=int(sum(first[pop]==600)),warning='Survivors through each window only for per-window diagnostics. Not a success rate or a causal effect.',order='FL FR RL RR',pct='5/50/95',windows={})
    specs=[('pre',st-50,50),('held',b-10,10),('restart',b,50),('late',b+10,50),('tail',b+100,50)]
    def spec(a):
        y=np.fft.rfft(a,axis=1)/a.shape[1]
        p=abs(y)**2
        p[:,1:-1]*=2;p[:,0]=0
        return y,p
    for name,k,n in specs:
        ids=pop[first[pop]>=k[pop]+n]
        if not len(ids):out['windows'][name]=dict(n=0);continue
        t=k[ids,None]*10+np.arange(n*10)
        q=ids[:,None]
        h=n//2
        raw=F[t,q].astype(float)
        modes=raw@M.T
        v=V[t,q].astype(float)
        z,p=spec(modes); f=np.fft.rfftfreq(n*10,d=.002)
        assert f[h]==25 and np.allclose(p.sum((1,2)),np.var(raw,axis=1).sum(1))
        energy=p[:,h,:].sum(1);total=p.sum((1,2))
        div=lambda a,b:np.divide(a,b,out=np.zeros_like(a),where=b>1e-12)
        rates=div(p[:,h],energy[:,None]); j=np.argmax(rates,1)
        m=raw.mean(1);g=raw[:,9::10].mean(1)
        m50=raw.reshape(len(ids),n,10,4).mean(2)
        totalF=raw.sum(2);body=149.17486248+down[t//10,q]
        meanF=(totalF/body).mean(1)
        # Physical force-energy shares use one-second or 200-ms records at 500 Hz.
        # 50 Hz every tenth point is deliberately separated from true 20-ms averaging.
        load=raw>=.1*body[:,:,None]
        dominant=raw.argmax(2)
        zgyro,pg=spec(v[:,:,3:6])
        stride=np.arange(10)
        win=dict(n=len(ids),all_requested=320,peak25=int((p.sum(2).argmax(1)==h).sum()),frac25=stats(div(energy,total)),
           mode_peak_count={s:int((j==a).sum()) for a,s in enumerate(names)},
           mode_share25={s:stats(rates[:,a]) for a,s in enumerate(names)},
           pooled_pct25_by_mode=(100*p[:,h].sum(0)/max(1.e-12,energy.sum())).round(5).tolist(),
           mode_amp25_rms_N={s:stats(np.sqrt(p[:,h,a])) for a,s in enumerate(names)},
           gyro_25Hz_rms_rad_s={s:stats(np.sqrt(pg[:,h,a])) for a,s in enumerate(['x','y','z'])},
           mean_force_over_expected=stats(meanF),body_fz_cv=stats(div(totalF.std(1),totalF.mean(1))),
           contact_count_mean=stats(load.sum(2).mean(1)),no_contact_fraction_at_1N=stats((raw.max(2)<1.).mean(1)),
           direct50_force_mae_N=stats(abs(g-m).mean(1)),sampled_phase_signed_bias_N=[round(float((raw[:,a::10,:]-m[:,None,:]).mean()),4) for a in stride],
           point50_force_error_by_phase_N=[round(float(abs(raw[:,a::10,:].mean(1)-m).mean()),5) for a in stride],
           pair_fraction={})
        for gate in [1.,.1*149.17486248]:
            x=raw>=gate
            diag1=x[:,:,0]&x[:,:,3]; second=x[:,:,1]&x[:,:,2]
            lateral=(x[:,:,0]&x[:,:,2])|(x[:,:,1]&x[:,:,3])
            front=(x[:,:,0]&x[:,:,1])|(x[:,:,2]&x[:,:,3])
            exact=x.sum(2)==2
            win['pair_fraction'][str(round(gate,3))]={r:stats((exact&pair).mean(1)) for r,pair in [('diagonal',diag1|second),('lateral',lateral),('front_rear',front)]}
        if T is not None:
            torque=T[t,q].astype(float);speed=v[:,:,6:]
            P=(torque*speed);absW=np.abs(P).sum(2).mean(1);net=P.sum(2).mean(1)
            a,pa=spec(torque);c,pc=spec(speed)
            co=(a*c.conj()).real.sum(2)
            co[:,1:-1]*=2.
            assert np.allclose(co.sum(1),net)
            win.update(mean_absolute_joint_power_W=stats(absW),net_joint_power_W=stats(net),
               torque25_share=stats(div(pa[:,h].sum(1),pa.sum((1,2)))),speed25_share=stats(div(pc[:,h].sum(1),pc.sum((1,2)))),
               signed_cospectrum25_W=stats(co[:,h]),abs_power_phase_bias_pct=[round(100*float(np.median(div(abs(P[:,a::10,:]).sum(2).mean(1),absW)-1)),3) for a in stride])
        out['windows'][name]=win
    return out
print(json.dumps(first_and_mode(D),allow_nan=False))

