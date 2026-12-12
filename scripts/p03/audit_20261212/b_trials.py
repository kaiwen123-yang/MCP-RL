"""CPU only. Re-score closed E02/08, E09, E11 artifacts from D57."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import hashlib, json, numpy as np
from pathlib import Path
R = Path("/root/autodl-tmp")
def run(rev): return R/("MCP-RL-p03-"+rev)/"work/p03"
def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pct(x):
    return np.percentile(x,[5,50,95]).tolist() if len(x) else []
def share(u):
    y=u.astype(float)-u.astype(float).mean(1,keepdims=True)
    b=(y*((-1.)**np.arange(u.shape[1]))[None,:,None]).mean(1)
    f=(b*b).sum(1)/np.maximum(1.e-15,(y*y).sum(2).mean(1))
    amp=np.sqrt((b*b).mean(1))
    peak=[];band=[];gait=[]
    if len(y):
        freq=np.fft.rfftfreq(u.shape[1],d=.02)
        power=np.square(abs(np.fft.rfft(y,axis=1))).sum(2)
        power[:,1:-1]*=2.
        peak=freq[power[:,1:].argmax(1)+1]
        band=power[:,freq>=10].sum(1)/np.maximum(1e-15,power[:,1:].sum(1))
        gait=power[:,(freq>=1)&(freq<5)].sum(1)/np.maximum(1e-15,power[:,1:].sum(1))
    return dict(n=len(y),above_half=int((f>.5).sum()),above_90pct=int((f>.9).sum()),
                peak_Hz=pct(peak),frac_ge10=pct(band),frac1_to5=pct(gait),
                frac25=pct(f),rms25_rad=pct(amp))
def previous():
    rows={}
    for seed in (7311,7312,7313):
        for arm in ('speed','straight'):
            key=f'{arm}-{seed}'
            d=run('c48eac517843')/'P03-dev-E02'/key if seed<7313 else run('d135489f0bce')/('P03-dev-E08-'+key)
            h=read(d/'assessment.json');p=d/'evaluation/evaluation.npz'
            assert sha(p)==h['artifact_sha256']
            with np.load(p) as z:
                u=z['ctrl']
                assert u.shape==(600,384,12)
                n=list(z['groups']).index('nominal')*64
                ids=np.arange(n,n+64)
                valid=ids[z['first'][ids]==600]
                windows={'entire_1_12s':share(u[50:,valid].transpose(1,0,2))}
                for start in (1,3,6,9):
                    windows['second_'+str(start)]=share(u[50*start:50*(start+1),valid].transpose(1,0,2))
                dx=z['pose'][-1,valid,0]-z['q0'][valid,0]
                rows[key]=dict(artifact=str(p),sha=h['artifact_sha256'],n=64,full=len(valid),dx_m=pct(dx),windows=windows)
    return rows
def stable(z,n):
    return np.lib.stride_tricks.sliding_window_view(z,n,axis=1).all(-1).any(1)
def analyze(d,arm,expected,plate='old'):
    p=d/'commands.npz';assert sha(p)==expected
    with np.load(p) as z:
        x={k:z[k] for k in ['pose','vel','ctrl','request','omega','first','reason','stop','restart','groups','warning']}
    q,v,u=x['pose'],x['vel'],x['ctrl']
    a,b=x['stop'],x['restart']
    f=x['first']
    idx=np.flatnonzero(a>=0)
    assert len(idx)==320
    yaw=np.cumsum(.02*x['omega'],axis=0)
    proj=np.cos(yaw)*v[:,:,0]+np.sin(yaw)*v[:,:,1]
    def per_group(I):
        ii=I[f[I]==600]
        t=f[I]
        h=ii[:,None]
        pre=a[h]-50+np.arange(50)
        post=b[h]+np.arange(50)
        hold=b[h]-11+np.arange(11)
        tt=b[h]+np.arange(75)
        forward=proj[tt,h]
        cmd=x['request'][tt,h]
        before=proj[pre,h].sum(1)>=.5*x['request'][pre,h].sum(1)
        stopped=np.linalg.norm(v[hold,h,:2],axis=2).max(1)<=.05
        speed=stable(forward>=.8*cmd,11)
        advance=proj[post,h].sum(1)>=.5*x['request'][post,h].sum(1)
        criteria=np.stack([before,stopped,speed,advance],1)
        hit=criteria.all(1)
        no_valid=int((t<600).sum())
        counts=dict(before=int(before.sum()),settled=int(stopped.sum()),speed=int(speed.sum()),advance=int(advance.sum()),
                    strict=int(hit.sum()),failed_stopping_only=int((before&speed&advance&~stopped).sum()),
                    failed_speed_only=int((before&stopped&advance&~speed).sum()),
                    two_or_more=int((criteria.sum(1)<=2).sum()),not_full=no_valid)
        assert int(hit.sum()+(~hit).sum()+no_valid)==len(I)
        timing=dict(before_stop=int((t<a[I]).sum()),in_stop=int(((t>=a[I])&(t<b[I])).sum()),after_release=int(((t>=b[I])&(t<600)).sum()))
        assert sum(timing.values())==no_valid
        # first[j] is the index of the decision that first failed. +1 for the measured endpoint.
        failed=I[t<600]
        duration=.02*(f[failed]+1-b[failed])
        if len(failed):
            timing.update(first_failure_s_from_release_min_med_max=np.percentile(duration,[0,50,100]).tolist(),
                        fall=int(((x['reason'][failed]&1)!=0).sum()),bad_joint=int(((x['reason'][failed]&2)!=0).sum()))
        score=dict(scheduled=len(I),full=len(ii),counts=counts,timing=timing,
                  late=share(u[b[h]+10+np.arange(50),h]),warn_valid=int(((x['warning'][:,I]!=0)&(np.arange(600)[:,None]<=t)).sum()))
        if len(ii):
            signal=np.linalg.norm(v[hold,h,3:6],axis=2)
            score['max_omega_stop_rad_s']=pct(signal.max(1))
            score['strict_with_stop_omega035']=int((hit&(signal.max(1)<=.35)).sum())
            score['bounded_speed_on_strict']=int((hit&stable((forward>=.8*cmd)&(forward<=1.2*cmd),11)).sum())
        return score
    info=dict(method=arm,source=str(p),sha=expected,panel=plate,stop=per_group(idx),full_384=int((f==600).sum()))
    if plate=='old':
        info['by_group']={str(x['groups'][i]):per_group(np.arange(i*32,i*32+32)) for i in range(2,12)}
        ids=np.arange(352,384)
        assert list(x['groups'])[-1]=='unseen_combo_right' and np.all(x['omega'][b[ids]+144,ids]==.38) and np.all(x['omega'][b[ids]+145,ids]==0)
        upright=1.-2*(q[:,:,4]**2+q[:,:,5]**2)
        roll=np.rad2deg(np.arccos(np.clip(upright,-1,1)))
        observations={}
        for off in (0,10,49,74,99,119,139,144,149,154,159,164):
            k=ids[f[ids]>=b[ids]+off]
            if not len(k):continue
            t=b[k]+off
            observations[str(off+1)]=dict(n=len(k),tilt_deg=pct(roll[t,k]),height_m=pct(q[t,k,2]),
                 gyro_yaw_rad_s=pct(v[t,k,5]),omega_cmd_rad_s=pct(x['omega'][t,k]),
                 over15=int((roll[t,k]>15).sum()),over20=int((roll[t,k]>20).sum()),over25=int((roll[t,k]>25).sum()))
        info['right_combo_from_release']=observations
        # Local success independent of eventual completion. Never include scores from a reset.
        ok=ids[f[ids]>=b[ids]+75]
        h=ok[:,None];pre=a[h]-50+np.arange(50);post=b[h]+np.arange(50);hold=b[h]-11+np.arange(11)
        tt=b[h]+np.arange(75)
        before=proj[pre,h].sum(1)>=.5*x['request'][pre,h].sum(1)
        stopped=np.linalg.norm(v[hold,h,:2],axis=2).max(1)<=.05
        speed=stable(proj[tt,h]>=.8*x['request'][tt,h],11)
        advance=proj[post,h].sum(1)>=.5*x['request'][post,h].sum(1)
        info['right_combo_local']=dict(scheduled=32,no_failure_at_1p5s=len(ok),before=int(before.sum()),settled=int(stopped.sum()),
             speed=int(speed.sum()),advance=int(advance.sum()),all4=int((before&stopped&speed&advance).sum()),
             speed_and_advance=int((speed&advance).sum()))
    return info
def trials():
    out={}
    for arm in ('track','recover'):
        for epoch in (128,512):
            key=f'{arm}-7321-{epoch}';d=run('339f26553b45')/('P03-dev-E09eval-'+key)
            digest=read(d/'summary.json')['panels']['commands']['artifact_sha256']
            r=analyze(d,key,digest)
            official=read(run('9451a26fe8b9')/('P03-dev-E09post-'+key)/'summary.json')['total']['counts']
            assert r['stop']['counts']['strict']==official['joint']
            out[key]=r
    for arm in ('prior','identity','delay10','mean2','slew','mean3','delay20'):
        src=run('3c5740188636')/('P03-dev-E11score-'+arm)
        score=read(src/'summary.json')
        assert sha(src/'e11_signal_cases.npz')==score['derived']['e11_signal_cases.npz']
        d=run('183e8ac336c0')/'P03-dev-E09-bandwidth-7321-512' if arm=='prior' else run('e1743a5548f0')/f'P03-dev-E11-{arm}-7321-512'
        h=read(d/'summary.json')
        r=analyze(d,arm,h['files']['commands.npz'] if arm=='prior' else h['metrics']['artifact_sha256'],'instrumented')
        with np.load(src/'e11_signal_cases.npz') as z:
            assert int(z['joint'].sum())==r['stop']['counts']['strict']
            r['dense_stop_joint']=int(z['dense_joint'].sum())
            r['dense_stop_only']=int(z['dense_settled'].sum())
            r['failed_ids_if_10_or_fewer']=z['world'][~z['joint']].tolist() if (~z['joint']).sum()<=10 else None
        out[arm]=r
    return out
print(json.dumps(dict(early=previous(),current=trials(),quantiles=[5,50,95],updates=0,physics_steps=0),allow_nan=False))
