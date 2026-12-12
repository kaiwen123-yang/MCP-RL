"""Projection and support checks from closed native samples, no simulation or writes."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import hashlib, json, numpy as np,sys
from pathlib import Path
R = Path("/root/autodl-tmp")
def run(rev):return R/("MCP-RL-p03-"+rev)/"work/p03"
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
def pct(x):return np.percentile(x,[5,50,95]).tolist() if len(x) else []
def span(mask):
    # Longest run from first to last positive point, not count times dt.
    ticks=np.arange(mask.shape[1])[None,:,None]+1
    out=np.max(ticks-np.maximum.accumulate(np.where(mask,0,ticks),axis=1),axis=1)
    return np.maximum(0,2*(out-1))
def has(mask,n=101):
    z=span(mask[:,:,None])[:,0]
    return z>=(n-1)*2
S='3c5740188636'
sys.path.insert(0,str(run(S).parents[1]/'scripts/p03'))
import e11_work
def forward(q,v):
    points,vt=e11_work.sphere(q.reshape(-1,19),v.reshape(-1,18))
    return points.reshape(*q.shape[:2],4,3),vt.reshape(*v.shape[:2],4,2)
def summarize(arm):
    folder=run('e1743a5548f0')/('P03-dev-E11-'+arm+'-7321-512') if arm!='prior' else run('183e8ac336c0')/'P03-dev-E09-bandwidth-7321-512'
    info=read(folder/'summary.json')
    cmds=folder/'commands.npz';dense=folder/'native500.npz'
    h=info['files'] if arm=='prior' else {'commands.npz':info['metrics']['artifact_sha256'],'native500.npz':info['native_sha']}
    assert sha(cmds)==h['commands.npz'] and sha(dense)==h['native500.npz']
    with np.load(cmds) as z:
        x={k:z[k] for k in ('omega','request','first','stop','restart','vel','pose','down_N')}
    with np.load(dense) as z:
        q,v,f=[z[k] for k in ('qpos','qvel','fz')]
    assert np.array_equal(v[9::10],x['vel']) and np.array_equal(q[9::10],x['pose'])
    full=(x['first']==600)&(x['stop']>=0)
    assert len(np.flatnonzero(x['stop']>=0))==320
    i=np.flatnonzero(full);I=i[:,None]
    b=x['restart'][i];a=x['stop'][i];n=len(i)
    heading=np.cumsum(x['omega']*.02,axis=0)
    def interval(first,steps):
        tick=first[:,None]*10+np.arange(steps)
        j=tick//10
        return tick,heading[j,I],x['request'][j,I]
    def progress(yaw,tick):
        c=np.cos(yaw);s=np.sin(yaw)
        dp=q[tick,I,:2].astype(float)-q[tick-1,I,:2].astype(float)
        return np.sum(c*dp[:,:,0]+s*dp[:,:,1],axis=1)
    t,y,r=interval(a-50,500)
    pre=progress(y,t)>=.5*r.sum(1)*.002
    t,y,r=interval(b,750)
    post=progress(y[:,:500],t[:,:500])>=.5*r[:,:500].sum(1)*.002
    held=(np.linalg.norm(v[b[:,None]*10-101+np.arange(101),I,:2],axis=2).max(1)<=.05)
    forward_speed=np.cos(y)*v[t,I,0]+np.sin(y)*v[t,I,1]
    lateral_speed=-np.sin(y)*v[t,I,0]+np.cos(y)*v[t,I,1]
    speed_ok=forward_speed>=.8*r
    all5=pre&post&held
    speed_checks={}
    for method,mask in [('lower',speed_ok),('both',speed_ok&(forward_speed<=1.2*r)),
                         ('both_lateral',speed_ok&(forward_speed<=1.2*r)&(abs(lateral_speed)<=.05))]:
        speed_checks[method]=dict(sample_500Hz=int((all5&has(mask)).sum()),
             per_phase50Hz=[int((all5&has(mask[:,k::10],11)).sum()) for k in range(10)])
    t,y,r=interval(b+10,500)
    times=np.concatenate([t[:,:1]-1,t],1)
    pose=q[times,I].astype(float)
    vel=v[times,I].astype(float)
    force=f[times,I].astype(float)
    positions,vt=forward(pose,vel)
    hgt=positions[:,1:,:,2]*1000-22.
    dv=np.diff(positions[:,:,:,:2],axis=1)
    ud=np.stack((np.cos(y),np.sin(y)),axis=2)
    dx=(dv*ud[:,:,None]).sum(3)
    forward_m=progress(y,t)
    vtproj=(vt[:,1:]*ud[:,:,None]).sum(3)
    weight=149.17486248
    F=force[:,1:,:]
    target=weight+x['down_N'][t//10,I]
    two=(F>=.1*weight)
    common=dict(steps_500Hz=500,legs=['FL','FR','RL','RR'],worlds=n,total_feet=n*4,
                mean_impulse_relative_to_weight_plus_load=pct(F.sum((1,2))/target.sum(1)),
                mean_force_N_by_foot=F.mean((0,1)).tolist(),progress_m=pct(forward_m),
                no_foot_gt5mm=int((hgt.max((1,2))<=5).sum()),
                no_foot_gt10mm=int((hgt.max((1,2))<=10).sum()),
                max_height_mm=pct(hgt.max((1,2))),max_height_per_foot_mm=np.percentile(hgt.max(1),[5,50,95],axis=0).tolist(),
                whole_body_below1N_frac=pct((F.max(2)<1).mean(1)),
                no_10pct_support_frac=pct((two.sum(2)==0).mean(1)),
                one_10pct_support_frac=pct((two.sum(2)==1).mean(1)),
                steps_0_to_4_feet=np.bincount(two.sum(2).ravel(),minlength=5).tolist(),
                min_fz=float(F.min()),foot_delta_sum_mean_m=pct(dx.sum(1).mean(1)),
                max_abs_foot_average_minus_trunk_m=float(np.abs(dx.sum(1).mean(1)-forward_m).max()),
                mean_10pct_travel_mm_4feet=pct(2*(np.linalg.norm(vt[:,1:],axis=3)*two).sum((1,2))),
                signed_material_displacement_mm_perFoot=pct(2*(vtproj*two).sum(1).mean(1)))
    robust={}
    for label,C in [('low1',F<1),('loaded1',F>=1),('loaded05',F>=.05*weight),('loaded10',F>=.1*weight),('loaded20',F>=.2*weight),
                    ('low1_gt1mm',(F<1)&(hgt>1)),('low1_gt5mm',(F<1)&(hgt>5)),('low1_gt10mm',(F<1)&(hgt>10))]:
        longest=span(C)
        contiguous=C[:,:-1]&C[:,1:]
        mean_window=np.where(C,dx,0).sum(1).mean(1)
        total=dx.sum(1).mean(1)
        valid=total>.001
        row=dict(longest_ms=pct(longest),median_max_per_foot_ms=np.median(longest,axis=0).tolist(),
                 feet_ge_10_20_40_60ms=[int((longest>=k).sum()) for k in (10,20,40,60)],
                 any_foot_ge40ms=int((longest>=40).any(1).sum()),all_feet_ge40ms=int((longest>=40).all(1).sum()),
                 fraction_of_samples=float(C.mean()),forward_foot_center_mm_by_end=pct(1000*mean_window),
                 net_positive_episodes=int(valid.sum()),
                 share_of_signed_foot_translation_end=pct(mean_window[valid]/total[valid]),
                 share_of_signed_foot_translation_both=pct((dx[:,1:]*contiguous).sum(1).mean(1)[valid]/total[valid]),
                 forward_foot_center_mm_both_ends=pct(1000*(dx[:,1:]*contiguous).sum(1).mean(1)),
                 forward_foot_center_mm_by_start=pct(1000*(dx[:,1:]*C[:,:-1]).sum(1).mean(1)))
        if label.startswith('loaded'):
            dg=span(np.stack([C[:,:,0]&C[:,:,3],C[:,:,1]&C[:,:,2]],axis=2))
            row['longest_diagonal_ms']=pct(dg)
            row['any_diagonal_40ms']=int((dg>=40).any(1).sum())
            row['both_diagonals_by_duration_4_10_20_40ms']=[int((dg>=k).all(1).sum()) for k in (4,10,20,40)]
        robust[label]=row
    # Transfer demand judged from commanded speed, independent of body speed.
    return dict(checkpoint=info['checkpoint'],source=str(folder),hashes=h,total_scheduled=320,full=n,
                entry_by_position=int(pre.sum()),restart_by_position=int(post.sum()),settled_500Hz=int(held.sum()),
                all_three=int(all5.sum()),recovery=speed_checks,late=common,criteria=robust)
result=dict(quantiles=[5,50,95],physics_steps=0,updates=0,sphere_sha=sha(Path(e11_work.__file__)),
            arms={name:summarize(name) for name in ('identity','prior','delay10')})
print(json.dumps(result,allow_nan=False))
