"""Locked E12 endpoints with fresh matched controls and a separate +4 s follow-up."""
import zipfile
import numpy as np
from p08.rigid_control import N,STEPS


def archive(out,t,data,prior):
    """Save each prefix just once. Zeroed padding is never used by score()."""
    path=out/'traces.npz'
    meta=dict(**data,**{'prior_'+k:v for k,v in prior.items()})
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,x in list(meta.items())+list(t.items()):
            dense=k in ('qpos','qvel','wrench','warning','torque')
            if dense or k in ('raw','adjusted','ctrl','intervention_rad'):
                saved=np.empty_like(x)
                for j in range(0,len(x),100):
                    saved[j:j+100]=x[j:j+100]
                for i in range(N):
                    stride=10 if dense else 1
                    if i>=64:
                        saved[:stride*data['fork'][i],i]=0
                    saved[stride*(t['first'][i]+1):,i]=0
            else:
                saved=x
            with z.open(k+'.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array(stream,saved,allow_pickle=False)
            del saved
    with np.load(path) as z:
        if not (np.array_equal(z['first'],t['first']) and np.array_equal(z['fork'],data['fork'])):
            raise ValueError('trace metadata readback')


def mechanics(t,i,a,b,done,model,d):
    """MuJoCo kinematics only at saved endpoints. No dynamics advancement."""
    from p02x.gpu import mj
    intervals=range(10*b-101,10*b) if b-a==20 else range(10*b+800,10*b+1000)
    if done*10<intervals.stop:
        return {}
    q=t['qpos'][intervals,i]
    v=t['qvel'][intervals,i]
    state=np.empty((len(q),9))
    for j in range(len(q)):
        d.qpos[:]=q[j]
        d.qvel[:]=v[j]
        mj.mj_normalizeQuat(model,d.qpos)
        mj.mj_kinematics(model,d)
        mj.mj_comPos(model,d)
        mj.mj_comVel(model,d)
        mj.mj_subtreeVel(model,d)
        state[j]=np.r_[d.subtree_com[1],d.subtree_linvel[1],d.subtree_angmom[1]]
    w,x,y,z=q[:,3:7].T
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    f=t['wrench'][intervals,i].astype(float)
    # Columns 3..5 are the SUM of point times vertical force at each foot.
    # Report fore-aft pressure location about COM, not the full contact moment.
    fp=f[:,:2,2].sum(1)
    total=f[:,:,2].sum()
    com=state[:,:3]
    fore=f[:,:2,3:6].sum(1)-com*fp[:,None]
    arm=fore[:,0]*np.cos(yaw)+fore[:,1]*np.sin(yaw)
    moments=f[:,:,6:9].sum(1)-np.cross(com,f[:,:,:3].sum(1))
    return dict(window_com_peak_mps=float(np.linalg.norm(state[:,3:5],axis=1).max()),
        window_front_share=float(fp.sum()/total) if total>0 else None,
        window_front_arm_mm=float(1000*arm.sum()/fp.sum()) if fp.sum()>0 else None,
        window_peak_L=float(np.linalg.norm(state[:,6:],axis=1).max()),
        window_contact_angular_impulse_Nms=(.002*moments.sum(0)).tolist())


def endpoint(q):
    return float(np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))))


def score(out,plan,t,data,prior):
    from p02x.gpu import XML,mj
    from p03.e11_signal import panel_metrics
    from p03.e11_work import sphere
    from p04.e12_score import exchanges
    from p07.common import put,check
    model=mj.MjModel.from_xml_path(str(XML))
    d=mj.MjData(model)
    check(model.body('trunk').id==1 and model.nv==18,'centre of mass model')
    end=t['first']
    full=end>=600
    warning=t['warning'].reshape(STEPS,10,N)[:,9]
    sample=dict(first=np.minimum(end,600),reason=np.where(full,0,t['reason']),
                stop=data['stop'],restart=data['restart'],request=data['request'][:600],
                omega=data['omega'][:600],vel=t['qvel'][9:6000:10],pose=t['qpos'][9:6000:10],
                warning=warning[:600])
    _,e=panel_metrics(sample,np.arange(N),full,t['qvel'][:6000])
    angle=np.cumsum(.02*sample['omega'],axis=0)
    axis=np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    fz=t['wrench'][:,:,:,2]
    rows=[]
    for i in range(N):
        a,b,k=[int(data[lab][i]) for lab in ('stop','restart','fork')]
        j=int(end[i])
        n=min(j+1,600)
        u=min(j+1,STEPS)
        q=t['qpos'][:10*n,i]
        v=t['qvel'][:10*n,i]
        if not (np.isfinite(q).all() and np.isfinite(v).all()):
            raise ValueError('nonfinite motion in recorded trajectory')
        speed=np.linalg.norm(v[10*b-101:10*b,:2],axis=1) if n>=b else None
        f=fz[:10*n,i]
        displacement=np.diff(q[9::10,:2].astype(float),axis=0,prepend=t['q0'][None,i,:2])
        forward=(displacement*axis[:n,i]).sum(1)
        pre=float(forward[a-50:a].sum()) if j>=a else None
        post=float(forward[b:b+50].sum()) if j>=b+50 else None
        position=bool(full[i] and pre>=.01*data['request'][a-50:a,i].sum()
                      and post>=.01*data['request'][b:b+50,i].sum())
        swaps=exchanges(f[10*b:10*b+500].astype(float))[0] if j>=b+50 else -1
        strict=bool(e['dense_joint'][i] and position and swaps>0)
        change=np.flatnonzero(t['intervention_rad'][k:u,i]>1e-7)
        if j>=b+50:
            sl=slice(10*b,10*b+500)
            _,vt=sphere(q[sl].astype(float),v[sl].astype(float))
            slip=float(2*(np.linalg.norm(vt,axis=2)*(f[sl]>=14.917486248)).sum())
            work=float(.002*np.abs(t['torque'][sl,i].astype(float)*v[sl,6:]).sum())
        else:
            slip=work=None
        arm=plan['arms'][i//64]
        mech=mechanics(t,i,a,b,j,model,d)
        rows.append(dict(arm=arm,world=int(data['world'][i]),fork_tick=k,entered=j>=k,
            strict=strict,full12=bool(full[i]),fall12=bool(j<600 and int(t['reason'][i])&1),
            first_termination_s=.02*(j+1) if j<STEPS else None,reason=int(t['reason'][i]),
            full16=j==STEPS,fall_extension=bool(600<=j<STEPS and int(t['reason'][i])&1),
            end12_deg=endpoint(q[-1]) if full[i] else None,
            end16_deg=endpoint(t['qpos'][-1,i]) if j==STEPS else None,
            before=bool(e['before'][i]),settled=bool(e['dense_settled'][i]),
            recovery_speed=bool(e['speed'][i]),recovery_progress=bool(e['progress'][i]),
            position=position,pre_m=pre,post_m=post,post_1s_swaps=int(swaps),
            post_1s_abs_work_J=work,post_1s_loaded_slip_mm=slip,
            peak_mps=float(speed.max()) if speed is not None else None,
            over_samples=int((speed>.05).sum()) if speed is not None else None,
            changed_ticks=len(change),first_changed_ms=int(change[0])*20 if len(change) else None,
            max_delta_rad=float(t['intervention_rad'][k:u,i].max(initial=0)),
            warning_ticks=int((warning[:u,i]!=0).sum()),**mech))
    baseline=rows[:64]
    duplicate=rows[-64:]
    disagree=[]
    comparable=[]
    for i,(x,y) in enumerate(zip(baseline,duplicate)):
        x['prior_strict']=bool(prior['exchange_joint'][i])
        x['prior_fall']=bool(prior['fall'][i])
        same=all(x[k]==y[k] for k in ('strict','fall12','full12'))
        disagree.append(not same)
        k=int(data['fork'][i])
        stop=min(int(end[i]),int(end[320+i]),k+5)
        error=None
        if stop==k+5:
            sl=slice(10*k,10*stop)
            error=float(np.max(np.abs(t['qpos'][sl,i,:3]-t['qpos'][sl,320+i,:3])))
        x['replica_xyz_100ms_max_m']=error
        comparable.append(same and x['entered'] and error is not None and error<=.001)
    counts={}
    for j,name in enumerate(plan['arms']):
        batch=rows[64*j:64*(j+1)]
        counts[name]={key:sum(int(r[key]) for r in batch)
             for key in ['entered','full12','strict','fall12','settled','full16','fall_extension']}
        counts[name].update(changed=sum(r['changed_ticks']>0 for r in batch),
             saved=sum(r['strict'] and not z['strict'] for r,z in zip(batch,baseline)),
             harmed=sum(z['strict'] and not r['strict'] for r,z in zip(batch,baseline)),
             saved_clean=sum(c and r['strict'] and not z['strict'] for c,r,z in zip(comparable,batch,baseline)),
             harmed_clean=sum(c and z['strict'] and not r['strict'] for c,r,z in zip(comparable,batch,baseline)))
    # Exploratory noise gate, not a significance test. Keep every block, even a failed gate.
    gate=sum(disagree)<=3 and sum(comparable)>=61
    put(out/'cases.json',dict(plan=plan,rows=rows,comparable=comparable,replica_disagrees=disagree))
    return dict(counts=counts,replica_gate=gate,replica_disagreements=sum(disagree),
        valid_pairs=sum(comparable),prior_strict_disagreements=sum(x['prior_strict']!=x['strict'] for x in baseline),
        prior_fall_disagreements=sum(x['prior_fall']!=x['fall12'] for x in baseline),
        note='Keep every treatment in the denominator. Failed replica gate = descriptive only. No significance or efficacy claim.')
