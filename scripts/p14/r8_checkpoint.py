"""Read-only salvage of unsealed partial programs. No credit for unobserved timings."""
from .common import *
from . import j8_plant as plant,w4
import numpy as np
import os,hashlib

def save_npz(f,**kw):
    tmp=f.with_suffix('.saving.npz')
    np.savez_compressed(tmp,**kw)
    os.replace(tmp,f)

def logged(f,ref,d):
    # 100ms tracking boundaries coincide with the 10ms saved grid. Other
    # diagnostics cannot be recovered at substep precision and stay labelled.
    with np.load(f,allow_pickle=False)as z:
        state,ctrl,c,events,loads,clock,lifts,bd,patch,est=[z[n] for n in
            ('state','command','checks','events','loads','clock','lifts','boundary','patch','estimate')]
        check(int(z['stride'])==5 and np.array_equal(z['ref'],ref[::5]),'reference')
    n=len(ctrl);bw=149.17486248
    check(0<n<=len(ref)and len(state)==(n+4)//5 and all(np.isfinite(a).all() for a in
           [state,ctrl,c,events,loads,lifts,clock,bd,patch,est]),'incomplete stream')
    full=n==len(ref)and c[:,15].sum()==10*n
    target=float(ref[:,0].sum()*.002);cmd=ref[:n]
    direction=np.c_[np.cos(cmd[:,1]),np.sin(cmd[:,1])]
    tar=direction*cmd[:,0,None]
    end=((n-1)//50)*50
    win=tar[:end].reshape(-1,50,2).mean(1)
    vel=np.diff(state[:end//5+1:10,:2],axis=0)*10
    j=32 if end>1600 else 0
    rmse=float(np.mean(np.sum((vel[j:]-win[j:])**2,axis=1))**.5)if end else 9.
    rate=float((vel[j:]*win[j:]).sum()/(win[j:]**2).sum()) if end else 0.
    # Rebuild geometry bounds at every recorded controller sample.
    if n>1:
        ds=(np.diff(state[:,:2],axis=0)*direction[5::5]).sum(1)
        crossref=state[0,:2]+np.cumsum(.002*tar,axis=0)[::5]
        cross=float(np.abs(((state[:,:2]-crossref)*np.c_[-direction[::5,1],direction[::5,0]]).sum(1)).max())
        progress=float(ds.sum())
        final=float(ds[-200:].sum()/(cmd[-1000:,0].sum()*.002))
    else:cross=progress=final=0.
    ix=events[:,1]==1
    check(len(lifts)==ix.sum()and np.array_equal(lifts[:,0],np.flatnonzero(ix)),'lift log')
    ready=bool(len(lifts) and (c[ix,14]==3).all())
    success=bool(full and ready and .90<=rate<=1.1 and cross<=.25 and progress>=.9*target and final>=.50)
    # Do not infer a borderline outcome from decimated position samples.
    if full and ready and .90<=rate<=1.1:
        check(abs(cross-.25)>.005 and abs(progress-.90*target)>.020 and abs(final-.50)>.04,
              'position margin requires full reconstruction')
    bad=int((lifts[:,7]==0).sum())
    ok=success and not bad and rmse<=.1*d['speed']
    v=dict(parent=d['parent'],speed=d['speed'],recovered_from=sha(f),ticks=n,steps=int(c[:,15].sum()),
           success=success,qualified=bool(ok),completed=bool(full),slip_m=float(c[:,5].astype(float).sum()),
           work_J=float(c[:,6].astype(float).sum()),projection_fraction=float((events[:,0]>0).mean()),
           rmse=rmse,progress_m=progress,target_m=target,unverified_lifts=bad,
           numerical_ok=bool(bd[-1,[4,8]].max()<=1e-5),stop=None if full else 'interrupted_record_terminal',
           event=int(clock[-1,2]),decision=int(clock[-1,3]),consumed=int(clock[-1,4]),
           watch=int(clock[-1,0]),ctrl_hash=plant.core.hash_array(ctrl),first_unloading=-1,
           saved_grid_ms=10,diagnostic_precision='stored; original missing high-rate channels not imputed')
    t=v['event'];b=v['decision']
    later=lifts[lifts[:,0]>=b] if b>=0 else lifts[:0]
    if len(later):v['first_unloading']=int(later[0,0])
    v['utility']=float(v['qualified']*(1.-.5*w4.score(v)))
    v['recorded_tick_ok']=bool(t>=0 and b>=0 and v['consumed']>=0 and max(c[t,4],c[b,4])<=2000.)
    v['bad_after_four']=int((later[4:,7]==0).sum())
    return v,ctrl,(lifts,c,state,patch)

def prefix(d,r,world,start,rule,env,source,ctrl,lift):
    # Only reconstruct missing event channels through the fourth exchange.
    # No choice, timing or reward from a replay replaces the stored outcome.
    b=source['decision'];seq=lift[lift[:,0]>=b]
    check(b>=0,'missing decision')
    n=min(len(ctrl),int(seq[3,0])+2 if len(seq)>=4 else len(ctrl))
    delta=float(r[:,0]@np.cos(r[:,1]))/float(r[:n,0]@np.cos(r[:n,1]))
    m=dict(d,frac=d['frac']*delta)
    a,arrays,x,c,y=plant.run(env,start,m,world,r[:n],{},rule)
    z,e=arrays[:2]
    check(a['consumed']==source['consumed']and np.array_equal(z[:,37:49],ctrl[:len(z)])
          and len(z)==n and a['first_action']==rule[2],'prefix parity')
    return x,c,y,n

def cache_field(out,record):
    put(out/'sealed-field.json',record)

def replay_label(path,i,h,j,source):
    """Prefer original trace for both input and horizons. Only use measured labels."""
    from .j8_learn import target_tail
    d,worlds,r=plant.mission(i)
    rule=list(plant.configs('tree').values())[j][0]
    obs,ctrl,(lift,c,state,patch)=logged(path,r,d)
    meta=path.parent/'trace.npz'
    if meta.exists():
        with np.load(meta)as f:
            check(f['arms'][j]==path.stem,'arm identity')
            x=f['events'][j];v=f['midpoint'][j];y=f['y'][j]
        check(x[0,250]==plant.core.PRE[rule[1]] and (obs['consumed']<0 or x[0,254]==rule[2]),'recorded intervention')
        obs['prefix_ticks']=0
    else:
        x0,v0,y,n=prefix(d,r,worlds[h],source,rule,plant.w2.sim.environment(plant.LIB),obs,ctrl,lift)
        x=np.zeros((plant.SLOTS,272));v=np.zeros((plant.SLOTS,6,6))
        x[0]=x0[0];v[0]=v0[0];obs['prefix_ticks']=n
        y[3:]=target_tail(lift,obs['decision'],c,state[:,19:21],r[::5],not obs['completed'],patch[:,21])
    obs.update(variant=path.stem,saved_as=path.stem,trajectory_sha256=obs['recovered_from'],
        source_path=str(path.relative_to(BASE)),field=h,event_index=j,
        policy_time_ok=bool(meta.exists()and obs['recorded_tick_ok']and not x[0,270:272].any()))
    return obs,x,v,y
