"""Separate measured impulses from the earlier estimated excess used online."""
import numpy as np
from p04.native_review import read,check,sha,packet
from p06j.impact import metrics as old
from .law import gains
def profile(f):
    q=old.profile(f)
    r=read(f/'result.json');a,b=r['window'];n=10*(b-a)
    bw=9.81*read(f.parent/'parent.json')['mass']
    with np.load(f/'signals.npz') as z:y=z['raw_fz'][n:]
    act,=packet(f,'actuation-*.npz',['signal'])
    if not len(y):return q
    power=act[n:,1:13].astype(float)*act[n:,13:25]
    q.update(impulse_Ns=float(y.sum()*.0002),excess_BW_Ns=float(np.maximum(y-bw,0).sum()*.0002),
        post_absolute_J=float(np.abs(power).sum()*.0002),post_positive_J=float(np.maximum(power,0).sum()*.0002),
        post_negative_J=float(np.minimum(power,0).sum()*.0002),post_work_per_m=None if not r['completed'] or r.get('directed_progress_m',0)<=0 else
            float(np.abs(power).sum()*.0002/r['directed_progress_m']))
    for k in (4,20,60):
        width=k*5
        q['max_%dms_Ns'%k]=max((float(np.convolve(row,np.ones(width),'valid').max()*.0002) for row in y.T),default=None) if len(y)>=width else None
    q['fourth_ok']=bool(q['fourth'] and q['fourth']['confirmed_ms'] is not None)
    return q

def confirm(f):
    r=read(f/'result.json');a,b=r['window']
    if not r['completed']:return dict(full=False,reason=r.get('stop'))
    check(sha(f/'adaptive.npz')==r['adaptive']['evidence'],'adaptation digest')
    with np.load(f/'adaptive.npz') as z:proof=z['proof'];caps=z['caps'];decel=z['decel'];g=z['ground']
    with np.load(f/'feedback.npz') as z:mid=z['median'];width=z['hi']-z['lo']
    with np.load(f/'j6-clock.npz') as z:prob=z['diagonal_p40']
    with np.load(f/'trajectory.npz') as z:state=z['control']
    with np.load(f/'transfer.npz') as z:sent=z['rows']
    with np.load(f/'impact.npz') as z:impact=z['edits']
    weight=read(f.parent/'parent.json')['mass']*9.81
    check(len(g)==len(state) and np.array_equal(g[:,1:5],state[:,106:110]),'live terrain flags')
    check(np.array_equal(g[:,0],a+np.arange(len(g))),'terrain clock')
    enter=leave=-1000000
    for j,row in enumerate(g):
        if j and j+a>=b:
            if (row[1:5]>g[j-1,1:5]).any():enter=j+a
            if (row[1:5]<g[j-1,1:5]).any():leave=j+a
        check(row[5]==leave and row[6]==enter,'transition identity')
    budget_changes=lf_changes=0
    for row in proof:
        tick,kind,diag,ex,en=map(int,row[:5]);j=tick-a
        pair=[0,3] if diag==0 else [1,2]
        check(tick>=b and ex==int(0<=tick-g[j,5]<400) and en==int(0<=tick-g[j,6]<400),'live event clock')
        check(np.allclose(row[5:8],[mid[j,pair].sum()/weight,width[j,pair].mean()/weight,prob[j,diag,0]],rtol=0,atol=1e-6),'model input binding')
        check(np.array_equal(row[8:11],g[j,7:10]) and min(row[8:11])>=-1.e-9,'cost inputs')
        x=gains(r['arm'],ex,en,*row[5:11]);check(np.allclose(x,row[11:14],atol=1.e-12,rtol=0),'gain replay')
        if r['arm'] in ('continuous','transition','early'):
            if not np.allclose(x,gains(r['arm'],ex,en,*row[5:8],0.,0.,0.),rtol=0,atol=1.e-9):budget_changes+=1
            if not np.allclose(x,gains(r['arm'],ex,en,.1,.4,.0,*row[8:11]),rtol=0,atol=1.e-9):lf_changes+=1
    for tick,old_delta,limit in caps:
        z=sent[sent[:,0]==tick]
        check(len(z)==1 and 0<limit<abs(old_delta) and abs(abs(z[0,10])-limit)<1.e-10,'actual transfer limit')
    idx=decel[np.any(decel[:,11:14]!=0,axis=1)]
    check(len(idx)==len(impact) and np.array_equal(idx[:,:2],impact[:,:2]) and
          np.array_equal(idx[:,11:14],impact[:,11:14]),'swing attenuation path')
    return dict(full=True,decisions=len(proof),load_changes=len(caps),braking=len(idx),
                max_load_N=float(abs(caps[:,2]).max(initial=0)),sensitive_to_cost=budget_changes,
                sensitive_to_lf=lf_changes,first_impact_tick=r['impact']['first_tick'],
                peak_work_60ms_J=float(g[:,7].max()),peak_slip_60ms_m=float(g[:,8].max()),
                peak_predicted_excess_60ms_Ns=float(g[:,9].max()))

def contrast(base,trial,ref,row):
    out=old.contrast(base,trial,ref,row)
    if not out['common_valid']:return out
    for field in ('impulse_Ns','excess_BW_Ns','max_4ms_Ns','max_20ms_Ns','max_60ms_Ns',
                  'post_absolute_J','post_positive_J','post_negative_J','post_work_per_m'):
        if ref.get(field) is not None and row.get(field) is not None:out['delta_'+field]=row[field]-ref[field]
    out['matches_base']=bool(out['cmd_after_onset_ms'] is None)
    out['joint_nonworse']=bool(ref['success'] and row['success'] and row.get('fourth_ok') and
        all(out['delta_'+k]<=0 for k in ('peak_N','slip_m','work_J','max_4ms_Ns','max_20ms_Ns')))
    return out
