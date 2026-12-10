"""Read the 16 completed A quick/timed trajectories. No rollout, controller or solve.

python -m w63.repair.work_events
Only existing D57 measurements and compact receipts are needed.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[3]
P=ROOT.parent
OLD=P/'MCP-RL-w63/work/w63/jobs'
NEW=P/'MCP-RL-w63-auto-runtime/work/w63/jobs'
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next'
MODEL=P/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
LEG=['FL','FR','RL','RR']
JOINT=[leg+'_'+j for leg in LEG for j in ['hip','thigh','calf']]
HZ=5000
STAGES=['start_to_out_070','out_070_to_11s','11s_to_in_070','in_070_to_first_stable','after_first_stable']
ORDER=['quick_loaded','quick_fresh','timed_loaded','timed_fresh']


def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s) for s in p.read_bytes().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,o):
    p.write_text(json.dumps(o,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')


def first(mask):
    if mask.ndim>1:mask=mask.any(axis=tuple(range(1,mask.ndim)))
    m=np.flatnonzero(mask)
    return int(m[0]) if m.size else None


def crossing(ctrl,home):
    delta=ctrl[:,1:3]-home
    k=np.arange(len(ctrl))
    out=first(delta[:,0]>=.70)
    inward=first((k>=5500)&(delta[:,0]<=.70))
    ok=((k>=inward)&(np.linalg.norm(delta,axis=1)<=.12)&
        (np.linalg.norm(ctrl[:,20:23],axis=1)<.10)&(np.linalg.norm(ctrl[:,23:26],axis=1)<.35))
    start=first(np.convolve(ok.astype(int),np.ones(51,int),'valid')==51)
    end=start+50
    assert out<5500<inward<end<12000
    return np.array([0,out,5500,inward,end,12000])*10


def collect(root,h,baseline,epoch,home):
    s=read(root/'split.json')
    t0=round(s['registered_fork_s']*HZ)
    branch=root/(h+'-0')
    assert sha(branch/'result.json')==baseline['result_sha256']
    z=read(branch/'result.json');it=read(branch/'intervention.json')
    assert z['success'] and z['terminal_stability_100ms'] and it['public_target_unchanged']
    cc=[];aa=[];mm=[];finger=hashlib.sha256()
    for folder in (root/'common',branch):
        with np.load(folder/'trajectory.npz') as f:cc.append(f['control'][:,:110].astype(float))
        for pa,pm in zip(sorted(folder.glob('actuation-*.npz')),sorted(folder.glob('material-*.npz')),strict=True):
            with np.load(pa) as a,np.load(pm) as m:
                act=a['signal']
                foot=m['foot']
                assert len(foot)==len(act)
                finger.update(act.tobytes());finger.update(foot.tobytes())
                aa.append(act);mm.append(foot)
    a=np.concatenate(aa).astype(float)
    f=np.concatenate(mm)
    ctrl=np.concatenate(cc)
    ticks=t0+np.arange(120000)
    assert np.array_equal(np.rint(a[:,0]*HZ),ticks+1)
    assert np.array_equal(np.rint(f[:,1]*HZ),ticks+1)
    assert np.array_equal(np.rint(f[:,0]*HZ),ticks)
    assert np.array_equal(np.rint(ctrl[:,0]*HZ),ticks[::10])
    assert np.array_equal(f[:,18:30].astype('f4'),a[:,37:49])
    # Time control[j] precedes ten substeps. The logged post-step joint
    # velocities therefore match the next control frame, not the current one.
    assert np.array_equal(a[9:-1:10,1:13],ctrl[1:,26:38])
    signed=a[:,1:13]*a[:,13:25]/HZ
    joint=abs(signed)
    w=joint.sum(1)
    cumulative=np.r_[0.,np.cumsum(w)]
    err=cumulative[-1]-baseline['work_J']
    assert abs(err)<.0005
    on=a[:,27:37:3]>=1.
    # The material recorder supplies soft traction only. Rigid-contact GRF
    # remains in actuation, so it must not be added to the soft tractions.
    soft=f[:,2:6].astype(bool)
    soft_forces=f[:,30:42].reshape(-1,4,3)
    assert np.array_equal(soft_forces[soft].astype('f4'),a[:,25:37].reshape(-1,4,3)[soft])
    work_contact=soft_forces*f[:,18:30].reshape(-1,4,3)/HZ
    guid=[e for e in read(branch/'b0-swings.json') if e['time_s']>=s['fork_s'] and e['guided']]
    assert len(guid)==1 and guid[0]['leg']==3
    events=lines(branch/'w55-f/contact-events.jsonl')
    lift=[e for e in events if e['kind']=='liftoff_committed' and e['time_s']>=s['fork_s']]
    ids=np.asarray([round(e['time_s']*HZ)-t0 for e in lift])
    pairs=[tuple(e['legs']) for e in lift]
    assert len(set(pairs))==2 and all(pairs[j]!=pairs[j-1] for j in range(1,len(pairs)))
    swings=read(branch/'b0-swings.json')
    lift_from_log=[round(e['time_s']*HZ)-t0 for e in swings if e['time_s']>=s['fork_s']]
    assert np.array_equal(np.repeat(ids,2),lift_from_log)
    period=lines(branch/'w44/transitions.jsonl')
    cap=np.array([[round(x['time_s']*HZ)-t0,x['cap_m_s']] for x in period])
    marks=crossing(ctrl,home)
    # Pose[k] is a pre-step state. A clock cutoff i sums exactly i poststep increments.
    seg=np.diff(ctrl[:,1:3],axis=0)
    path=np.r_[0.,np.cumsum(np.linalg.norm(seg,axis=1))]
    assert abs(path[-1]-baseline['sampled_path_m'])<1e-7
    yaw=np.unwrap(np.arctan2(2*(ctrl[:,4]*ctrl[:,7]+ctrl[:,5]*ctrl[:,6]),
                             1-2*(ctrl[:,6]**2+ctrl[:,7]**2)))
    absolute_yaw=np.r_[0.,np.cumsum(abs(np.diff(yaw)))]
    hit=round(epoch['first_s']*HZ)-t0-1
    assert (on[hit:hit+201,3]).all()
    local={}
    for ms in (20,40,100,350):
        include=slice(hit,hit+5*ms)
        local[str(ms)]=dict(work_J=w[include].sum(),RR_work_J=joint[include,9:].sum(),
           impulse_Ns=a[include,36].sum()/HZ,peak_N=max(a[include,36]),
           depth_peak_um=-f[include,17].min()*1e6,
           RR_soft_normal_on_foot_J=work_contact[include,3,2].sum(),
           RR_soft_tangential_on_foot_J=work_contact[include,3,:2].sum())
    assert abs(local['20']['impulse_Ns']-epoch['first20ms_Ns'])<1e-7
    sample=hit+np.array([0,1,2,5,10,20,50,100,200,350])*5
    curve=np.c_[(sample-hit)/5.,-1e6*f[sample,17],a[sample,36],-1000*f[sample,29]]
    # True area-weighted traction and world-cell deformation, sampled at 500 Hz.
    # No interpolation across the step when the active cell set changes.
    cells=[]
    for pm in sorted(branch.glob('material-*.npz'))[:3]:
        with np.load(pm) as m: c=m['cells']
        wanted=np.zeros(len(c),bool)
        for x,y in s['treated_cell_keys']:wanted|=(c[:,1]==x)&(c[:,2]==y)
        cells.append(c[wanted])
    c=np.concatenate(cells);ct=np.rint(c[:,0]*HZ).astype(int)-t0-1
    pre=ct[ct<hit].max()
    active=(c[:,9]>0)&(c[:,10]==3)
    ii=active&(ct>=hit)&(ct<hit+1750)
    force=c[ii,12];speed=f[ct[ii],29]
    cell=dict(pre_onset_sample_ms=(pre-hit)/5.,mean_free_or_loaded_depth_um=-50000*np.mean(c[ct==pre,3]),
          pre_loaded_cells=int((c[ct==pre,9]>0).sum()),loaded_cell_rows_350ms=int(ii.sum()),
          treated_cell_500Hz_impulse_Ns=force.sum()*.002,
          treated_cell_work_500Hz_J=(force*speed).sum()*.002)
    phase={}
    for key,begin,end in zip(STAGES,marks[:-1],marks[1:]):
        cut=slice(begin,end); i=begin//10;j=min(end//10,len(path)-1)
        weights=joint[cut].reshape(-1,4,3).sum(2);flags=on[cut]
        phase[key]=dict(work_J=w[cut].sum(),duration_s=(end-begin)/HZ,
          distance_m=path[j]-path[i],absolute_yaw_rad=absolute_yaw[j]-absolute_yaw[i],
          positive_J=np.maximum(signed[cut],0).sum(),absorbed_J=-np.minimum(signed[cut],0).sum(),
          per_leg_J=weights.sum(0),loaded_J=(weights*flags).sum(0),
          loaded_duration_s=flags.sum(0)/HZ,commits=int(((ids>=begin)&(ids<end)).sum()),
          negative_soft_tangent_J=-work_contact[cut,:,:2].sum(),
          signed_soft_normal_J=work_contact[cut,:,2].sum())
    assert abs(sum(v['work_J'] for v in phase.values())-cumulative[-1])<1e-7
    stage_a=cumulative[marks[1]]
    stage_b=cumulative[marks[4]]-cumulative[marks[3]]
    source=dict(version=z['code'],native_stream_sha256=finger.hexdigest(),
      robot_obs_digest=it['robot_control_observation_digest'],material_digest=it['post']['e_q_stress_sha256'],
      target_t=t0/HZ,split_s=s['fork_s'],work_error_J=err,work_J=cumulative[-1],
      power_positive_J=np.maximum(signed,0.).sum(),absorbed_J=-np.minimum(signed,0.).sum(),
      joint_abs_J=joint.sum(0),joint_bearing_J=(joint.reshape(-1,4,3)*on[:,:,None]).sum(0).ravel(),
      yaw_at_11_deg=np.degrees(yaw[5500]),home_xy=home,path_m=path[-1],
      to_first_stable_J=cumulative[marks[4]],first_stable_s=marks[4]/HZ,
      equal_plane_to_first_stable_J=stage_a+stage_b,
      time_RR_onset_s=(hit+1)/HZ,guided_RR=guid[0]['time_s']-t0/HZ,landing_xy=guid[0]['landing'][:2],
      actual_xy=epoch['initial_xy_m'],mean_overlap=epoch['mean_overlap_40ms'],
      curve=curve,first_RR=local,treated_cells=cell,phase=phase,diagonal_lifts=len(ids),
      primary_endpoints_s=marks/HZ)
    return dict(source=source,a=a,ctrl=ctrl,w=w,wcum=cumulative,joint=joint,on=on,
                hit=hit,t0=t0,pairs=pairs,ids=ids,cap=cap,marks=marks,
                cells=ct[active],RRz=f[:,17].copy(),RRforce=soft_forces[:,3,2].copy())


def delta_t(a,b):
    """First distinct samples in U, power, load, gait and speed-policy logs."""
    def time(mask,hz=HZ,shift=1):
        i=first(mask)
        return None if i is None else (i+shift)/hz
    x,y=a['a'],b['a']
    report=dict(Fz_s=time(x[:,27:37:3]!=y[:,27:37:3]),RR_force_s=time(x[:,36]!=y[:,36]),
         tau_s=time(x[:,13:25]!=y[:,13:25]),qdot_s=time(x[:,1:13]!=y[:,1:13]),
         command_s=time(a['ctrl'][:,38:50]!=b['ctrl'][:,38:50],500,0),
         support_set_s=time(a['on']!=b['on']),work_s=time(a['w']!=b['w']),
         RR_depth_s=time(a['RRz']!=b['RRz']),RR_soft_force_s=time(a['RRforce']!=b['RRforce']))
    n=min(len(a['ids']),len(b['ids']))
    assert a['pairs'][:n]==b['pairs'][:n]
    match=first(a['ids'][:n]!=b['ids'][:n])
    report.update(first_shifted_lift_ordinal=None if match is None else match+1,
        first_shifted_lift_s=None if match is None else [a['ids'][match]/HZ,b['ids'][match]/HZ],
        first_sustained_onset_s=[(a['hit']+1)/HZ,(b['hit']+1)/HZ])
    assert np.array_equal(a['cap'][:,0],b['cap'][:,0])
    i=first(a['cap'][:,1]!=b['cap'][:,1])
    report['first_different_cap_record_end_s']=None if i is None else a['cap'][i,0]/HZ
    report['first_distinct_soft_RR_from_onset_ms']=(report['RR_soft_force_s']-min(report['first_sustained_onset_s']))*1000
    report['support_set_difference_s']=np.count_nonzero(np.any(a['on']!=b['on'],axis=1))/HZ
    report['same_ordinal_lift_MAE_ms']=np.mean(abs(a['ids'][:n]-b['ids'][:n]))/5
    return report


def main():
    names=[x.get('name') for x in ET.parse(MODEL).find('actuator')]
    assert names==JOINT
    base=read(OUT/'b1-outcomes.json')['rows']
    measured=read(OUT/'b1-native.json')['pairs']
    data={}
    for r in measured:
        name=r['job'];folder=NEW/name
        old=OLD/read(folder/'receipt.json')['parent'];s=read(old/'split.json')
        q=read(folder/'split.json')
        assert all(s[k]==q[k] for k in ('robot_integration_state_sha256','parent_support_sha256','treated_cell_keys','registered_fork_s','fork_s'))
        pack=[]
        for version,root,probe in [('old',old,'prior'),('new',folder,'new')]:
            for h in ('loaded','fresh'):
                ref=next(x for x in base if x['job']==name and x['history']==h)
                epoch=next(x for x in r['observed'] if x['history']==h)[probe]
                pack.append(collect(root,h,ref[version],epoch,np.array(s['home_xy'])))
        assert len({x['source']['robot_obs_digest'] for x in pack})==1
        assert all(pack[i]['source']['material_digest']==pack[i+2]['source']['material_digest'] for i in (0,1))
        assert np.array_equal(pack[0]['a'][:round((s['fork_s']-s['registered_fork_s'])*HZ)],
                              pack[2]['a'][:round((s['fork_s']-s['registered_fork_s'])*HZ)])
        from w63.repair.work_interaction import decompose
        data[name]=decompose(pack,s['material'],s['seed'])
        print(name,data[name]['interaction']['work_J'],data[name]['interaction']['stage_work_J'],flush=True)
    from w63.repair.work_interaction import report
    report(data)


if __name__=='__main__':main()
