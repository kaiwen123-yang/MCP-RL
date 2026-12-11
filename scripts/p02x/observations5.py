"""Recalculate registered clock and support events on closed native traces only."""
from pathlib import Path
from collections import Counter
import json,os
import numpy as np
from .resident import ROOT,PLAN,DATA,read,put,FLAGS
from .ladder import sha
from .storage import check,now
from .footprints import original
from .step_repair import native
from .onset import first_contact

def observed(name):
    binding=read(PLAN/'delivery5.json')['graphs'][name]
    d=ROOT.parent/('MCP-RL-p02x-'+binding['source'][:12])/'work/p02x'
    g=read(d/'graph.json')
    check(binding['source']==g['sha'] and binding['graph']==g['hash'],'evidence owner')
    return d

def fixed_mark(d):
    from w63.ab_native import overlap,runs
    from scipy.spatial.transform import Rotation
    r=read(d/'result.json')
    p=d.parent;pre=read(p/'prefix.json')
    src=original(p.name,pre['history'])/'result.json'
    check(sha(src)==pre['source_sha256'],'different original target')
    ref=read(src);target=np.array(ref['registered_target']['xy'])
    stamp=ref['target_execution']['chosen']['planned_touch_s']
    rect=np.array(ref['registered_target']['rectangles'])
    out=dict(parent=p.name,history=pre['history'],file_sha256=sha(d/'result.json'),
        prefix=pre['integration_sha256'],target_s=stamp,target_xy=target.tolist(),source_sha256=sha(src),
        reason=r['reason'],issued=True,stored_pass=r['passed'],verified_history=pre['verified'],
        peak_command_m_s=r['peak_command_m_s'],peak_lateral_m_s=r['peak_lateral_m_s'],
        peak_accel_m_s2=r['peak_axis_accel'],intervention=r.get('preceding_transfer'))
    good=bool(pre['verified'] and pre['hard']['bad_ticks']==0 and r['hard']['bad_ticks']==0 and
              r['peak_command_m_s']<=.2150001 and r['peak_lateral_m_s']<=.120001 and
              r['peak_axis_accel']<=.500001 and not r['stop'])
    out.update(hard_rows=pre['hard']['rows']+r['hard']['rows'],bad_ticks=pre['hard']['bad_ticks']+r['hard']['bad_ticks'])
    if not r['flight']:
        out['checked_pass']=False
        out['last_opportunity']=[q for q in r['exchange'] if abs(q['decision_s']+.25-stamp)<.2]
        return out
    h=r['flight'];check(abs(stamp-h['target_s'])<1e-8,'changed clock')
    if not h['legal']:return dict(out,checked_pass=False)
    t,x,f,soft=[np.concatenate(a) for a in zip(*list(native(d)))]
    check(np.allclose(np.diff(t),.0002,atol=1e-10),'native ticks')
    swings=read(d/'b0-swings.json')
    pair=[s for s in swings if abs(s['time_s']-h['lift_s'])<1e-7]
    check(sorted(e['leg'] for e in pair)==[0,3],'not diagonal')
    check(all(abs(s['planned_touchdown_s']-h['lift_s']-h['duration_s'])<1e-7 for s in pair),'phase mismatch')
    leg=next(s for s in pair if s['leg']==3)
    with np.load(d/'trajectory.npz') as packet:state=packet['control']
    row=state[np.argmin(abs(state[:,0]-h['lift_s']))]
    v=Rotation.from_quat(row[[5,6,7,4]]).as_matrix()[:2,0];v/=np.linalg.norm(v)
    delta=np.array([v,[-v[1],v[0]]])@np.array(leg['delta_m'][:2])
    check(np.max(abs(delta)-[.022,.015])<1e-7,'out of action range')
    end=min([s['time_s'] for s in swings if s['leg']==3 and s['time_s']>h['lift_s']+1e-7]+[t[-1]+.0002])
    onset=first_contact(t,f[:,3,2],h['lift_s']+.5*h['duration_s'],end)
    if onset is None:return dict(out,checked_pass=False)
    frac=overlap(x[:,3,:2],rect)/.001
    val=(t>=t[onset])&(t<end)&soft[:,3]&(f[:,3,2]>=1.)&(frac>=.20)
    spans=[(a,b) for a,b in runs(val) if b-a>=201]
    until=t[spans[0][0]+200] if spans else end
    interference=[]
    for k in range(3):
        active=(f[:,k,2]>=1.)
        if k==1 and active[0]:
            fall=np.flatnonzero(~active)
            active[:fall[0] if len(fall) else len(active)]=False
        idx=np.flatnonzero(active&(t<until)&(overlap(x[:,k,:2],rect)>=.0002))
        if len(idx):interference.append([k,float(t[idx[0]])])
    clock=(t[onset]-stamp)*1000.
    xy=1000.*np.linalg.norm(x[onset,3,:2]-target)
    out.update(lift_s=h['lift_s'],duration_s=h['duration_s'],onset_s=float(t[onset]),clock_ms=float(clock),
          xy_mm=float(xy),offset_mm=(1000*delta).tolist(),interference=interference,
          consecutive=max((int(b-a) for a,b in spans),default=0),
          verified_impulse_Ns=float(sum(f[a:b,3,2].sum(dtype=np.float64)*.0002 for a,b in spans)),
          checked_pass=bool(good and abs(clock)<=30. and xy<=10. and spans and not interference))
    if spans:
        a=spans[0][0];out.update(first201_min_overlap=float(frac[a:a+201].min()),first201_min_fz_N=float(f[a:a+201,3,2].min()))
    return out

def clock(agent):
    d=observed(agent);rows=read(d/'state.json')['tasks'];groups={}
    for k,x in rows.items():
        if x['state']!='done':continue
        f=d/(k+'.json')
        check(sha(f)==x['sha256'],'receipt changed')
        events=[fixed_mark(p.parent) for p in sorted((d/'artifacts'/k).glob('*/*/result.json'))]
        check(len(events)==4 and all(e['stored_pass']==e['checked_pass'] for e in events),'independent score mismatch')
        groups[k]=dict(attempts=4,successes=sum(q['checked_pass'] for q in events),events=events)
    return groups

def constraint(raw):
    from scipy import sparse
    from scipy.optimize import linprog
    import mujoco
    z=raw/'w55-f';path=next(z.glob('failed-w62-wbc-*-A.npz'))
    lb=path.with_name(path.name[:-6]+'.npz')
    A=sparse.load_npz(path).toarray()
    with np.load(lb) as r:lo,hi=r['lower'],r['upper']
    def solve(drop,c):
        kept=~np.isin(np.arange(len(lo)),drop)
        eq=kept&np.isfinite(lo)&(hi==lo)
        l=kept&np.isfinite(lo)&~eq;u=kept&np.isfinite(hi)&~eq
        return linprog(c,np.vstack([A[u],-A[l]]),np.r_[hi[u],-lo[l]],
                   A[eq],hi[eq],bounds=(None,None),method='highs')
    full=solve([],np.zeros(30))
    m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
    diagnostic={}
    for i in range(12):
        target=max(lo[166+i],lo[178+i])
        if target<=0:continue
        c=np.zeros(30);c[6+i]=-1
        upper=solve([166+i,178+i],c)
        check(upper.success,'diagnostic LP')
        diagnostic[m.actuator(i).name]=dict(index=i,required_min_rad_s2=float(target),
           upper_rad_s2=float(-upper.fun),rows_excluded_for_bound_only=[166+i,178+i],
           gap_rad_s2=float(target+upper.fun))
    return dict(full_lp_status=full.status,full_infeasible=full.status==2,shape=list(A.shape),
       all_force_bounds_zero=bool(np.all(lo[154:166]==0.) and np.all(hi[154:166]==0.)),
       diagnostic=diagnostic,input_sha256=[sha(path),sha(lb)],native=read(z/'solver-failure.json'))

def combined():
    from w63.next.execution_gate import hard_rows
    import mujoco
    out={}
    for series in ('early','balance','support5'):
        d=observed(series)
        for k,state in read(d/'state.json')['tasks'].items():
            if not k.endswith(('_E30','_E60')) or state['state']!='done':continue
            f=d/(k+'.json');check(sha(f)==state['sha256'],'receipt changed')
            x=read(f);src=d.parent/'w63/jobs'/x['job']
            r=read(src/'receipt.json');raw=Path(r['raw'])
            check(sha(r['native_result'])==r['native_sha256'] and r['case']=='B' and r['disturbance']=='combined','B')
            row={j:x[j] for j in ('stage_status','physics_steps','physical_s','passed','reason','first_command_change_s','first_alarm_s','case_key','native_sha256','completed_round_trips') if j in x}
            row['hard']=hard_rows(raw,mujoco.MjModel.from_binary_path(str(raw/'model.mjb')))
            row['native_actor']=read(src/'execution-contract.json')['w63']['parent_actor_sha256']
            if (raw/'w55-f/solver-failure.json').exists():row['constraint']=constraint(raw)
            modes=Counter();zero=0;total=0
            failed_counts=Counter()
            distal=[]
            for p in sorted((raw/'w55-f').glob('control-*.npz')):
                with np.load(p) as a:
                    band=(a['time']>=2.662-1.e-8)&(a['time']<2.898-1.e-8)
                    zero+=int(np.sum(~a['active_wbc_contact'][band].any(1)))
                    total+=int(band.sum())
                    fall=(a['time']>=2.898-1.e-8)&(a['time']<3.070-1.e-8)
                    failed_counts.update(map(int,a['active_wbc_contact'][fall].sum(axis=1)))
                    if 'p02_search_speed' in a:modes.update(map(int,a['mode'][a['p02_search_speed']>0]))
            for p in sorted(raw.glob('physical-*.npz')):
                with np.load(p) as a:sample=a['physical'][:,[1,32,35,38,41]]
                mask=(sample[:,0]>2.898+1.e-8)&(sample[:,0]<=3.070+1.e-8)
                if mask.any():distal.append(sample[mask])
                if sample[-1,0]>=3.070-1.e-8:break
            feet=np.concatenate(distal)[:,1:]
            check(len(feet)==860,'last 172 ms at 5 kHz')
            row['interval_2898_3070_ms']=dict(control_ticks=sum(failed_counts.values()),
                active_foot_count_histogram=dict(failed_counts),without_support=failed_counts[0],
                physics_ticks=len(feet),without_1N=int(np.sum(feet.max(1)<1)),
                impulse_Ns=(.0002*feet.sum(0,dtype=np.float64)).tolist())
            row['requested_modes']=dict(modes);row['interval_2662_2898_ms']=dict(control_ticks=total,without_support=zero)
            with np.load(raw/'trajectory.npz') as p:
                row.update(min_z_m=float(p['qpos'][:,2].min()),max_x_m=float(p['qpos'][:,0].max()),last_xyz_m=p['qpos'][-1,:3].tolist())
            out[k]=row
    return out

if __name__=='__main__':
    check(os.getenv('W61_SLOTS'),'analysis lease')
    proof=dict(ok=True,clocks={**clock('clock'),**clock('phase5'),**clock('path5')},controls=combined(),new_physics_steps=0,at=now(),**FLAGS)
    put(DATA/'verified-physics.json',proof)
    print(json.dumps(dict(at=proof['at'],clock={k:v['successes'] for k,v in proof['clocks'].items()},controls=list(proof['controls'])),allow_nan=False))
