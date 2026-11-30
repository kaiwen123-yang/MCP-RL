"""Common-clock D evidence and end of native trajectory consumption for successful groups."""
import json
from pathlib import Path
import re
import numpy as np


DNAME=re.compile(r'w62-d-(base|eso|phase|geometry|geometry_phase)-(nominal|load|friction|delay-bias|combined)-[0-9a-f]+-([ab])-(e30|e60)$')
XNAME=re.compile(r'w62-c0-d80f11c159-([ab])-(e30|e60)$')
METHODS=('base','eso','phase','geometry','geometry_phase')


def read(p):return json.loads(p.read_text())


def prefix(entry,end):
    with np.load(Path(entry['raw'])/'trajectory.npz') as z:
        t=z['time'];phi=z['phase'][:-1];q=z['qpos'];v=z['qvel'];tau=z['torque'][:-1]
        f=z['actual_grf'][:-1];ref=z['command_velocity'][:-1];vf=z['feet_velocity'][:-1]
        dt=np.maximum(np.minimum(t[1:],end)-t[:-1],0.)
        # Use the controller's actual phase names, including all fixed semantics
        # for turn and held stands. Compare active movement on common physical time.
        from s1_go2_r11_runtime import PHASES
        move=np.isin(phi,[PHASES.index(x) for x in ('outbound','turn','return')])
        w=dt*move;mask=t[:-1]<end
        dist=np.sum(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)*np.divide(dt,np.diff(t),out=np.zeros_like(dt),where=np.diff(t)>0)*move)
        work=float((np.abs(tau*v[:-1,6:]).sum(1)*w).sum())
        return dict(common_end_s=end,moving_s=float(w.sum()),tracking_ise=float((np.sum((ref[:,:2]-v[:-1,:2])**2,axis=1)*w).sum()),
             moving_distance_m=float(dist),mechanical_work_on_motion_J=work,moving_work_J_per_m=work/dist if dist else None,
             bearing_slip_integral_m=float(((f[:,:,2]>1)*np.linalg.norm(vf[:,:,:2],axis=2)*w[:,None]).sum()),
             peak_normal_force_N=float(np.max(f[:,:,2][mask])) if mask.any() else None,
             min_base_height_m=float(np.min(q[:-1,2][mask])) if mask.any() else None)


def nominal_pin(path, compar):
    p=Path(path);m=XNAME.fullmatch(p.parent.name)
    return p.name=='trajectory.npz' and m and not (compar/f'D-nominal-{m.group(1)}-{m.group(2)}.json').is_file()


def groups(DATA):
    groups={};out=[]
    for p in (DATA/'attempts').glob('*.json'):
        m=DNAME.fullmatch(p.stem)
        if m:
            method,dist,case,stage=m.groups()
        else:
            m=XNAME.fullmatch(p.stem)
            if not m:continue
            method,dist,case,stage='base','nominal',*m.groups()
        groups.setdefault((dist,case,stage),{})[method]=read(p)
    for (dist,case,stage),members in sorted(groups.items()):
        # Nominal-only X is not yet a D group. Stage-specific blocked methods never
        # borrow another case's prior pass, and stay visible in the group denominator.
        if len(members)==1:continue
        blocked=set()
        if stage=='e60':
            prior=groups.get((dist,case,'e30'),{})
            blocked={k for k,d in prior.items() if d['stage_status']!='passed'}
        if set(members)|blocked != set(METHODS):continue
        comparable={k:d for k,d in members.items() if d.get('clock_s',0)>0}
        if not comparable:continue
        key=DATA/'comparisons'/f'D-{dist}-{case}-{stage}.json'
        if not key.is_file():
            end=min(d['clock_s'] for d in comparable.values())
            vals={k:dict(attempt=d['attempt'],stage_status=d['stage_status'],exposure_s=d['clock_s'],**prefix(d,end)) for k,d in comparable.items()}
            key.parent.mkdir(parents=True,exist_ok=True);tmp=key.with_suffix('.pending')
            tmp.write_text(json.dumps(dict(case=case,disturbance=dist,stage=stage,blocked_own_prior=sorted(blocked),by_method=vals),indent=2)+'\n')
            tmp.replace(key)
        for k,d in members.items():
            if d['stage_status']!='passed' or not DNAME.fullmatch(d['attempt']):continue
            rec=DATA/'delivery'/(d['attempt']+'.json')
            if not rec.is_file() or read(rec)['status']!='verified':continue
            out.append((d,rec,key))
    return out
