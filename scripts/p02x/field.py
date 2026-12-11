"""New simulations only. Native 5 kHz dynamics, actual early landings, COW parents and immutable attempt IDs."""
import os, sys, itertools, json, traceback, math, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .resident import DATA,read,put,head,FLAGS
from .design import PAIRS,TARGETS,CASES,block
from .footprints import original
from .margin import floor_fraction
from .ladder import sha
from .storage import check

def first(t,m):
    i=np.flatnonzero(m)
    return float(t[i[0]]) if len(i) else None

def clocks(t,xy,z,force,v,power,rect,planned):
    from w63.ab_native import overlap,runs
    area=overlap(xy,rect)/.001
    load=force[:,2]>=1.
    allowed=(t>=planned-.060)&(t<planned+.4)
    # A foot already carrying load at the left endpoint did not land there.
    onset=load & ~np.r_[True,load[:-1]]
    on=first(t,onset&allowed)
    hit=(load&(area>=.2)&(t>=on)&(t<planned+.4)) if on is not None else np.zeros_like(load)
    valid=[(a,b) for a,b in runs(hit) if b-a>=201]
    held=int(valid[0][0]) if valid else None
    entry=first(t,(area>0)&load&allowed&(t>=on)) if on is not None else None
    info=dict(planned_s=planned,first_entry_s=entry,first_force_s=on,
            sustained_s=None if held is None else float(t[held]),confirm_s=None if held is None else float(t[held+200]),
            peak_overlap=float(np.max(area[allowed&load],initial=0)),sustained=bool(valid))
    def window(a,b):
        if b<=a:return None
        return dict(samples=int(b-a),peak_N=float(force[a:b,2].max()),impulse_Ns=float(force[a:b,2].sum()*.0002),
            slip_m=float(np.linalg.norm(v[a:b,:2],axis=1).sum()*.0002),joint_J=float(power[a:b].sum()*.0002),
            pullout_J=float(np.sum(np.maximum(v[a:b,2],0)*np.maximum(-force[a:b,2],0))*.0002),
            sinkage_mm=float(-z[a:b].min()*1000))
    for name,clock in [('common',planned),('entry',info['first_entry_s']),('confirmed_onset',info['sustained_s'])]:
        a=int(np.searchsorted(t,clock-1.e-8)) if clock is not None else len(t)
        info[name]=window(a,a+2000) if a+2000<=len(t) else None
    if on is not None:
        j=int(np.searchsorted(t,on));off=np.flatnonzero(~load[j:])
        info['xy']=xy[j].tolist()
        info['off_s']=float(t[j+off[0]]) if len(off) else None
        info['stance']=window(j,j+int(off[0])) if len(off) else None
    return info

def registered_samples(ft,act,terminal):
    # The material recorder precedes the integrator. A rejected last
    # substep can have one material row without a corresponding actuation.
    ticks=np.rint(ft[:,1].astype(np.float64)*5000).astype(np.int64)
    applied=np.rint(act[:,0].astype(np.float64)*5000).astype(np.int64)
    extra=len(ticks)-len(applied)
    check(extra==0 or (terminal and extra==1 and len(applied)>0 and ticks[-1]==applied[-1]+1),
          'unpaired nonterminal measurement')
    check(np.array_equal(ticks[:len(applied)],applied) and np.all(np.diff(applied)==1),'native registration')
    return ft[:len(applied)],extra

def measure(w,path,rect,point,when,kind,width=.30):
    from w63.next.execution_gate import hard_rows
    cert=hard_rows(path,w.model) if list((path/'w55-f').glob('control-*.npz')) else None
    history=[];unpaired=0
    packets=list(zip(sorted(path.glob('material-*.npz')),sorted(path.glob('actuation-*.npz')),strict=True))
    for j,(mf,af) in enumerate(packets):
        with np.load(mf) as m,np.load(af) as a:
            ft=m['foot'];act=a['signal']
            ft,tail=registered_samples(ft,act,j==len(packets)-1 and bool(w.stop))
            unpaired+=tail
            history.append(np.c_[ft[:,1],ft[:,15:18],act[:,34:37],act[:,46:49],
                        abs(act[:,1:13]*act[:,13:25]).sum(1),ft[:,6:15],act[:,27:34:3],ft[:,2:6]])
    if not history:return dict(passed=False,reason=w.stop or 'no_samples',samples=0)
    a=np.concatenate(history);t=a[:,0]
    result=clocks(t,a[:,1:3],a[:,3],a[:,4:7],a[:,7:10],a[:,10],rect,when)
    from w63.ab_native import overlap
    interference=None
    for j in [0,1,2]:
        b=(t>6.30)&(t<when+.4)&(a[:,20+j]>=1)
        if j==1:b &= t>6.5
        touch=first(t[b],overlap(a[b,11+j*3:13+j*3],rect)>.0002) if b.any() else None
        if touch is not None:interference=min(interference or touch,touch)
    event=result['first_force_s']
    err=float(np.linalg.norm(np.asarray(result['xy'])-point)*1000) if event is not None else None
    delay=abs(event-when)*1000 if event is not None else None
    target_ok=(result['sustained'] if kind=='centre' else
               0<result['peak_overlap']<.2 if kind=='rim' else result['peak_overlap']==0)
    interrupted=interference is not None and interference<(result['confirm_s'] or when+.4)
    reason=(w.stop or ('missing_hard_rows' if not cert else 'hard_limit' if cert['bad_ticks'] else
        'other_foot' if interrupted else 'unloaded' if event is None else
        'edge_or_lost_load' if not target_ok else 'landing_error' if err>10 or delay>30 else 'hit'))
    next_support=[]
    if event is not None:
        for j in range(3):
            mask=a[:,20+j]>=1.
            starts=np.flatnonzero(mask & ~np.r_[True,mask[:-1]] & (t>event))
            if len(starts):
                start=starts[0]
                next_support.append(dict(leg=j,t=float(t[start]),impulse40_Ns=float(a[start:start+200,20+j].sum()*.0002)))
    next_support=sorted(next_support,key=lambda e:e['t'])[:2]
    return dict(passed=reason=='hit',reason=reason,clocks=result,interference_s=interference,hard=cert,
        following_supports=next_support,
        samples=len(t),unpaired_terminal_rows=unpaired,xy_error_mm=err,time_error_ms=delay,actual_joint_J=w.work_j,progress_m=w.max_x-float(w.mission.home[0]),
        end_s=float(w.data.time),soft_touched=bool(np.any(a[:,23:27])),
        outside_strip_loaded=int(np.sum((a[:,6]>=1)&(abs(a[:,2])>width/2-.001**.5/2)&(a[:,1]>.81582)&(a[:,1]<2.18418))))

def worker(mode,pair,history,root,resume=None):
    from w62.motion.world import MotionWorld,PROTOCOL,run_support
    from w62.motion.b0 import FootprintB0,TRANSFER,RADIUS
    from w63.cd_projection import CurrentChartProjection
    from w63.ab_native import overlap
    from w63.reorient_oracle_physics import integration,digest_array
    cfg=read(PROTOCOL); mat,seed=map(int,pair.split('-'))
    cfg.update(support_s=6.2,query_s=24.,query_turn_s=11.,far_progress_min_m=.70,home_radius_m=.12)
    entry=cfg['development_cases']['A'];rng=np.random.default_rng(seed)
    entry['vy']+=float(rng.uniform(-.01,.01));entry['yaw_rad']+=float(rng.uniform(-.008,.008))
    old=read(original(pair,history)/'result.json')
    target=old['registered_target'];rect=np.array(target['rectangles'])
    center=np.array(target['xy'])
    inputs=DATA if resume is None else resume['inputs']
    fit=read(inputs/'L4_inverse.json')['fits'][pair]
    # Pre-action local pace estimate learned on executed swings. A reported
    # cycle index always denotes a particular RR landing, never an arbitrary tick.
    expected=float(old['target_execution']['chosen']['planned_touch_s'])
    class Placement(CurrentChartProjection,FootprintB0):
        commit=None
        intent=None
        def w62_decide(self,t,mission,mq,grf,mask):
            cmd=TRANSFER.copy()
            if self.intent is not None and t<self.intent['t']:
                cmd[3]=self.intent['transfer']
            return 0,cmd
        def _start_swing(self,t,leg,*args):
            self.actual=(t,leg)
            super()._start_swing(t,leg,*args)
            self.actual=None
        def _foot_shift(self,t,leg,nominal,mq):
            # Physical pre-shear intervention, no mutation of the constitutive state.
            offset=np.zeros(3)
            if history=='fresh' and leg==1 and 5.2<t<5.9:
                offset[0]=-.022
            intent=self.intent
            if leg==3 and self.commit is None and intent is not None and abs(t-intent['t']+.20)<.24:
                f=mq['R'][:2,0];f=f/np.linalg.norm(f)
                frame=np.array([f,[-f[1],f[0]]])
                delta=frame@(intent['xy']-nominal[:2]-np.array(fit['bias'][:2]))
                legal=np.all(np.abs(delta)<=RADIUS[:2])
                if legal:offset[:2]=frame.T@delta
                if getattr(self,'actual',None)==(t,leg):
                    self.commit=dict(at_s=t,legal=bool(legal),reached=(nominal[:2]+offset[:2]).tolist(),
                        requested_delta_m=delta.tolist(),confirmed_support=int(self.confirmed.sum()))
            return offset,0.,False
    w=MotionWorld(root/'prefix','A',mat,cfg,(Placement,))
    g=w.joint.ground
    if mode=='rigid':g.kind='rigid'
    if mode.startswith('noise'):
        width=.30 if mode=='noise' else read(inputs/'L5_width.json')['widened_control_m']
        g.interior=lambda xy:.8+g.half<=xy[0]<=2.2-g.half and abs(xy[1])<=width/2-g.half
    if mode=='TM-P':
        from .shadow import attach
        from .design import SOILS
        attach(w,SOILS[PAIRS.index(pair)%3],seed,.30)
    w.ctl.w62_target_xy=None
    run_support(w)
    w.flush()
    prefix=digest_array(integration(w))
    tag=dict(pair=pair,history=history,ground=mode,source=head(),prefix=prefix,
             source_sha256=sha(original(pair,history)/'result.json'),steps=w.joint.physics_steps,
             stopped=w.stop,**FLAGS)
    # A historical label is not evidence of fresh material in a newly prepared bed.
    source=np.array([v['xy'][1] for v in w.support if v['fz'][1]>=1 and v['time']>5.2])
    pre=float(np.max(overlap(source,rect)/.001,initial=0)) if len(source) else None
    tag.update(source_overlap=pre,verified_history=(pre is not None and (pre>=.20 if history=='loaded' else pre<.20))
            if mode!='rigid' else True)
    if resume is not None:
        check(prefix==resume['prefix'] and tag['source_sha256']==resume['original_sha256'],
              'different physical start or target')
        tag['continuation_of']=resume['source']
    put(root/'prefix.json',tag)
    if w.stop:return
    noise=mode.startswith('noise')
    axes=list(itertools.product(TARGETS,[0,1,2],[0,-20,20,-40,40])) if not noise else [('centre',0,0)]*8
    children=[]
    for i,(target,cycle,mm) in enumerate(axes):
        if resume is not None and i not in resume['unissued']:continue
        # Each release is irrevocable. A lost child remains in the denominator.
        point=center+[mm*.001+{'centre':0.,'rim':.029,'neighbor':.04,'virgin_lane':.08}[target],0.]
        at=expected+.64*cycle
        if mode=='rigid':
            # Measured loaded-path cadence gives a time reference for the virtual stamp only.
            from .follow import V1
            ref=V1/'artifacts/L4_rigid_loaded'/pair/'attempt-000/b0-swings.json'
            steps=[e for e in read(ref) if e['leg']==3 and e['time_s']>6.25]
            lead=min(steps,key=lambda a:abs(a['nominal'][0]-point[0]))
            at=lead['planned_touchdown_s']+.56*cycle
        spread=max(fit['uncertainty'][:2])+.215*fit['uncertainty'][2]
        item=dict(id=i,target=target,cycle=cycle,offset_mm=mm,point=point.tolist(),planned_s=at,leg='RR',
                  box_m=spread,nominal=floor_fraction(point,rect,0.),floor=floor_fraction(point,rect,spread),prefix=prefix)
        if noise:item['vy_delta_m_s']=(-1 if i%2 else 1)*[1e-6,1e-5,1e-4,1e-3][i//2]
        dest=root/f'attempt-{i:03d}'
        if resume is not None:
            for parent in resume['prior_roots']:
                prior_attempt=parent/dest.name
                check(not prior_attempt.exists() and not prior_attempt.with_suffix('.issued').exists(),
                      'attempt already issued')
        with dest.with_suffix('.issued').open('x') as f:json.dump(item,f)
        pid=os.fork()
        if pid==0:
            try:
                w.branch_outputs(dest)
                if noise:w.data.qvel[1]+=item['vy_delta_m_s']
                w.ctl.intent=dict(xy=point,t=at,transfer=.07 if not cycle else .09)
                if mode=='rigid':
                    w.ctl.intent['transfer']=float(np.clip(.07+(point[0]-lead['nominal'][0])/(.215*4),.05,.09))
                # Shift the body reference before the two handovers; keep native force and velocity limits.
                previous=w.mission.update
                def directed(t,*args):
                    goal,yaw=previous(t,*args)
                    if t<at-.20 and w.mission.phase=='outbound':
                        w.mission.v[0]=np.clip(w.mission.v[0]+mm*.001/max(.20,at-t),0.,.215)
                    return goal,yaw
                w.mission.update=directed
                end=30.2 if noise else at+1.0
                w.advance(round(end*500));w.save_trajectory()
                r=measure(w,dest,rect,point,at,target,width if noise else .30)
                r.update(item,commit=w.ctl.commit,prefix_history=tag['verified_history'])
                if not w.ctl.commit or not w.ctl.commit['legal'] or not tag['verified_history']:
                    r.update(passed=False,reason=w.stop or ('uncommitted' if not w.ctl.commit else
                            'unreachable' if not w.ctl.commit['legal'] else 'history_not_prepared'))
                if noise:
                    home=float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
                    trace=np.array(w.trace);stable=bool(len(trace)>=50 and np.linalg.norm(trace[-50:,20:23],axis=1).max()<.1
                         and np.linalg.norm(trace[-50:,23:26],axis=1).max()<.35)
                    r.update(home_error_m=home,returned=home<=.12 and r.get('progress_m',0)>=.7 and stable,
                         final_stable=stable,failed_primary_mm=None if r['passed'] else 32.)
                put(dest/'result.json',r)
                os._exit(0)
            except BaseException:
                dest.with_suffix('.error').write_text(traceback.format_exc())
                os._exit(1)
        if resume is not None:
            children.append((dest,i,pid))
            continue
        _,rc=os.waitpid(pid,0)
        if rc:
            put(dest.with_suffix('.failed'),dict(id=i,reason='technical_interruption',status=rc))
            # Parent or adapter exceptions are not a reason to burn remaining attempts.
            break
    for dest,i,pid in children:
        _,rc=os.waitpid(pid,0)
        if rc:put(dest.with_suffix('.failed'),dict(id=i,reason='technical_interruption',status=rc))

def group(mode,hist):
    task='L5_'+mode+'_'+hist if mode.startswith('noise') else 'L4_'+mode.replace('-','')+'_'+hist
    out=DATA/'artifacts'/task;out.mkdir(exist_ok=False,parents=True)
    def start(pair):
        p=out/pair;p.mkdir()
        with (p/'process.log').open('xb') as s:
            return subprocess.call([sys.executable,'-B','-m','p02x.field','one',mode,pair,hist,str(p)],stdout=s,stderr=s)
    with ThreadPoolExecutor(4) as pool:codes=list(pool.map(start,PAIRS))
    n=32 if mode.startswith('noise') else 240
    records=[read(p) for p in sorted(out.glob('*/attempt-*/result.json'))]
    issued=len(list(out.glob('*/*.issued')))
    steps=sum(r.get('samples',0) for r in records)+sum(read(p)['steps'] for p in out.glob('*/prefix.json'))
    return dict(ok=True,passed=len(records)==n and all(c==0 for c in codes),denominator=n,issued=issued,
        unissued=n-issued,unresolved=issued-len(records),closed=len(records),exit_codes=codes,physics_steps=steps,
        hits=sum(x['passed'] for x in records),mode=mode,history=hist)

if __name__=='__main__':
    if sys.argv[1]=='one':worker(*sys.argv[2:5],Path(sys.argv[5]))
    else:print(json.dumps(group(*sys.argv[1:])))
