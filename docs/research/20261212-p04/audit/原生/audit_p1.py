"""Read-only P1/P2/P3/P4 receipt checker. Pure Python + NumPy, no simulator.

python audit_p1.py --remote <12-hex revision> [--group P1] [--parents 0 1]
python audit_p1.py --local <directory containing parent-XX folders>
python audit_p1.py --r2-reference --parents 0 1  # exercise legacy lineage

Only this local process writes the report. The SSH subprocess never dispatches
or writes files. Existing settled child receipts on a running parent are safe.
"""
import argparse, datetime, hashlib, io, itertools, json, re, subprocess, sys, traceback, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def require(x,msg):
    if not x:raise ValueError(msg)
def first(x):
    ix=np.flatnonzero(x)
    return int(ix[0]) if ix.size else None
def confirm(x,n):
    z=np.r_[0,np.cumsum(x,dtype=np.int32)]
    start=first(z[n:]-z[:-n]==n)
    return None if start is None else start+n-1
def norm(x):return np.linalg.norm(x,axis=1)
def loadz(p,key):
    with np.load(p,allow_pickle=False) as z:return z[key]
def digest(*arr):
    obj=hashlib.sha256()
    for x in arr:
        obj.update(repr((x.shape,x.dtype.str)).encode('ascii'))
        obj.update(np.ascontiguousarray(x).tobytes())
    return obj.hexdigest()
def json_type(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def packet(folder,pattern,columns):
    segments=[]
    for path in sorted(folder.glob(pattern)):
        with np.load(path,allow_pickle=False) as z:segments.append([z[k] for k in columns])
    if not segments:return None
    return [np.concatenate(xs) for xs in zip(*segments)]

LEGS=['FL','FR','RL','RR']
MASKS={'rigid':[0,0,0,0],'all_patch':[1,1,1,1],'front_only':[1,1,0,0]}
FACTORS={'causal_original':(0,0),'postpone_only':(1,0),'reset_transfer_only':(0,1),'guard':(1,1)}
def ctrl_range(case):
    p=Path('/root/autodl-tmp/MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')/('w59-b3-'+case.lower()+'-original-e30-a01/model/G1-project-go2.xml')
    if not p.exists():return None
    fields=ET.parse(p).findall('./actuator/general')
    box=np.array([list(map(float,q.attrib['ctrlrange'].split())) for q in fields])
    require(box.shape==(12,2),'mismatched actuator XML')
    return box,sha(p.read_bytes()),[q.attrib['name'] for q in fields]

def parent_state(p,y):
    s=y['spec'];o=y['stamp']['ticks'];sign=-1 if s['route']=='reverse' else 1
    if not (p/'entry.npz').exists():
        require(s.get('protocol')=='P03-dev-IROS-R2','entry record missing')
        return dict(kind='R2_legacy',tick=o)
    body=(p/'entry.npz').read_bytes();require(sha(body)==y['entry_sha256'],'entry signature')
    with np.load(io.BytesIO(body)) as z:hist=z['history']
    require(hist.shape[0]>=100 and np.array_equal(hist[:,0],np.arange(o-len(hist),o)),'100 tick approach clock')
    z=loadz(p/'approach/trajectory.npz','control')[-len(hist):]
    require(np.array_equal(hist[:,2:8].astype('f4'),z[:,20:26]),'approach velocities')
    require(np.array_equal(hist[:,1],sign*hist[:,2]),'signed approach axis')
    require(np.array_equal(hist[:,-4:],z[:,-5:-1]),'approach masks')
    mode=y['b0_mode']; foot=np.array(y['foot_state'])
    swing=np.any(foot=='swing');commit=mode in (0,2) and np.all(foot=='stance')
    clear=mode is None and np.all(foot=='stance') and all(y['confirmed']) and all(y['measured']) and not any(y['pending_touch'])
    label='uncommitted' if clear else 'in_swing' if swing and mode is None else 'precommitted_before_swing' if commit else 'other'
    age=None if y['previous_lift'] is None else 2*(o-round(float(y['previous_lift'])*500))
    prior=hist[-100:,1];exp=MASKS.get(s.get('medium',s.get('footprint')))
    return dict(kind=label,declared=s['entry'],tick=o,entry_ok=label==s['entry']==y['entry'],
        age_ms=age,age_in_70_110=age is not None and 70<=age<=110,
        directed_mean_mps=prior.mean(),directed_min_mps=prior.min(),moving_200ms=np.all(prior>=.05),
        directed_at_entry_mps=sign*y['velocity'][0],reference_at_entry_mps=sign*y['ref'][0],
        direction_rule=prior.mean()>=.10 and sign*y['velocity'][0]>0 and
            ((s['yaw_sign']*y['yaw_rate']>=.44 and s['yaw_sign']*y['velocity'][5]>=.32)
             if s.get('group') in ('P3','P3U','P3F') else sign*y['ref'][0]>=.15),
        medium=s.get('medium',s.get('footprint')),entry_mask=y['material_mask'],
        mask_ok=exp==[int(k) for k in y['material_mask']] if exp is not None else None,
        unlanded=[LEGS[i] for i,k in enumerate(y['pending_touch']) if k is not None],
        live_commit=y['live_commit_id'],approach_hash=sha(body),parent_position=y.get('position'))

def event_chain(path,y,x,fz,b,origin,release):
    a=x['window'][0];bb=origin+b
    cutoff=bb if release else origin+len(fz)//10+1
    # Use the B0 log (includes approach) instead of assuming a fork-local first command.
    acts=read(path/'b0-decisions.json');sw=read(path/'b0-swings.json')
    commands=[dict(local_id=j+1,tick=round(c['time_s']*500),pair=c['pair'],mode=c['mode'],delay=round(c['action'][3]*500))
              for j,c in enumerate(acts)]
    branch_cmd=[q for q in commands if q['tick']>=origin]
    require(len(branch_cmd)==len(x['commits']),'decision count mismatch')
    for c,v in zip(branch_cmd,x['commits']):
        require(c['tick']==round(v['t']*500) and c['pair']==v['pair'],'B0 commit identity')
        if 'commit_id' in v:require(c['local_id']==v['commit_id'],'commit_id mismatch')
    contact=[json.loads(line) for line in (path/'w55-f/contact-events.jsonl').read_bytes().splitlines() if line]
    lifts=[e for e in contact if e['kind']=='liftoff_committed']
    saved=[e for e in x['contacts'] if e['kind']=='liftoff_committed']
    require([v['target_event_ids'] for v in lifts]==[v['target_event_ids'] for v in saved],'contact identities')
    landed={v['target_event_id']:v for v in contact if v['kind']=='actual_touchdown'}
    inherited=[v for v in y.get('pending_touch',[]) if v is not None]
    result=dict(hold_commits=[c['tick'] for c in commands if a<=c['tick']<cutoff],
        inherited_touch_ms={q:round(landed[q]['time_s']*1000)-2*a if q in landed else None for q in inherited},
        inherited_lifts=[],unbound=[],bad_bindings=[],new_hold_lifts=[],after=[],post_commands=[])
    if release:
        result['post_commands']=[2*(c['tick']-bb) for c in commands if c['tick']>=bb]
    prior=max((round(v['time_s']*500) for v in sw if round(v['time_s']*500)<origin),default=-1)
    used=set()
    for j,e in enumerate(lifts):
        at=round(e['time_s']*500)
        if at<origin:continue
        legs=[LEGS.index(k) for k in e['legs']]
        strokes=[v for v in sw if round(v['time_s']*500)==at]
        require(len(strokes)==2 and {v['leg'] for v in strokes}==set(legs),'swing log mismatch')
        candidates=[c for c in commands if prior<c['tick']<=at and c['mode'] in (0,2)]
        c=candidates[0] if len(candidates)==1 else None
        valid=bool(c and set(c['pair'])==set(legs) and at-c['tick']>=c['delay']
                   and all(v['mode']==c['mode'] for v in strokes) and e['handover']['ready'])
        reported=e.get('commit_id',c['local_id'] if c else None)
        if reported is None:
            result['unbound'].append(dict(tick=at,legs=e['legs'],relative_ms=2*(at-a)))
        if (not valid or not c or reported!=c['local_id'] or reported in used or
                ('commit_tick' in e and e['commit_tick']!=c['tick'])):
            result['bad_bindings'].append(at);valid=False
        if reported is not None:used.add(reported)
        if a<=at<cutoff:
            if valid and c['tick']<a:result['inherited_lifts'].append(at)
            else:result['new_hold_lifts'].append(at)
        if at>=cutoff:
            event=dict(legs=e['legs'],commit_id=reported,linked=valid,issued_after=bool(valid and c['tick']>=bb),
                       command_ms=None if c is None else 2*(c['tick']-bb),lift_ms=2*(at-bb))
            starts=[];unload=[]
            for leg,tag in zip(legs,e['target_event_ids']):
                touch=landed.get(tag)
                if touch is None:continue
                require(touch['legs']==[LEGS[leg]],'touch belongs to another leg')
                end=round(touch['time_s']*5000)-10*origin;starts.append(end)
                hit=confirm(fz[10*(at-origin):end-1,leg]<1.,21)
                unload.append(None if hit is None else (10*(at-bb)+hit+1)/5.)
            load=None
            if len(starts)==2:
                lo=max(starts)
                hi=next((round(v['time_s']*5000)-10*origin-1 for v in lifts[j+1:]
                    if set(v['legs'])&set(e['legs'])),len(fz))
                k=confirm((fz[lo-1:hi][:,legs]>=.1*y['mass']*9.81).all(1),201)
                if k is not None:load=(lo+k-b*10)/5.
            event.update(touch_ms=[(n-b*10)/5. for n in starts],unload_confirm_ms=unload,
                         unloaded=len(unload)==2 and None not in unload,load40_ms=load)
            result['after'].append(event)
        prior=at
    v=result['after'][:2]
    has_two=len(v)==2 and set(v[0]['legs']).isdisjoint(v[1]['legs'])
    result['physical_pair']=bool(has_two and all(e['load40_ms'] is not None for e in v)) if release else None
    result['fresh_pair']=bool(has_two and all(e['issued_after'] and e['unloaded'] and e['load40_ms'] is not None for e in v)) if release else None
    result['load2_ms']=v[1]['load40_ms'] if result['physical_pair'] else None
    result['all_bound']=not result['bad_bindings']
    result['no_new_actions']=not result['hold_commits'] and not result['new_hold_lifts']
    result['no_lifts_in_hold']=result['no_new_actions'] and not result['inherited_lifts']
    result['full_motion']=len(result['after'])
    result['after']=result['after'][:2]
    return result

def difference(u,v,scale=2.,eps=0):
    n=min(len(u),len(v))
    if not n:return None
    a,b=u[:n],v[:n]
    if eps:
        with np.errstate(invalid='ignore'):
            delta=np.abs(a.astype(float)-b.astype(float))
        mask=(delta>eps) | (np.isfinite(a)!=np.isfinite(b)) | (np.isinf(a)&np.isinf(b)&(np.signbit(a)!=np.signbit(b)))
    else:mask=(a!=b)
    j=first(mask.reshape(n,-1).any(1))
    return None if j is None else round((j+int(scale==.2))*scale,4)

def compare(u,v,same_arm):
    # arm changes at the fork. Same-arm duration changes at the first distinct exogenous signal.
    cut=difference(u['bits'],v['bits'])
    count=0 if not same_arm else int(cut/2) if cut is not None else min(len(u['bits']),len(v['bits']))
    checks={};onsets={};magnitudes={}
    for key in sorted(k for k in set(u)&set(v) if k!='bits' and not k.startswith('mpc_')):
        k=10 if key in ('Fz','mask') else 1
        a,b=u[key],v[key];need=count*k
        checks[key]=None if min(len(a),len(b))<need else bool(np.array_equal(a[:need],b[:need]))
        onsets[key]=difference(a,b,2./k)
        if key in ('actual_ctrl','Fz','body','transfer','target'):
            onsets[key+'_eps1e-9']=difference(a,b,2./k,1.e-9)
    if 'mpc_times' in u and 'mpc_times' in v:
        for key in sorted(k for k in set(u)&set(v) if k.startswith('mpc_') and k!='mpc_times'):
            tu,tv=u['mpc_times'],v['mpc_times']
            n,m=np.sum(tu<count),np.sum(tv<count)
            checks[key]=bool(np.array_equal(tu[:n],tv[:m]) and np.array_equal(u[key][:n],v[key][:m]))
            common,i,j=np.intersect1d(tu,tv,return_indices=True)
            first_ms=difference(u[key][i],v[key][j],1.,0 if key=='mpc_contacts' else 1.e-9)
            onsets[key]=None if first_ms is None else int(2*common[int(first_ms)])
            if first_ms is not None:
                left=u[key][i[int(first_ms)]].astype(float);right=v[key][j[int(first_ms)]].astype(float)
                good=np.isfinite(left)&np.isfinite(right)
                magnitudes[key]=float(np.max(abs(left[good]-right[good]),initial=0.))
                if key=='mpc_limit':magnitudes['cap_status_changed']=int(np.sum(np.isfinite(left)!=np.isfinite(right)))
        onsets['replan_clock']=min((int(t)*2 for t in set(tu)^set(tv) if t<min(len(u['body']),len(v['body']))),default=None)
    return dict(first_external_ms=cut,prefix_count=count,checks=checks,first_replan_delta_magnitude=magnitudes,
        distinct_edge_observed=cut is not None,first_since_fork_ms=onsets,
        prefix_pass=bool(cut is not None and count>0 and all(checks.values())) if same_arm else None,
        applied_equal_full=bool(np.array_equal(u['actual_ctrl'],v['actual_ctrl'])),
        fz_equal_full=bool(np.array_equal(u['Fz'],v['Fz'])))

def disturbance_pair(ref,push,sp):
    start=sp['impulse_tick'];stop=start+round(sp['impulse_s']*500);release=sp['cards']['hidden_hold']
    end=min(release,len(ref['body']),len(push['body']),len(ref['Fz'])//10,len(push['Fz'])//10)
    out=dict(complete_hold=end==release,pulse_observed=end>=stop,start_ms=2*start,observed_ms=max(0,end-start)*2)
    if end<=start:return out
    a,b=ref['body'][start:end],push['body'][start:end]
    xyz=b[:,3:6]-a[:,3:6]
    vel=norm(b[:,6:8]);dist=norm(xyz[:,:2]);err=push['rpy'][start:end]-ref['rpy'][start:end]
    angles=np.degrees(np.abs(np.arctan2(np.sin(err),np.cos(err))))
    angular=norm(push['omega'][start:end]);stable=(vel<=.05)&(angular<=.35)
    recovery=confirm(stable[stop-start:],101)
    out.update(peak_displacement_mm=dist.max()*1000.,peak_abs_y_offset_mm=1000*np.max(abs(xyz[:,1])),
          terminal_displacement_mm=dist[-1]*1000.,peak_roll_pitch_deg=angles[:,:2].max(),peak_yaw_deg=angles[:,2].max(),
          peak_v_mps=vel.max(),peak_omega_rps=angular.max(),post_pulse_still_confirmation_ms=None if recovery is None else recovery*2,
          reaction_peak_N=np.max(push['Fz'][10*start:10*end]))
    return out

def schedule_test(a,arm,o,ext,pending_end):
    if arm not in FACTORS:return {}
    t=np.arange(len(a))+o
    require(np.array_equal(a[:,0],t),'schedule clock mismatch')
    mode=a[:,1];eligible=mode==-1
    if pending_end is not None:eligible&=t<=pending_end
    flags=FACTORS[arm]
    active=a[:,2].astype(bool)
    expected=np.c_[eligible,eligible&bool(flags[0]),eligible&bool(flags[1])]
    mismatch=np.any(a[:,2:5]!=expected,axis=1)
    expected_due=np.maximum(a[:,5],t*.002+(.070 if flags[0] else .002))
    valid=np.abs(a[:,8]-expected_due)<1e-8
    if flags[1]:valid&=(a[:,9]==-1.)&(abs(a[:,10])<1.e-12)
    else:valid&=(a[:,9]==a[:,6])&(a[:,10]==a[:,7])
    valid=np.where(active,valid,np.all(a[:,5:8]==a[:,8:11],axis=1))
    return dict(bad_flags=int(mismatch.sum()),bad_edits=int((~valid).sum()),active_ticks=int(active.sum()),
        unauthorized_first_tick=first(mismatch|(~valid)),ramp_max_in_hold=float(a[ext[:len(a),0],13].max(initial=0.)))

def turn_diagnostics(tr,raw,w,ww,rpy,sp,b,chain):
    sign=sp['yaw_sign']; angle=np.unwrap(tr[:,8])
    forward=tr[:,6]*np.cos(angle)+tr[:,7]*np.sin(angle)
    settled=(abs(sign*np.degrees(angle)-90)<=10)&(abs(w[:,2])<=.2)
    rate=np.gradient(angle,.002)
    angular_settled=(abs(sign*np.degrees(angle)-90)<=10)&(abs(rate)<=.2)
    end=min(b,len(tr))
    out=dict(entered_deg=np.degrees(angle[0]),entry_body_z=w[0,2],entry_world_z=ww[0,2],
             max_roll_pitch_deg=np.degrees(np.max(abs(rpy[:,:2]))),covered_hold=bool(len(raw)>=10*b))
    if end>=101:
        out.update(hold_deg=np.degrees(angle[end-1]-angle[0]),end200_signed_ref_rps=sign*np.mean(tr[end-101:end,11]),
            end200_signed_world_rps=sign*np.mean(ww[end-101:end,2]),end200_signed_yaw_slope=sign*np.mean(rate[end-101:end]))
    for label,h in [('fixed4',2000),('full',sp['after_ticks'])]:
        e=min(len(tr),b+h)
        if e<=b:continue
        section=tr[b:e]
        v=forward[b:e];xy0=section[0,3:5];net=section[-1,3:5]-xy0
        phase=sign*np.degrees(angle[b:e])
        loaded=chain['load2_ms']
        idx=confirm((v>=.10)&(2*np.arange(len(v))>=loaded),51) if chain['fresh_pair'] else None
        covered=len(raw)>=10*(b+h)
        out[label]=dict(covered=covered,observed_control_ticks=e-b,
             body_forward_m=v.sum()*.002,net_xy_m=net,target_axis_m=sign*net[1],
             path_length_m=norm(section[:,6:8]).sum()*.002,net_m=np.linalg.norm(net),
             signed_yaw_deg=phase[-1],peak_abs_yaw_error_final200_deg=np.max(abs(phase[-101:]-90)),
             end_yaw_speed_peak_rps=np.max(abs(rate[e-101:e])),signed_ref_rps_peak=(sign*section[:,11]).max(),
             reference_speed_peak=norm(section[:,9:11]).max(),
             settled_body=bool(covered and np.all(settled[e-101:e])),
             settled_heading=bool(covered and np.all(angular_settled[e-101:e])),
             fresh_recovery_ms=None if idx is None else 2*idx)
    return out

def p2_inputs(f,x,y,signals,arrays,arm,card,origin,raw,chains):
    spec=y['spec'];out=dict(group='P4' if arm=='notice50' else x.get('group',spec['group']))
    pulse_tick=spec['impulse_tick']
    # The trigger is exogenous. Include the disturbance, not its future label.
    at=np.arange(len(signals));push=card in ('hidden_hold_impulse','same_impulse_never_release')
    active=(at>=pulse_tick)&(at<pulse_tick+round(spec['impulse_s']*500))&push
    arrays['bits']=np.c_[signals,active*spec['lateral_force_N']]
    if push:
        data=loadz(f/'pulse.npz','data')
        expected=(origin+pulse_tick)*.002+np.arange(len(data))*.0002
        require(np.allclose(data[:,0],expected,rtol=0.,atol=1e-8),'pulse timing')
        require(np.all(data[:,1]==spec['lateral_force_N']),'pulse force')
        if x.get('completed'):require(len(data)==round(5000*spec['impulse_s']),'pulse duration')
        out.update(actual_pulse_steps=len(data),actual_impulse_Ns=data[:,1].sum()/5000,
                   first_pulse_ms=round((data[0,0]-.002*origin)*1000,4) if len(data) else None)
    if y.get('live_commit_id') is not None:
        inherited_id=y['live_commit_id'];cmd=read(f/'b0-decisions.json')[inherited_id-1]
        got=[v for v in x['contacts'] if v['kind']=='liftoff_committed' and v['commit_id']==inherited_id]
        ids=set(t['target_event_id'] for t in x['contacts'] if t['kind']=='actual_touchdown')
        out['inherited_preserved']=bool(len(got)==1 and got[0]['consumed_action']==cmd['action']
            and got[0]['commit_tick']==round(cmd['time_s']*500)
            and set(got[0]['target_event_ids'])<=ids and abs(y['next_due']-got[0]['nominal_due_s'])<=1.e-8)
    else:
        out['inherited_preserved']=all(v is not None for v in chains['inherited_touch_ms'].values())
    if arm=='shared_control_two_outcomes':
        out['coupled_count']=x.get('coupled_solves')
        if not (f/'coupled.npz').is_file():return out
        with np.load(f/'coupled.npz') as z:
            ticks,hold,go,a,b=[z[k] for k in ('ticks','hold_contact','go_contact','hold_force','go_force')]
        require(np.array_equal(a[:,0],b[:,0]) and np.array_equal(hold[:,0],go[:,0]),'unshared first force')
        tt=ticks-origin
        require(np.all(signals[tt,0]),'coupled solve outside hold')
        rows=read(f/'certificates.json')['rows'];require(len(rows)==len(tt),'proof length')
        require(np.array_equal(ticks,[v['tick'] for v in rows]),'certificate clock')
        idx=np.searchsorted(arrays['mpc_times'],tt)
        require(np.array_equal(arrays['mpc_times'][idx],tt),'non-published coupled plan')
        require(np.array_equal(arrays['mpc_contacts'][idx],hold) and np.array_equal(arrays['mpc_f'][idx],a),'published plan not selected hold')
        gaps=np.array([v['mixture_gap'] for v in rows])
        selected=[r['trace'][r['used']] for r in rows]
        attempts=np.array([q for r in rows for q in r['trace']])
        last=np.array([r['trace'][-1] for r in rows])
        require(np.allclose(gaps,[max(u,v)-w*u-(1-w)*v for w,u,v,*_ in selected],rtol=0,atol=1.e-8),'reported mixture gap')
        capr=np.array([v['original_max_fraction'] for v in rows])
        times=np.array([v['elapsed_s']*1000 for v in rows])
        out.update(common_force_equal=True,plans_with_different_contacts=(hold!=go).any((1,2)).sum(),
            max_original_ratio=capr.max(),max_mixture_gap=gaps.max(),gap_gt_1e_minus4=(gaps>1.e-4).sum(),
            attempts=len(attempts),go_worse_attempts=(attempts[:,2]>attempts[:,1]).sum(),
            go_worse_final=(last[:,2]>last[:,1]).sum(),final_go_minus_hold_cost=np.percentile(last[:,2]-last[:,1],[0,50,100]),
            final_weight_in_1_over_1024=(last[:,0]==1./1024).sum(),
            mixture_hold_min_median_max=np.percentile([q[0] for q in selected],[0,50,100]),
            solve_ms_p50_p95_p99=np.percentile(times,[50,95,99]),solver_gt20ms=(times>20.).sum(),
            solver_gt2ms=(times>2.).sum())
    return out

def inspect_branch(f,y,ph,source,legacy):
    p=f.parent;sp=y['spec'];o=y['stamp']['ticks'];x=read(f/'result.json')
    require(x['parent_sha256']==ph and x['steps']==source['steps'],'parent or child lineage')
    blob=(f/'signals.npz').read_bytes();require(sha(blob)==x['clock_sha256'],'signal hash')
    with np.load(io.BytesIO(blob)) as z:
        tr,raw,ctrl,bits,omega,gate,measured=[z[k] for k in ('trace','raw_fz','applied_ctrl','external','omega','gate','measured')]
        world=z['omega_world'];rpy=z['rpy']
        mask=z['material_soft'] if 'material_soft' in z else None
        sched=z['schedule'] if 'schedule' in z else None
    arm=x['arm'];card=x.get('duration',x.get('card'));a,b=[int(n)-o for n in x['window']]
    release=card!='same_impulse_never_release'
    n=len(tr);ticks=np.arange(len(bits));k=len(ctrl)
    require(a>=0 and b>a and np.array_equal(tr[:,0],np.arange(n)+o),'trajectory clock')
    require(len(raw)==x['steps'] and len(ctrl)==(len(raw)+9)//10,'5kHz and 500Hz clocks')
    require(np.array_equal(tr[:,1].astype(bool),bits[:n,0]),'trace vs hold signal')
    expected=np.c_[(ticks>=a)&((ticks<b)| (not release)),(ticks==b)&release,(ticks==b-25)&(arm in ('notice50','oracle'))]
    require(np.array_equal(bits,expected),'external clock differs from evaluator')
    traj=loadz(f/'trajectory.npz','control')
    require(np.array_equal(traj[:k,38:50],ctrl.astype(np.float32)),'applied input mismatch')
    if mask is not None:
        require(mask.shape==raw.shape,'material mask clock')
    chain=event_chain(f,y,x,raw,b,o,release)
    first_cmd=next(iter(chain['post_commands']),None);lifts=chain['after']
    scheduling=schedule_test(sched,arm,o,bits,None if first_cmd is None else o+b+first_cmd//2) if sched is not None else {}
    stop=x['stop'];steps=len(raw)
    completed=not stop and steps==10*n and n==b+sp['after_ticks']
    hard=x.get('hard') or {}
    r=dict(id=f.name,arm=arm,card=card,release=release,origin=o,hold_ms=2*(b-a),
        registered=bool(source.get('success')),reported_complete=bool(x.get('completed')),
        completed=completed,stop=stop,last_observation_ms=steps/5,steps=steps,error=str(x.get('error') or '').strip().splitlines()[-1:],
        result_sha=sha((f/'result.json').read_bytes()),signals_sha=sha(blob),
        input_margin=x.get('input_margin_rad'),first_command_ms=first_cmd,first_lift_ms=lifts[0]['lift_ms'] if lifts else None,
        hard_ticks=hard.get('bad_ticks'),hard_samples=hard.get('samples'),schedule=scheduling,chain=chain)
    arrays=dict(bits=bits,body=tr,actual_ctrl=ctrl,Fz=raw,omega=omega,rpy=rpy,gate=gate,measured=measured,
                physical_state=traj[:,:-1],reference=tr[:,9:15])
    if sp.get('group') in ('P3','P3U','P3F') and len(tr)>1:
        r['turn']=turn_diagnostics(tr,raw,omega,world,rpy,sp,b,chain)
        for label in ('fixed4','full'):
            if label not in x:continue
            old=x[label];new=r['turn'][label]
            require(abs(old['travel_body_forward_m']-new['body_forward_m'])<1.e-8 and
                    old['settled200']==new['settled_body'] and old['covered']==new['covered'],'turn mismatch')
    if sched is not None:arrays['schedule']=sched;arrays['after_ramp']=sched[:,13]
    if mask is not None:arrays['mask']=mask
    ranges=ctrl_range(sp['case'])
    if ranges is not None and len(ctrl):
        box,xml,actuator_names=ranges
        slack=np.minimum(ctrl-box[:,0],box[:,1]-ctrl)
        i,j=np.unravel_index(slack.argmin(),slack.shape)
        if r['input_margin'] is not None:require(abs(r['input_margin']-slack[i,j])<1.e-12,'input margin mismatch')
        r.update(xml_sha=xml,verified_input_margin=slack[i,j],min_control_actuator=actuator_names[j],
                 min_control_tick=o+int(i),input_negative_ticks=np.sum(slack.min(1)<0.))
    if legacy:
        prior=tr[a-100:a,6];r['legacy_pre200_mean_signed']=np.mean(prior)*(-1 if sp['route']=='reverse' else 1)
    blocks=packet(f/'w55-f','control-*.npz',['mapped_u','time','force','redistributed_force_target','event_mode','observed_contact','confirmed_contact','transfer_fraction'])
    if blocks:
        u,ts,force,target,mode,on,confirmed,transfer=blocks
        require(np.array_equal(np.rint(ts*500),np.arange(len(ts))+o),'WBC clock')
        bias=np.zeros(12);bias[[0,3]]=[sp['bias_rad'],-sp['bias_rad']]
        issued=u+bias
        if sp.get('group') in ('P3U','P3F','P2R'):
            edits=read(f/'precision.json')['changes'] if (f/'precision.json').is_file() else []
            max_dist=0
            require(len(edits)==x['precision_changes'],'encoded change count')
            for item in edits:
                ix=item.get('index',item['tick']-o)
                require(np.array_equal(issued[ix],item['proposed']),'unencoded candidate differs')
                for touch in item['edits']:
                    j=touch['column'];limit=touch['bound']
                    require(bias[j]==0 and 0<touch['ulps']<=16,'changed biased or non-neighbor channel')
                    if ranges is not None:require(limit in ranges[0][j],'not the original XML bound')
                    value=limit
                    for step in range(touch['ulps']):value=np.nextafter(value,issued[ix,j])
                    require(value==issued[ix,j] and touch['prior']==value,'neighbor count')
                    issued[ix,j]=limit;max_dist=max(max_dist,touch['ulps'])
                require(item['verified_rows']==190 and item['max_encoded_ratio']<=1.,'encoded row mismatch')
            r['port_changes']=len(edits);r['max_ulp_check']=max_dist
            if f.name==sp.get('original_failed'):
                old=Path(sp['original_root'])/f.name
                require(sha((old.parent/'result.json').read_bytes())==sp['original_result_sha256'],'original parent record')
                with np.load(old/'signals.npz') as previous:
                    cut=len(previous['applied_ctrl'])
                    new={'trace':tr,'external':bits,'applied_ctrl':ctrl,'raw_fz':raw,'gate':gate,'measured':measured,
                         'material_soft':mask,'schedule':sched,'rpy':rpy,'omega':omega}
                    r['encoded_common_prefix']=all(np.array_equal(previous[k][:cut*(10 if k in ('raw_fz','material_soft') else 1)],
                          v[:cut*(10 if k in ('raw_fz','material_soft') else 1)]) for k,v in new.items())
                    r['encoded_common_steps']=cut*10
                    require(r['encoded_common_prefix'],'precision replay drift')
        require(np.array_equal(issued[:k],ctrl),'after-bias controller output differs from raw applied inputs')
        r['computed_control_ticks']=len(issued)
        r['sent_control_ticks']=len(ctrl)
        if len(issued)>k and ranges is not None:
            box,xml,actuator_names=ranges
            err=np.minimum(issued[k]-box[:,0],box[:,1]-issued[k])
            j=int(err.argmin())
            r['unsent_candidate']=dict(tick=o+k,after_release_ms=2*(k-b) if release else None,channel=actuator_names[j],
                mapped=u[k,j],bias=bias[j],candidate=issued[k,j],slack=err[j],range=box[j])
        arrays.update(mapped=u,force_wbc=force,target=target,transfer=transfer,observed=on,confirmed=confirmed)
        if sched is not None:
            m=min(len(sched),len(transfer))
            require(np.array_equal(transfer[:m],sched[:m,13]),'WBC transfer mismatch')
        prev=np.r_[bool(all(y.get('confirmed',[])) and all(k=='stance' for k in y.get('foot_state',[]))),((mode[:-1]=='stance')&confirmed[:-1]).all(1)]
        ok=prev & on.all(1) & (tr[:len(prev),15]==0)
        j=first(ok[b:]) if release else None
        r['first_b0_ready_ms']=None if j is None else 2*j
        r['admission_to_command_ms']=None if first_cmd is None or j is None else first_cmd-2*j
        if release and len(ctrl)>b:
            end=min(len(ctrl),len(ok),len(transfer))
            start=max(b,end-2000)
            if end>start:
                wind=slice(start,end);sl=slice(10*start,min(len(raw),end*10))
                after=[round(e['time_s']*500)-o for e in x['contacts'] if e['kind']=='liftoff_committed' and round(e['time_s']*500)>=o+b]
                r['terminal_window']=dict(control_ticks=end-start,observed_four=int(on[wind].all(1).sum()),
                    stance_confirmed_four=int(prev[wind].sum()),opportunities=int(ok[wind].sum()),
                    no_active_ticks=int((tr[wind,15]==0).sum()),ramp_complete_ticks=int((transfer[wind]>=1.-1.e-10).sum()),
                    reference_xy=tr[wind,9:11].mean(0),observed_xy=tr[wind,6:8].mean(0),mean_force_N=raw[sl].mean(0),
                    last_lift_ms=(after[-1]-b)*2 if after else None,lifts_in_window=sum(start<=j<end for j in after))
    plans=packet(f/'w55-f','w62-horizons-*.npz',['time','contact','planned_force','feet','normal_upper_N','reference'])
    if plans:
        tm,ct,force,feet,limits,refplan=plans
        t=np.rint(tm*500).astype(int)-o
        arrays.update(mpc_times=t,mpc_contacts=ct,mpc_f0=force[:,0],mpc_f=force,mpc_feet=feet,mpc_limit=limits,mpc_ref=refplan)
        # First fictitious loss in an uninterrupted true four-foot interval.
        # Require the entire +75..100ms slice to lie strictly inside the observed hold.
        hold_end=min(b if release else n,len(raw)//10)
        j=(t>=a)&(t+50<hold_end)&(ct[:,0].all(1))&(ct[:,3].sum(1)==2)
        r['predicted_lift_opportunities']=int(j.sum())
        r['planned_two_real_four']=sum(bool(np.all(raw[q*10+374:q*10+500]>=.1*y['mass']*9.81)) for q in t[j])
        r['plan_count']=len(tm)
    if sp.get('group') in ('P2','P2R'):
        r['coupled']=p2_inputs(f,x,y,bits,arrays,arm,card,o,raw,chain)
        r['passed_entry_gate']=bool(y['pre200_moving'])
        r['registered_restart']=x.get('restart') if release else None
        r['without_entry_gate']=bool(x.get('restart') and r['coupled']['inherited_preserved'] and
            (card=='short_brake' or (x.get('strict_brake_eligible') and x.get('still200')))) if release else None
        if release:
            require(r['registered']==(r['without_entry_gate'] and r['passed_entry_gate']),'P2 admission gate discrepancy')
        if not release:r.update(registered=None,hold_success=x.get('hold_success'))
    pw=packet(f,'actuation-*.npz',['signal'])
    if pw:
        act=pw[0].astype(float)
        require(len(act)==len(raw) and np.array_equal(raw.astype('f4'),act[:,27:37:3]),'actuation vs measured force')
        require(np.max(abs(act[:,0]*5000-o*10-np.arange(1,len(raw)+1)))<.1,'actuation clock mismatch')
        power=act[:,1:13]*act[:,13:25]
        proxy=(np.linalg.norm(act[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)*(raw>=1.)).sum(1)
        if x.get('work_J') is not None:require(abs(np.abs(power).sum()/5000-x['work_J'])<1.e-4,'work divergence')
        for name,lo,hi in [('hold',a*10,b*10 if release else len(raw)),('post',b*10,len(raw))]:
            if lo>=len(raw) or (name=='post' and not release):continue
            w=power[lo:hi];fseg=raw[lo:hi]
            r[name]=dict(positive_J=w.clip(min=0).sum()/5000,negative_J=w.clip(max=0).sum()/5000,
                         absolute_J=np.abs(w).sum()/5000,foot_travel_1N_mm=proxy[lo:hi].sum()/5,
                         peak_N=fseg.max(),observed_ms=len(w)/5)
            if mask is not None:
                m=mask[lo:hi];want=MASKS.get(sp.get('medium',sp.get('footprint')))
                r[name].update(soft_fraction=m.mean(0),mask_match_fraction=(m==want).all(1).mean() if want is not None else None,
                               soft_loaded_ms=((fseg>=1.)&m).sum(0)/5,loaded_ms=(fseg>=1.).sum(0)/5)
    if n>=b and len(raw)>=b*10:
        end=b if release else min(n,len(raw)//10)
        vel=norm(tr[a:end,6:8]);rot=norm(omega[a:end]);ref=norm(tr[a:end,9:11])
        still=(vel<=.05)&(rot<=.35)
        tau=confirm(still,101)
        endfz=raw[10*end-1000:10*end]
        r.update(last100_still=still[-100:].all(),last101_still=still[-101:].all(),
           ref_eligible=bool((ref[-101:]<=.05).all() and (np.abs(tr[end-101:end,11])<=.35).all()),
           still_first_confirmation_ms=None if tau is None else 2*tau,max_brake_mm=norm(tr[a:end,3:5]-tr[a,3:5]).max()*1000.,
           end200_min_N=endfz.min(),end200_4BW10_fraction=np.mean((endfz>=.1*y['mass']*9.81).all(1)),
           end200_min_20ms_N=endfz.reshape(-1,100,4).mean(1).min())
        if mask is not None:
            r['end200_soft']=mask[10*end-1000:10*end].mean(0)
        if release and n>b:
            r['still_including_release']=bool(np.all(norm(tr[b-100:b+1,6:8])<=.05) and np.all(norm(omega[b-100:b+1])<=.35))
    if release and n>b and sp.get('group') not in ('P3','P3U','P3F'):
        sign=-1 if sp['route']=='reverse' else 1
        speed=sign*tr[b:,6];delta=sign*(tr[-1,3]-tr[b,3])
        slow=confirm(speed>=.05,51)
        fast=confirm((speed>=.10)&(np.arange(len(speed))*2>=chain['load2_ms']),51) if chain['fresh_pair'] else None
        post=raw[b*10:]
        r.update(signed_progress_last_sample_m=delta,recovery_05_ms=None if slow is None else slow*2,
                 recovery_after_load_10_ms=None if fast is None else fast*2,
                 post_last200_mean_mps=speed[-100:].mean() if len(speed)>=100 else None)
        if len(post)>4000:
            tick=confirm((post[4000:]>=1).sum(1)<2,21)
            r['support_warning_ms']=None if tick is None else 800+(tick+1)/5.
        if x.get('directed_progress_m') is not None and completed:
            require(abs(delta-x['directed_progress_m'])<.02,'final signed progress mismatch')
        if lifts:
            at_lift=b+lifts[0]['lift_ms']//2
            r['after_lift_last_sample_m']=sign*(tr[-1,3]-tr[at_lift,3])
            r['progress_before_first_lift_mm']=1000*sign*(tr[at_lift,3]-tr[b,3])
            r['signed_speed_after_command_ms']=None
            if first_cmd is not None:
                ix=confirm((speed>=.05)&(np.arange(len(speed))*2>=first_cmd),51)
                r['signed_speed_after_command_ms']=None if ix is None else 2*ix
        r['speed_before_any_lift']=bool(slow is not None and (not lifts or 2*slow<lifts[0]['lift_ms']))
    if not legacy and sp.get('group')=='P1':
        recompute=dict(completed=completed,hold_violation=not chain['no_new_actions'],
             pair_ok=chain['physical_pair'],first_lift_ms=r['first_lift_ms'],first_recommit_ms=first_cmd,
             still200=r.get('last101_still'),strict_brake_eligible=r.get('ref_eligible'),recovered100_ms=r.get('recovery_05_ms'))
        if completed:
            require(abs(r['signed_progress_last_sample_m']-x['directed_progress_m'])<.02,'terminal displacement')
            safe=hard.get('bad_ticks')==0 and hard.get('samples')==n and chain['no_new_actions'] and x['input_margin_rad']>=0
            bound=all(q.get('commit_tick') is not None and q['commit_tick']>=b+o for q in x['contacts']
               if q['kind']=='liftoff_committed' and round(q['time_s']*500)>=b+o)
            restart=bool(safe and chain['physical_pair'] and bound and x['additional_after_first_m']>=.10
                         and x['directed_progress_m']>=.10 and r['recovery_05_ms'] is not None)
            recompute.update(safety_complete=safe,restart=restart,success=bool(restart and
                     (card=='short_brake' or r['ref_eligible'] and r['last101_still'])))
        else:recompute['success']=False
        r['receipt_mismatches']={k:[x.get(k),v] for k,v in recompute.items() if k in x and x[k]!=v}
        r['strict_restart']=bool(completed and chain['no_new_actions'] and chain['all_bound'] and chain['fresh_pair']
            and r.get('verified_input_margin',r.get('input_margin',-1))>=0 and r.get('hard_ticks')==0 and r.get('hard_samples')==n
            and r.get('recovery_after_load_10_ms') is not None and r.get('signed_progress_last_sample_m',-1)>=.10
            and r.get('after_lift_last_sample_m',-1)>=.10)
        r['strict_success']=bool(r['strict_restart'] and (card=='short_brake' or (r['ref_eligible'] and r['last101_still'])))
    return r,arrays

def assess(folder,legacy=False):
    snapshot=(folder/'status.json').read_bytes()
    status=json.loads(snapshot)
    out=dict(path=str(folder),state=status['status'],status_sha=sha(snapshot),spec=status['spec'],
             planned=status['planned'],rows={},comparisons=[],issues=[],at=now(),reason=status.get('reason'))
    if not (folder/'parent.json').is_file():return out
    p=folder/'parent.json';parent=read(p);ph=sha(p.read_bytes())
    require(parent['spec']==status['spec'],'parent spec mismatch')
    out['parent_hash']=ph;out['entry']=parent_state(folder,parent)
    cache={}
    for name,row in status['rows'].items():
        try:
            result,signals=inspect_branch(folder/name,parent,ph,row,legacy)
            out['rows'][name]=result
            cache[name]=signals
        except Exception:
            out['issues'].append(dict(branch=name,error=traceback.format_exc()))
    for l,r in itertools.combinations(cache,2):
        a,b=out['rows'][l],out['rows'][r]
        same_arm=a['arm']==b['arm']
        if same_arm and status['spec'].get('group') in ('P3','P3U','P3F'):continue # yaw commands differ from onset
        if same_arm or a['card']==b['card']:
            notice_pair={a['arm'],b['arm']}=={'notice50','edge'}
            rel=compare(cache[l],cache[r],same_arm or notice_pair)
            if same_arm and {a['card'],b['card']}=={'hidden_hold','hidden_hold_impulse'}:
                base,disturbed=(l,r) if a['card']=='hidden_hold' else (r,l)
                rel['disturbance']=disturbance_pair(cache[base],cache[disturbed],status['spec'])
            out['comparisons'].append(dict(left=l,right=r,same_arm=same_arm,notice_vs_edge=notice_pair,**rel))
    return out

def collect(src,ids,legacy):
    parents=[]
    for i in ids:
        folder=src/f'parent-{i:02d}'
        if not (folder/'status.json').is_file():parents.append(dict(path=str(folder),state='no_receipt'));continue
        try:parents.append(assess(folder,legacy))
        except Exception:parents.append(dict(path=str(folder),state='error',issues=[dict(error=traceback.format_exc())]))
    return dict(captured=now(),root=str(src),parents=parents,legacy=legacy)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inp=parser.add_mutually_exclusive_group(required=True)
    inp.add_argument('--remote',help='12-hex D57 frozen source prefix')
    inp.add_argument('--local',type=Path)
    inp.add_argument('--r2-reference',action='store_true')
    parser.add_argument('--group',choices=['P1','P2','P2R','P3','P3U','P3F','P4'],default='P1')
    parser.add_argument('--parents',nargs='+',type=int)
    parser.add_argument('--output',type=Path)
    arg=parser.parse_args()
    ids=arg.parents or (list(range(1,15)) if arg.group=='P2R' else list(range(12 if arg.r2_reference else 16 if arg.group in ('P2','P4') else 8)))
    source=Path(__file__).read_bytes()
    if arg.local:out=collect(arg.local,ids,False)
    else:
        if arg.r2_reference:
            root='/root/autodl-tmp/MCP-RL-p03-7c5c693060fe';folder=root+'/work/p03/IROS-R2'
        else:
            require(re.fullmatch('[a-f0-9]{12}',arg.remote),'invalid source prefix')
            root='/root/autodl-tmp/MCP-RL-p04-'+arg.remote
            folder=root+'/work/p04/'+('P2' if arg.group=='P4' else arg.group)
        payload=b'SERVER=True\n'+source+f"\nprint(json.dumps(collect(Path({folder!r}),{ids!r},{arg.r2_reference!r}),default=json_type,allow_nan=False,separators=(',',':')))\n".encode()
        sh=f"export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 16 {root}/work/envs/d57/bin/python -B -"
        proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',sh],input=payload,stdout=subprocess.PIPE,check=True)
        out=json.loads(proc.stdout)
    out['script_sha']=sha(source)
    dest=arg.output or Path(__file__).with_name('r2_reference.json' if arg.r2_reference else arg.group+'_checked.json')
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,default=json_type,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    tmp.replace(dest)
    failures=0
    for p in out['parents']:
        bad=p.get('issues',[]);failures+=len(bad)
        pairs=[v for v in p.get('comparisons',[]) if v['same_arm']]
        print(p['path'].split('/')[-1],p['state'],len(p.get('rows',{})),'rows',sum(v['prefix_pass'] for v in pairs),'/',len(pairs),'prefix checks',len(bad),'errors')
        if bad:print(bad[0])
    if failures:sys.exit(1)
if __name__=='__main__' and not globals().get('SERVER'):main()
