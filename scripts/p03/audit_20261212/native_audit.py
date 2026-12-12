"""python native_audit.py [--full] on the local machine, SSH alias autodl-d57.
Reads settled trajectory receipts, including settled children of a running parent.
No writes, simulation, model loading, or lease mutations on the server.
Use --full to reread every signal; default updates newly closed observations.
"""
import os, sys, json, subprocess, hashlib, io, datetime, itertools, xml.etree.ElementTree as ET
from pathlib import Path

def sha(data): return hashlib.sha256(data).hexdigest()

def local():
    base=Path(__file__).resolve().parent
    out=base/'native_rows.json'
    src=Path(__file__).read_bytes()
    old={}
    if '--full' not in sys.argv and out.exists():
        d=json.loads(out.read_bytes())
        if d['script']==sha(src):
            old={p['key']:p for p in d['groups'] if p.get('state')=='complete' and not p.get('errors')}
    payload='server=True\nknown='+repr({k:v['status_hash'] for k,v in old.items()})+'\n'
    sh='cd /root/autodl-tmp && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && nice -n 16 MCP-RL-p03-7c5c693060fe/work/envs/d57/bin/python -B -'
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',sh],
                     input=payload.encode()+src,stdout=subprocess.PIPE,check=True)
    d=json.loads(r.stdout);d['script']=sha(src)
    d['groups']=[old[g['key']] if g.get('reuse') else g for g in d['groups']]
    for t in ('R1','R2','R3'):
        items=[q for q in d['groups'] if q['key'][:2]==t]
        print(t,len(items),'parents,',sum(len(q['rows']) for q in items),'children,',sum(len(q.get('errors',[])) for q in items),'errors')
        for q in items:
            if q.get('errors'):print(q['key'],q['errors'][:1])
    assert len(d['groups'])>=len(old), 'remote sources disappeared'
    tmp=out.with_suffix('.partial')
    tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
    tmp.replace(out)

if not globals().get('server'):
    local()
    sys.exit()

import numpy as np
import traceback

def read(f): return json.loads(f.read_bytes())
def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def first(a):
    z=np.flatnonzero(a)
    return int(z[0]) if z.size else None
def confirm(a,n):
    # Earliest n-sample run, returning the last sample index.
    v=np.r_[0,np.cumsum(a,dtype=np.int32)]
    j=first(v[n:]-v[:-n]==n)
    return None if j is None else j+n-1
def maxrun(a):
    idx=np.flatnonzero(np.diff(np.r_[False,a,False].astype(int)))
    return int((idx[1::2]-idx[::2]).max(initial=0))
def digest(*arr):
    h=hashlib.sha256()
    for x in arr:
        h.update(repr(x.shape).encode())
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def firstdiff(u,v,factor):
    n=min(len(u),len(v));k=first(np.any(u[:n]!=v[:n],axis=1))
    return None if k is None else (k+int(factor==10))*2/factor
def commands(p):
    fields=['mapped_u','event_mode','confirmed_contact','observed_contact','transfer_fraction','time']
    blocks=[]
    for f in sorted((p/'w55-f').glob('control-*.npz')):
        with np.load(f) as z: blocks.append([z[k] for k in fields])
    return list(map(np.concatenate,zip(*blocks)))
legs=['FL','FR','RL','RR']
boxes={}
def xml(case):
    if case not in boxes:
        f=Path('MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')/('w59-b3-'+case.lower()+'-original-e30-a01/model/G1-project-go2.xml')
        g=ET.parse(f).findall('./actuator/general')
        names=[u.attrib['name'] for u in g]
        box=np.array([list(map(float,u.attrib['ctrlrange'].split())) for u in g])
        assert len(names)==12
        boxes[case]=names,box,sha(f.read_bytes())
    return boxes[case]

def detail(x):
    err=str(x.get('error'))
    for t,v in [('primal infeasible','primal_infeasible'),('maximum iterations','iteration_limit'),('perturbed input out of bounds','pre_step_bounds')]:
        if t in err:return v
    return x['stop']

def audit(p,h,parent,s,t):
    x=read(p/'result.json'); sp=parent['spec'];o=parent['stamp']['ticks']
    a,b=[j-o for j in x['window']]
    assert a==sp['phase_tick'] and h==x['parent_sha256'] and s['steps']==x['steps']
    data=(p/'signals.npz').read_bytes()
    assert sha(data)==x['clock_sha256']
    with np.load(io.BytesIO(data)) as z:
        tr=z['trace'];fz=z['raw_fz']
        if t=='R2':
            omega=z['omega_world'];ctrl=z['applied_ctrl'];ext=z['external']
            k=np.arange(len(ext))
            assert np.array_equal(ext,np.c_[(k>=a)&(k<b),k==b,(k==b-25)&(x['arm']=='oracle')])
    with np.load(p/'trajectory.npz') as z: traj=z['control']
    if t=='R1':omega=traj[:,23:26]
    assert np.array_equal(tr[:,0],o+np.arange(len(tr))) and len(fz)==x['steps'] and len(tr)>b
    assert np.array_equal(tr[:,1].astype(bool),(tr[:,0]>=o+a)&(tr[:,0]<o+b))
    assert np.array_equal(tr[:len(traj),6:8].astype(np.float32),traj[:,20:22])
    names,box,hashxml=xml(sp['case'])
    u,mode,confirmed,observed,transfer,times=commands(p)
    assert np.array_equal(np.rint(times*500),o+np.arange(len(times)))
    u[:,[0,3]]+=np.array([sp['bias_rad'],-sp['bias_rad']])
    k=len(traj)
    assert np.array_equal(u[:k].astype(np.float32),traj[:,38:50])
    if t=='R2':assert np.array_equal(ctrl,u[:len(ctrl)])
    slack=np.minimum(u-box[:,0],box[:,1]-u)
    worst=np.unravel_index(slack.argmin(),slack.shape)
    # B0 requires previous confirmed and stance, current observed, and free choice.
    ok1=((mode[:-1]=='stance')&confirmed[:-1]).all(1)
    ok2=observed[1:].all(1)
    ready=np.r_[False,ok1 & ok2 & (tr[1:len(mode),15]==0)]
    entry=first(ready[b:])
    if entry is not None: entry*=2
    norm=lambda z:np.linalg.norm(z,axis=1)
    speed=norm(tr[:,6:8]); tilt=norm(omega)
    route=sp['route']
    if route=='forward':progress=tr[:,3];signed=tr[:,6]
    else:
        d=np.asarray(parent['home'])[:2]-tr[:,3:5]
        progress=-norm(d);signed=np.sum(d*tr[:,6:8],axis=1)/np.maximum(-progress,1.e-9)
    r=dict(name=p.name,arm=x['arm'],variant=p.name.split('-')[0],ms=(b-a)*2,
           steps=len(fz),parent_hash=h,signal_hash=x['clock_sha256'],result_hash=sha((p/'result.json').read_bytes()),
           same_prefix=s.get('same_prefix'),pre_hash=digest(u[:a],fz[:10*a],tr[:a]),
           execution=digest(u[:k],fz,tr),registered=bool(s.get('success')),completed=x['completed'],
           termination=detail(x),terminal_ms=(len(fz)-10*b)/5,bad_ticks=x['hard']['bad_ticks'],hard_rows=x['hard']['rows'],
           first_cmd=x['first_recommit_ms'],first_lift=x['first_lift_ms'],ready=entry,
           before200_moving=speed[a-100:a].min()>=.05,entry_speed=speed[a],
           signed_entry_min=signed[a-100:a].min(),signed_entry_mean=signed[a-100:a].mean(),signed_entry_max=signed[a-100:a].max(),
           signed_entry_at_a=signed[a],motion_101=bool(speed[a-100:a+1].min()>=.05),
           still_101=bool(speed[b-100:b+1].max()<=.05 and tilt[b-100:b+1].max()<=.35),
           soft200=traj[b-100:b,-5:-1].mean(0).tolist(),post_soft=traj[b:,-5:-1].mean(0).tolist(),
           vref_before=norm(tr[a-1:a,9:11])[0],xyref_end=norm(tr[b-1:b,9:11])[0],
           yawref_end=tr[b-1,11],yaw_change_deg=np.degrees(np.unwrap(tr[a:b+1,8])[-1]-tr[a,8]),
           brake_mm=1000*norm(tr[a:b+1,3:5]-tr[a,3:5]).max(),pause_active=bool(tr[a,15]),
           observed_progress=x['net_progress_m'],after_lift=x['additional_after_first_m'],
           work=x['work_J'],slip=x['slip_m'],deferred=sum(q['defer'] for q in x['decisions']),
           checked=len(x['decisions']),negative_ctrl_ticks=(slack[:k].min(1)<0.).sum(),min_applied_slack=slack[:k].min(),
           min_candidate_slack=slack.min(),worst_actuator=names[worst[1]],worst_bias=sp['bias_rad'] if worst[1] in (0,3) else 0.,
           last_candidate_rejected=len(u)>k,negative_post_1e10=(slack[:k].min(1)<-1e-10).sum(),
           ramp_at_release=transfer[b-1],transfer_complete_ms=np.sum(transfer[a:b]>=1.-1e-10)*2,
           last200_b0_available=ready[b-100:b].sum(),last200_obs4=observed[b-100:b].all(1).sum(),
           after_four_observed=observed[b:].all(1).sum(),after_latched=ok1[b-1:].sum())
    for n in (50,100):
        tail=fz[(b-n)*10:b*10]
        v=speed[b-n:b];w=tilt[b-n:b]
        r['end'+str(n*2)]=dict(v=v.max(),omega=w.max(),xy=v.max()<=.05,
            still=v.max()<=.05 and w.max()<=.35,floor=tail.min(),min_mean=tail.mean(0).min(),
            frac_4N1=(tail>=1.).all(1).mean(),frac_4BW10=(tail>=.1*parent['mass']*9.81).all(1).mean(),
            max_loss_1N_ms=max(max(0,maxrun(v<1.)-1) for v in tail.T)/5,
            max_loss_10BW_ms=max(max(0,maxrun(v<.1*parent['mass']*9.81)-1) for v in tail.T)/5,
            ref_v=norm(tr[b-n:b,9:11]).max(),ref_yaw=np.max(np.abs(tr[b-n:b,11])),
            ref_yaw_min=np.min(tr[b-n:b,11]),ref_yaw_max=np.max(tr[b-n:b,11]),
            min_integrated_Ns=tail.sum(0).min()/5000,frac_4BW05=(tail>=.05*parent['mass']*9.81).all(1).mean(),
            min_avg_20ms_N=tail.reshape(-1,100,4).mean(1).min())
    if t=='R2':
        for n in [100,200]:
            assert r['end'+str(n)]['still']==x['last_'+str(n)+'ms']['xy_and_angular_still']
        chunks=[]
        for f in sorted(p.glob('actuation-*.npz')):
            with np.load(f) as z: chunks.append(z['signal'])
        act=np.concatenate(chunks).astype(float)
        assert np.array_equal(act[:,27:37:3],fz.astype('f4')) and np.max(np.abs(act[:,0]*5000-o*10-np.arange(1,len(fz)+1)))<.1
        work=np.sum(np.abs(act[:,1:13]*act[:,13:25]),axis=1)/5000
        slip=(np.linalg.norm(act[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)*(fz>=1.)).sum(1)/5000
        assert abs(work.sum()-x['work_J'])<1.e-4
        for label,u0,u1 in [('hold',a*10,b*10),('tail',(b-100)*10,b*10),('post',b*10,len(fz))]:
            r[label+'_J']=work[u0:u1].sum();r[label+'_1N_mm']=1000*slip[u0:u1].sum()
        r['post_peak_N']=fz[b*10:].max()
        if sp['parent']==1 and x['duration']=='long':
            r['profile']=[] # 10 ms bins, prior 0.4s through 0.3s after release
            for j in range(b-200,b+150,5):
                v=fz[10*j:10*(j+5)]
                r['profile'].append([2*(j-b),*np.round(v.mean(0),3),round(transfer[j],3),
                      round(1000*speed[j],3),int(ready[j:j+5].sum())])
    # Verify fresh commit, unload, touchdown and at least 40ms bearer per diagonal.
    contact=[json.loads(w) for w in (p/'w55-f/contact-events.jsonl').read_bytes().splitlines() if w]
    lifts=[q for q in contact if q['kind']=='liftoff_committed' and round(q['time_s']*500)>=o+b]
    cmds=[q for q in x['commits'] if round(q['t']*500)>=o+b]
    touch={q['target_event_id']:q for q in contact if q['kind']=='actual_touchdown'}
    entering_lifts=[q for q in contact if q['kind']=='liftoff_committed' and round(q['time_s']*500)<o+a]
    if entering_lifts:
        last=entering_lifts[-1]
        r.update(entry_lift_ms=round(last['time_s']*1000)-2*(o+a),
                  scheduled_touch_ms=round(last['fixed_touchdown_s']*1000)-2*(o+a),
                  entry_touch_ms=[round(touch[k]['time_s']*1000)-2*(o+a) if k in touch else None for k in last['target_event_ids']])
    r['first_three_cmds']=[dict(ms=round(c['t']*1000)-2*(o+b),pair=c['pair']) for c in cmds[:3]]
    r['first_three_lifts']=[dict(ms=round(c['time_s']*1000)-2*(o+b),legs=c['legs']) for c in lifts[:3]]
    logs=[c for c in read(p/'b0-decisions.json') if round(c['time_s']*500)>=o+b]
    swings=read(p/'b0-swings.json')
    assert len(cmds)==len(logs) and all(abs(c['t']-v['time_s'])<1.e-9 and c['pair']==v['pair'] for c,v in zip(cmds,logs))
    r['b0_decisions_sha']=sha((p/'b0-decisions.json').read_bytes());r['b0_swings_sha']=sha((p/'b0-swings.json').read_bytes())
    assert (2*(round(cmds[0]['t']*500)-o-b) if cmds else None)==r['first_cmd']
    # Audit each lift separately even if a previous interval had no action.
    # A later command must not be assigned to an earlier swing.
    prior=b-1
    broken=[]
    for j,l in enumerate(lifts):
        at=round(l['time_s']*500)-o
        pair=[legs.index(q) for q in l['legs']]
        candidates=[q for q in cmds if prior<round(q['t']*500)-o<=at]
        actions=[q for q in swings if round(q['time_s']*500)-o==at]
        assert len(actions)==2 and set(pair)==set(q['leg'] for q in actions)
        assert all((q['mode'] is None)==(not candidates) for q in actions)
        if len(candidates)!=1 or set(candidates[0]['pair'])!=set(pair) or at+o-round(candidates[0]['t']*500)<35:
            broken.append(dict(index=j+1,ms=2*(at-b),legs=l['legs'],num_commands=len(candidates),
                               b0_modes=[q['mode'] for q in actions],
                               decision_active=bool(tr[at,15]),ready=l['handover']['ready']))
        prior=at
    r.update(broken=broken,post_lifts=len(lifts),post_commits=len(cmds))
    checks=[]
    for j,l in enumerate(lifts[:2]):
        pair=[legs.index(q) for q in l['legs']]
        at=round(l['time_s']*500)-o
        c=cmds[j] if j<len(cmds) else None
        good=bool(c and c['option']==0 and set(c['pair'])==set(pair) and at+o-round(c['t']*500)>=35 and l['handover']['ready'])
        times=[]
        for leg,q in zip(pair,l['target_event_ids']):
            if q not in touch: good=False;continue
            assert touch[q]['legs']==[legs[leg]]
            end=round(touch[q]['time_s']*5000)-10*o
            times.append(end)
            good &= confirm(fz[at*10:end-1,leg]<1.,21) is not None
        done=None
        if len(times)==2:
            upper=round(lifts[j+2]['time_s']*5000)-o*10-1 if j+2<len(lifts) else len(fz)
            start=max(times)
            pos=confirm((fz[start-1:upper][:,pair]>=.1*parent['mass']*9.81).all(1),201)
            if pos is not None: done=(start+pos-b*10)/5.
        assert done==x['post_release_pair_events'][j]['confirmed_load_ms']
        checks.append((pair,good and done is not None,done))
    both=len(checks)==2 and set(checks[0][0]).isdisjoint(checks[1][0]) and all(q[1] for q in checks)
    r['two_loads']=both
    # Exploratory warning suggested by R3; deliberately use the same start time and
    # force threshold for all methods and trials, including censored branches.
    window=fz[(b+400)*10:]
    low=(window>=1.).sum(1)<2
    loss=confirm(low,21)
    r['warning_after800_ms']=None if loss is None else 800+(loss+1)/5.
    r['warning_lead_ms']=None if loss is None or x['completed'] else (len(window)-loss-1)/5.
    r['longest_low_after800_ms']=max(0,maxrun(low)-1)/5.
    r['warning_exposure_ms']=len(window)/5.
    r['load2_ms']=checks[1][-1] if both else None
    v=confirm((signed[b:]>=.10)&(np.arange(len(signed)-b)*2>=checks[1][-1]),51) if both else None
    r['recovered_ms']=2*v if v is not None else None
    r['joint']=bool(r['registered'] and r['completed'] and r['same_prefix'] and both and r['observed_progress']>=.10)
    r['strict']=bool(r['joint'] and v is not None and r['end200']['still'] and r['before200_moving'])
    r['quality']=r['strict'] and r['end200']['floor']>=.1*parent['mass']*9.81
    r['linked_joint']=r['joint'] and not broken
    r['linked_quality']=r['quality'] and not broken and r['min_applied_slack']>=0.
    if x['completed']:assert abs(progress[-1]-progress[b]-r['observed_progress'])<.02
    return r,(u[:k],fz,tr,transfer)

def run():
    d=dict(start=now(),groups=[],queue={},scripts={},xml={})
    folders={'R1':'8241ebccf343','R2':'7c5c693060fe','R3':'4743dd0447db'}
    for t,suffix in folders.items():
        root=Path('MCP-RL-p03-'+suffix)
        fname={'R1':'iros_native','R2':'iros_r2','R3':'r3_turn'}[t]
        d['scripts'][t]=sha((root/'scripts/p03'/(fname+'.py')).read_bytes())
        q=read(root/'work/p03'/('IROS-queue' if t=='R1' else t+'queue')/'status.json')
        d['queue'][t]={k:{z:v.get(z) for z in ('state','reason','previous')} for k,v in q['rows'].items()}
    snapshots=[(p,p.read_bytes()) for p in sorted(Path('.').glob('MCP-RL-p03-*/work/p03/IROS-R?/parent-*/status.json'))]
    d['captured']=now()
    for p,raw in snapshots:
        s=json.loads(raw);sp=s['spec'];n=sp['parent'];t=p.parts[-3][-2:]
        key=t+'-'+str(n).zfill(2)
        if known.get(key)==sha(raw):
            d['groups'].append(dict(key=key,reuse=True));continue
        g=dict(key=key,state=s['status'],status_hash=sha(raw),spec=sp,folder=str(p.parent),rows=[],errors=[])
        d['groups'].append(g)
        if t=='R3':
            g['matched']=s['matched'];g['checks']={k:v['equal'] for k,v in s['proof']['checks'].items()}
            for k,x in s['rows'].items():
                r={z:x.get(z) for z in ['completed','success','net_progress_m','min_input_margin_rad','strict_negative_rows','action_changed','stable_continuation','post_cut_lifts','after_cut_progress_m','work_J','slip_m']}
                r.update(arm=k,termination=detail(x),stop=x['stop'])
                if k!='original':
                    r['cmd_changed_ms']=x['changes']['applied']['first_above_1e_minus_9_ms']
                    r['bad_ticks']=x['hard']['bad_ticks']
                g['rows'].append(r)
            continue
        pp=p.parent/'parent.json'
        parent=read(pp);h=sha(pp.read_bytes())
        assert parent['spec']==sp
        g.update(mass=parent['mass'],code=parent['identity']['code'])
        bank={}
        for name,src in s['rows'].items():
            try:
                r,T=audit(p.parent/name,h,parent,src,t)
                g['rows'].append(r)
                if t=='R2':bank[name]=T
            except Exception:g['errors'].append([name,traceback.format_exc()])
        if t=='R2':
            g['checks']={}
            for a in ['original','edge','guard','oracle']:
                l='short-'+a;z='long-'+a
                if l in bank and z in bank:
                    cut=sp['phase_tick']+250-25*int(a=='oracle')
                    g['checks'][a]=all(np.array_equal(u[:cut*m],v[:cut*m]) for u,v,m in zip(bank[l],bank[z],(1,10,1,1)))
            g['first_diff']={}
            for duration in ('short','long'):
                for other in ['edge','guard','oracle']:
                    l=duration+'-original';z=duration+'-'+other
                    if l in bank and z in bank:
                        b=sp['phase_tick']+sp['pause_choices_ticks'][duration]
                        g['first_diff'][z]=[round(k-2*b,3) if k is not None else None for k in
                            (firstdiff(u,v,m) for u,v,m in zip(bank[l][:2],bank[z][:2],(1,10)))]
    d['xml']={k:x[-1] for k,x in boxes.items()}
    d['finished']=now()
    print(json.dumps(d,separators=(',',':'),allow_nan=False,default=lambda a:a.item()))
run()
