"""Read-only E08/E09 foot-center kinematics at 50 Hz. No simulator step, training or qualification."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from p03.cmd_stability import feet, runs

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
POOL = BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
E08 = 'd135489f0bcedda1ff91a29215b1af9a01780b9b'
E09 = '339f26553b459efa67700b8da4f29adf2c37d5fd'
SERIES = '47ed6f1f674426c55a61f711eb35c220999ae025'
PLAN = BASE/('MCP-RL-p03-'+SERIES[:12])/'work/p03/rigid-series/plan.json'
XML = BASE/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
LEGACY = '61caac808d382a5f5fdfef62c2000533bf2f4fa5e9640e9ba3e9487eae1d0f22'
LEGS = ('FL','FR','RL','RR')
LEVELS = (1,2,5,10,15,20)
RULES = dict(
    timing='50 Hz post-integration samples. [a-51:a] before stop and [b-1:b+50] after cue give 51 positions and 50 increments.',
    common='Identical legacy matrix. Analysis from 1 to 12 s, plus matched 1 s windows beginning at 1, 3, 6, 9 s. No cross-seed causal pairing.',
    clearance='World sphere-center z minus 22 mm. Strictly greater than each reported threshold. All-four means each at least once, not necessarily simultaneous.',
    proximity='Adjacent xy distances with BOTH heights <1 mm, summed per foot then averaged over four feet. Also <=1 mm separately.',
    motion='Position increments along integrated requested heading. Velocity integral and requested travel reported independently. Progress fraction undefined on stops.',
    sustained='At least three consecutive samples strictly above threshold, spanning at least 40 ms. Bounded excursion requires an entry and an exit within the window.',
    phase='Exclusive elevated diagonal: both members >5 mm, both opposite feet <=1 mm, at least three observations. Count switches of diagonal identity. Policy phase is the 2.4 Hz reference, not measured gait.',
    limitations='No force or contact-state measurement. Near-plane translation includes rolling and estimation error. No inference of loaded slip, weight transfer or intersample support.',
    denominator='All scheduled worlds retained. Statistics use only complete episodes. Missing cases do not count as clean motion.')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def inputs(kind,arm,seed,epoch):
    check(sha(PLAN)=='69d13e85713a1bae614fa7f7cc7e7070d636947b5b3ae94cec14f67f05cad463','plan identity')
    graph = read(PLAN)
    train = f'P03-dev-{kind}-{arm}-{seed}'
    check(kind in ('E08','E09') and epoch in (128,512) and train in graph and graph[train]['train'],'unknown run')
    inline = kind=='E08' and epoch==512
    original = train if inline else f'P03-dev-{kind}eval-{arm}-{seed}-{epoch}'
    spec = graph[original]
    revision = E08 if inline else SERIES if kind=='E08' else E09
    check(spec['rev']==revision and (inline or spec['depends']==train and spec['step']==epoch),'wrong owner')
    ticket = POOL/(original+'.json')
    lease = read(ticket)
    tree = BASE/('MCP-RL-p03-'+revision[:12])
    check(lease['state']=='ended' and lease['exit_code']==0 and lease['job']==original and lease['runtime']==str(tree)
          and lease['command'][1:]==['-B','-u','-m',spec['module'],*spec['args']],'evaluation lease')
    path = tree/'work/p03'/original
    receipt = path/('assessment.json' if inline else 'summary.json')
    r = read(receipt)
    source = r['source'] if kind=='E08' else r['source_files']['source']
    ck = BASE/('MCP-RL-p03-'+graph[train]['rev'][:12])/'work/p03'/train/f'update-{epoch:06d}.pt'
    check(r['ok'] and source==revision and r['seed']==seed and r.get('arm',r.get('name'))==arm and
          r.get('checkpoint_update',512)==epoch and r['checkpoint']==sha(ck),'receipt provenance')
    if kind=='E09':
        panels = {k:(path/(k+'.npz'),r['panels'][k]) for k in ('legacy','commands')}
    else:
        panels = {'legacy':((path/'evaluation' if inline else path)/'evaluation.npz',r)}
    return panels,dict(owner=original,ticket_sha256=sha(ticket),checkpoint_sha256=r['checkpoint'],
                       owner_source=source,receipt_sha256=sha(receipt))


def xml_model():
    import mujoco as mj
    check(sha(XML)=='31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a','robot identity')
    m = mj.MjModel.from_xml_path(str(XML))
    ids = [m.body(s+'_foot').id for s in LEGS]
    shapes = [m.geom(s).id for s in LEGS]
    check(ids==[5,9,13,17] and np.array_equal(m.geom_bodyid[shapes],ids) and
          np.allclose(m.geom_size[shapes,0],.022) and np.allclose(m.geom_pos[shapes],0.),'sole geometry')
    check(abs(float(m.geom('floor').pos[2]))<1e-10,'floor datum')
    return mj,m,mj.MjData(m),ids


def fk(q,model):
    # Independent XML reference on EVERY scored pose, no mj_step or contact solve.
    mj,m,d,ids = model
    ref = np.empty((len(q),4,3))
    for i,row in enumerate(q):
        d.qpos[:] = row
        mj.mj_normalizeQuat(m,d.qpos)
        mj.mj_kinematics(m,d)
        ref[i] = d.xpos[ids]
    approximate = feet(q.astype(float))
    worst = float(np.max(abs(approximate-ref)))
    check(worst<1e-9,'cmd_stability.feet does not reproduce model')
    return ref,worst


def window(points,body,vel,request,heading,phase):
    # Geometry has one leading sample. All rate and command rows refer to interval ends.
    check(len(points)==len(request)+1,'window endpoints')
    h = points[:,:,2]-.022
    ds = np.linalg.norm(np.diff(points[:,:,:2],axis=0),axis=2)
    low = (h[:-1]<.001)&(h[1:]<.001)
    eq = (h[:-1]<=.001)&(h[1:]<=.001)
    close = (ds*low).sum(0)*1e3
    c,s = np.cos(heading),np.sin(heading)
    delta = np.diff(body[:,:2].astype(float),axis=0)
    travel = float((delta[:,0]*c+delta[:,1]*s).sum())
    target = float(.02*request.sum())
    f = vel[:,0]*c+vel[:,1]*s
    yaw = np.unwrap(np.arctan2(2*(body[:,3]*body[:,6]+body[:,4]*body[:,5]),
                               1.-2*(body[:,5]**2+body[:,6]**2)))
    dt = len(request)*.02
    r = dict(max_clearance_mm=h.max(0)*1e3,min_clearance_mm=h.min(0)*1e3,
        near_travel_mm=close,near_travel_per_foot_mm=float(close.mean()),near_samples=low.sum(0),
        le1_travel_per_foot_mm=float((eq*ds).sum(0).mean()*1e3),total_center_path_mm=ds.sum(0)*1e3,
        all_near_fraction=float(np.all(h<=.001,1).mean()),target_m=target,progress_m=travel,
        position_speed_m_s=travel/dt,velocity_progress_m=float(.02*f.sum()),duration_s=dt,
        commanded_speed_m_s=target/dt,mean_abs_speed_error=float(abs(f-request).mean()),
        side_m=float((-delta[:,0]*s+delta[:,1]*c).sum()),body_path_m=float(np.linalg.norm(delta,axis=1).sum()),
        progress_fraction=travel/target if target>0 else np.nan,
        near_per_advanced_m=float(close.mean()/1000/travel) if travel>=.1*dt else np.nan,
        yaw_change_rad=float(yaw[-1]-yaw[0]),strict_stop=bool(np.all(np.linalg.norm(vel[:,:2],axis=1)<=.05)))
    phase_angle = np.full(4,np.nan)
    phase_r = np.full(4,np.nan)
    for threshold in LEVELS:
        above = h>(threshold/1000.)
        enters = ~above[:-1]&above[1:]
        durations = np.zeros(4,int)
        bounded = np.zeros(4,int)
        for j in range(4):
            seq = runs(above[:,j])
            durations[j] = max((b-a for a,b in seq),default=0)
            bounded[j] = sum(int(a>0 and b<len(above) and b-a>=3) for a,b in seq)
            if threshold==5 and enters[:,j].any():
                z = np.exp(1j*phase[enters[:,j]]).mean()
                phase_angle[j],phase_r[j] = np.angle(z),abs(z)
        r[f'feet_{threshold}mm'] = int(above.any(0).sum())
        r[f'duration_{threshold}mm_ms'] = np.maximum(0,durations-1)*20
        r[f'bounded_{threshold}mm'] = bounded
        r[f'crossovers_{threshold}mm'] = enters.sum(0)
    r.update(policy_phase_at_5mm=phase_angle,phase_resultant=phase_r)
    diagonal = []
    for i,(a,b) in enumerate(((0,3),(1,2))):
        rest = sorted(set(range(4))-{a,b})
        mask = np.all(h[:,[a,b]]>.005,axis=1)&np.all(h[:,rest]<=.001,axis=1)
        diagonal.extend((int(l),i) for l,u in runs(mask) if u-l>=3)
    events = [j for _,j in sorted(diagonal)]
    r.update(diagonal_runs=len(events),diagonal_changes=sum(a!=b for a,b in zip(events,events[1:])),
             diagonal_above10_fraction=float(((h[:,0]>.01)&(h[:,3]>.01)|(h[:,1]>.01)&(h[:,2]>.01)).mean()))
    return r


def stats(x):
    a = np.asarray(x,dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a),p05_p50_p95=np.percentile(a,[5,50,95]).tolist()) if len(a) else None


def summarize(data,mask,detail=False):
    retained = mask&data['full']
    n = int(retained.sum())
    out = dict(scheduled=int(mask.sum()),completed=n,incomplete=int(mask.sum())-n)
    if not n:
        return out
    def get(k):
        return data[k][retained]
    near = get('near_travel_per_foot_mm')
    progress = get('position_speed_m_s')
    moving = progress>=.1
    out.update(no_10mm=int(np.sum(get('feet_10mm')==0)),all4_over_5=int(np.sum(get('feet_5mm')==4)),
        all4_over_10=int(np.sum(get('feet_10mm')==4)),near_travel_per_foot_mm=stats(near),
        moving_at_least_010=int(moving.sum()),moving_no10mm=int(np.sum(moving&(get('feet_10mm')==0))),
        moving_all4_bounded5=int(np.sum(moving&np.all(get('bounded_5mm')>0,axis=1))),
        sustained_diagonal_changes=int(np.sum(get('diagonal_changes')>0)),progress_m=stats(get('progress_m')),
        target_m=stats(get('target_m')),progress_fraction=stats(get('progress_fraction')),
        speed_m_s=stats(progress),near_per_advanced_m=stats(get('near_per_advanced_m')),
        continuously_above10_any=int(np.sum(np.any(get('min_clearance_mm')>10,axis=1))))
    if detail:
        out['thresholds'] = {}
        for k in LEVELS:
            lifted = get(f'feet_{k}mm')
            sustained = (get(f'duration_{k}mm_ms')>=40).sum(1)
            bounded = (get(f'bounded_{k}mm')>0).sum(1)
            out['thresholds'][str(k)] = dict(
                foot_count_0_to_4=np.bincount(lifted,minlength=5).tolist(),
                sustained_count_0_to_4=np.bincount(sustained,minlength=5).tolist(),
                bounded_count_0_to_4=np.bincount(bounded,minlength=5).tolist(),
                sustained_by_leg=(get(f'duration_{k}mm_ms')>=40).sum(0).tolist())
        out['near_mm_by_leg'] = [stats(get('near_travel_mm')[:,i]) for i in range(4)]
        out['p05_p50_p95'] = {k:stats(get(k)) for k in ('le1_travel_per_foot_mm','mean_abs_speed_error',
            'side_m','yaw_change_rad','body_path_m','velocity_progress_m','diagonal_above10_fraction',
            'all_near_fraction','near_samples','phase_resultant')}
        out['continuous_height_above10_ids'] = data['id'][retained][np.any(get('min_clearance_mm')>10,axis=1)].tolist()
        out['stable_while_above10'] = int((get('strict_stop')&np.any(get('min_clearance_mm')>10,axis=1)).sum())
    return out


def collect(x,panel,model):
    pose,q0,vel = x['pose'],x['q0'],x['vel']
    first,why = x['first'],x['reason']
    req,groups,phase = x['request'],x['groups'],x['phases']
    n = len(first)
    check(pose.shape==(600,384,19) and vel.shape==(600,384,18) and req.shape==(600,384)
          and np.array_equal(first==600,why==0) and np.all((first>=0)&(first<=600)),'shape or masks')
    if len(phase)<n:
        check(len(phase)==64 and len(groups)==6,'legacy phase')
        phase = np.tile(phase,len(groups))
    omega = x.get('omega',np.zeros_like(req))
    heading = np.cumsum(omega*.02,axis=0)
    full = first==600
    check(np.isfinite(pose[:,full]).all() and np.isfinite(vel[:,full]).all(),'nonfinite survivors')
    labels = groups[np.arange(n)//(n//len(groups))]
    slots = {}
    check_rows = 0
    max_error = 0.
    for j in range(n):
        paths = [('after1s',50,600)] if panel=='legacy' else []
        if panel=='legacy':
            paths.extend((f'second_{a//50}',a,a+50) for a in (50,150,300,450))
        else:
            if x['stop'][j]>=0:
                a,b = int(x['stop'][j]),int(x['restart'][j])
                paths.extend((('pre',a-50,a),('post',b,b+50),('end200',b-10,b)))
            signed = omega[:,j]
            moves = np.flatnonzero(signed!=0)
            if len(moves):
                i = int(moves[0])
                paths.append(('first_turn',i,i+50))
                other = np.flatnonzero(signed*signed[i]<0)
                if len(other):
                    i = int(other[0])
                    paths.append(('opposite_turn',i,i+50))
        if full[j]:
            pts,err = fk(pose[:,j],model)
            check_rows += len(pts)
            max_error = max(max_error,err)
        for name,i,k in paths:
            check(0<i<k<=600,'window bounds')
            target = slots.setdefault(name,[])
            row = dict(id=j,full=bool(full[j]),group=str(labels[j]),first=int(first[j]),reason=int(why[j]),
                   start=i,end=k,turn_sign=int(np.sign(omega[i:k,j].sum())),
                   command_speed=float(req[i:k,j].mean()))
            if full[j]:
                t = np.arange(i,k)
                row.update(window(pts[i-1:k],pose[i-1:k,j],vel[i:k,j],req[i:k,j],heading[i:k,j],
                                  phase[j]+t*(.02*2.4*2*np.pi)))
                if name=='end200':
                    row['strict_stop'] = bool(np.all(np.linalg.norm(vel[k-11:k,j,:2],axis=1)<=.05))
            target.append(row)
    archive,report = {},{}
    for name,rows in slots.items():
        fields = set().union(*(r.keys() for r in rows))
        tab = {}
        for field in sorted(fields):
            sample = next(r[field] for r in rows if field in r)
            missing = np.zeros_like(sample)
            if field not in rows[0] or not all(field in r for r in rows):
                if np.asarray(sample).dtype.kind=='f':
                    missing = np.full_like(sample,np.nan)
                elif np.asarray(sample).dtype.kind=='i':
                    missing = np.full_like(sample,-1)
            tab[field] = np.asarray([r.get(field,missing) for r in rows])
            archive[name+'__'+field] = tab[field]
        allrows = np.ones(len(rows),bool)
        sub = dict(total=summarize(tab,allrows,True),
            by_group={str(g):summarize(tab,tab['group']==g) for g in np.unique(tab['group'])},
            by_direction={g:summarize(tab,tab['turn_sign']==k) for k,g in [(1,'left'),(-1,'right'),(0,'straight')]},
            by_speed={f'{lo:.2f}-{hi:.2f}':summarize(tab,(tab['command_speed']>=lo)&(tab['command_speed']<hi))
                      for lo,hi in ((0,.12),(.12,.16),(.16,.20),(.20,.25),(.25,.31))})
        report[name] = sub
    return archive,dict(windows=report,completed=int(full.sum()),scheduled=n,FK_checked_poses=check_rows,
                        FK_max_abs_m=max_error,legs=LEGS)


def main(kind,arm,seed,epoch):
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'W61 lease')
    panels,meta = inputs(kind,arm,seed,epoch)
    key = f'P03-dev-feet-{kind}-{arm}-{seed}-{epoch}'
    out = ROOT/'work/p03'/key
    out.mkdir(exist_ok=False,parents=True)
    model = xml_model()
    results = {}
    for panel,(file,receipt) in panels.items():
        check(sha(file)==receipt['artifact_sha256'] and receipt['requested']==384,'evaluation digest')
        with np.load(file,allow_pickle=False) as z:
            x = {k:z[k] for k in ('q0','pose','vel','first','reason','request','phases','groups','omega','stop','restart') if k in z}
        matrix = hashlib.sha256(b''.join(x[k].tobytes() for k in ('q0','request','phases','groups'))).hexdigest()
        if panel=='legacy':
            check(matrix==LEGACY,'unmatched legacy matrix')
        records,stats0 = collect(x,panel,model)
        check(stats0['completed']==receipt['completed'],'completion count')
        output = out/(panel+'.npz')
        np.savez_compressed(output,**records)
        stats0.update(artifact=file.name,source_sha256=receipt['artifact_sha256'],analysis_sha256=sha(output),
                      matrix_sha256=matrix,owner_path=str(file))
        if panel=='commands':
            check(stats0['windows']['pre']['total']['scheduled']==320,'stop population')
            if (arm,seed,epoch)==('track',7321,512):
                anchor = {}
                for name,goal in [('pre',91.86),('post',79.06)]:
                    r = stats0['windows'][name]['total']
                    value = r['near_travel_per_foot_mm']['p05_p50_p95'][1]
                    anchor[name] = dict(no10=r['no_10mm'],all4_over5=r['all4_over_5'],near_mm=value,
                         matches=r['completed']==320 and r['no_10mm']==318 and r['all4_over_5']==0 and abs(value-goal)<.0051)
                ids = records['end200__id']
                anchor['RR'] = {str(j):[float(records['end200__'+k][ids==j,3][0]) for k in
                                        ('min_clearance_mm','max_clearance_mm')] for j in (333,340)}
                stats0['reference_check'] = anchor
        results[panel] = stats0
    summary = dict(id=key,source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                   kind=kind,arm=arm,seed=seed,epoch=epoch,inputs=meta,panels=results,definitions=RULES,
                   XML_SHA256=sha(XML),mujoco=model[0].__version__,new_physics_steps=0,updates=0,
                   ok=True,passed=False,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    tmp = out/'summary.partial'
    tmp.write_text(json.dumps(summary,allow_nan=False,sort_keys=True))
    tmp.replace(out/'summary.json')
    print(json.dumps(dict(id=key,ok=True,passed=False,panels=list(results),
                          reference=results.get('commands',{}).get('reference_check'))))


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
