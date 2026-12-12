"""Post-queue accounting for E08/E09. Never launch or replay an experiment.

Training seed is the repeat. First average matched worlds within each declared
stratum, then strata within seed, then seeds. No replacement after failure.
"""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
POOL = BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
STORE = ROOT/'work/p03/rigid-series'
OUT = ROOT/'work/p03/P03-dev-rigid-comparison'
EPOCHS = (128,512)
CONTRASTS = {'E08':[('straight','speed')],
             'E09':[('mirror','track'),('recover','track'),('mirror','recover'),
                    ('mirror','nocue'),('mirror','sync')]}
SEEDS = {'E08':(7313,7314,7315,7316),'E09':(7321,7322,7323)}
GROUPS = {'legacy':('nominal','yaw+5','yaw-5','vy+0.10','vy-0.10','switch'),
          'commands':tuple(f'{g}_{d}' for g in ('turn','stop_short','stop_long','load','bias','unseen_combo')
                            for d in ('left','right'))}


def read(f):
    return json.loads(f.read_bytes())


def write(f,obj):
    tmp = f.with_suffix('.partial')
    with tmp.open('w') as stream:
        json.dump(obj,stream,allow_nan=False,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(f)


def digest(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def folder(spec,key):
    return BASE/('MCP-RL-p03-'+spec['rev'][:12])/'work/p03'/key


def stamp(arrays,keys):
    h = hashlib.sha256()
    for name in keys:
        a = arrays[name]
        h.update(a.tobytes())
    return h.hexdigest()


def evidence(plan,state,key):
    spec = plan[key]
    p = POOL/(key+'.json')
    run = folder(spec,key)
    row = state['rows'].get(key,{})
    require(row.get('state')=='done', 'series '+str(row.get('state','missing'))+' '+str(row.get('reason','')))
    ticket = read(p)
    require(ticket['state']=='ended' and ticket['exit_code']==0 and ticket['job']==key and
            ticket['runtime']==str(run.parents[2]) and ticket['command'][1:]==['-B','-u','-m',spec['module'],*spec['args']],
            'lease identity or exit')
    require(digest(p)==row['lease_sha'], 'ticket digest')
    f = Path(row['receipt'])
    require(f.parent==run and digest(f)==row['sha256'], 'receipt digest')
    return run


def warning_lines(run,key):
    log = run.parent/(key+'.log')
    if not log.is_file():
        return None
    with log.open('rb') as stream:
        return sum(x.count(b'linesearch iterations limit reached') for x in stream)


def identity(path,kind,arm,seed,rev):
    start = read(path/'start.json')
    if kind=='E08':
        a = read(path/'initial.json')
        pre = read(path/'pre-rollout.json')
        first = read(path/'first.json')
        require(a['source']==rev==start['source'] and a['arm']==arm and a['seed']==seed and
                a['optimizer_initial_entries']==0 and a['worlds']==512 and pre['command']==a['command']
                and pre['phase']==a['phase'], 'E08 initial state')
        return dict(pid=a['pid'],optimizer_initial=0,
                    equality=dict(params=a['params'],command=a['command'],phase=a['phase'],cuda_state=a['cuda_state'],
                                  qv=pre['qv'],obs=first['obs'],raw=first['raw'],target=first['target']))
    require(start['source_files']['source']==rev and start['seed']==seed and start['arm']==arm and
            start['optimizer_start']==0 and not start.get('pilot',False) and start['spec']['worlds']==512
            and start['spec']['updates']==512, 'E09 initial state')
    distinct = start['distinct_initial_timeouts']
    require((distinct==1 if arm=='sync' else distinct>1), 'initial truncation arm mismatch')
    return dict(pid=start['pid'],optimizer_initial=0,distinct_initial_timeouts=distinct,
                equality=dict(params=start['initial_sha256'],schedule=start['schedule_sha256'],
                              common=start['source_files']['common'],gpu=start['source_files']['gpu']))


def checkpoint(run,rev,epoch):
    with (run/'progress.jsonl').open('rb') as f:
        records = [json.loads(x) for x in f if x.endswith(b'\n')]
    require(len(records)>=epoch, 'checkpoint incomplete')
    for i,r in enumerate(records[:epoch],1):
        require(r['source']==rev and r['update']==i and r['policy_decisions']==i*16384 and
                r['physics_steps']==i*1638400, 'training budget or ordering')
    row = records[epoch-1]
    ck = row['checkpoint']
    require(ck['name']==f'update-{epoch:06d}.pt' and digest(run/ck['name'])==ck['sha256']
            and row['optimizer_steps']==epoch*32 and row['actor_delta']>0, 'checkpoint provenance')
    if epoch==512:
        receipt = read(run/'receipt.json')
        require(receipt['ok'] and receipt['checkpoint']==ck and receipt['update']==512, 'training receipt')
    return row


def first_completion(x):
    starts = np.flatnonzero(x)
    return bool(len(starts)>=11 and np.any(starts[10:]-starts[:-10]==10))


def read_panel(fp,panel,kind,rec):
    require(rec['artifact_sha256']==digest(fp), 'panel digest')
    with np.load(fp,allow_pickle=False) as f:
        data = {k:f[k] for k in f.files if k!='ctrl'}
    names = tuple(map(str,data['groups']))
    first,why = data['first'],data['reason']
    q,v,q0 = data['pose'],data['vel'],data['q0']
    require(names==GROUPS[panel] and q.shape==(600,384,19) and v.shape==(600,384,18) and
            first.shape==why.shape==(384,) and np.all((first>=0)&(first<=600)) and
            np.array_equal(first==600,why==0), 'trajectory schema or termination mask')
    full = first==600
    require(int(full.sum())==rec['completed'] and rec['requested']==384 and
            int(np.minimum(600,first+1).sum())*100==rec['physics_steps'], 'retained denominator')
    require(np.isfinite(q[:,full]).all() and np.isfinite(v[:,full]).all(), 'nonfinite survivor')
    keys = ['q0','request','phases','groups']
    cmd = data['request']
    require(cmd.shape==(600,384),'command matrix')
    if kind=='E09':
        keys.extend(('v0','omega','cue','bias','down_N','stop','restart'))
        sig = dict(data)
        if panel=='legacy' and len(sig['phases'])==64:
            sig['phases'] = np.tile(sig['phases'],6)
        require(stamp(sig,('q0','v0','request','phases','omega','down_N','bias','cue'))==rec['matrix_sha256'],
                'E09 matrix binding')
    matrix = stamp(data,keys)
    common = stamp(data,['q0','request','phases','groups'])
    omega = data.get('omega',np.zeros_like(cmd))
    yaw_ref = np.cumsum(omega*.02,axis=0)
    c,s = np.cos(yaw_ref),np.sin(yaw_ref)
    forward = c*v[:,:,0]+s*v[:,:,1]
    dx = q[-1,:,0]-q0[:,0]
    dy = q[-1,:,1]-q0[:,1]
    lateral = -s[-1]*(dx-.02*(cmd*c).sum(0))+c[-1]*(dy-.02*(cmd*s).sum(0))
    w,x,y,z = np.moveaxis(q[:,:,3:7],-1,0)
    yaw_err = np.arctan2(2*(w*z+x*y),1.-2*(y*y+z*z))-yaw_ref
    with np.errstate(invalid='ignore'):
        metrics = dict(speed_mae=np.abs(forward-cmd).mean(0),mean_abs_lateral_velocity=np.abs(-s*v[:,:,0]+c*v[:,:,1]).mean(0),
                       heading_mae_rad=np.abs(np.arctan2(np.sin(yaw_err),np.cos(yaw_err))).mean(0),
                       yaw_rate_mae=np.abs(v[:,:,5]-omega).mean(0),cross_track_abs_m=np.abs(lateral),
                       world_dy_m=dy,world_abs_dy_m=np.abs(dy),progress_m=.02*forward.sum(0))
    extra = {}
    if kind=='E09':
        active = np.arange(600)[:,None]<=first
        flags = data['warning'].astype(np.int32)
        extra['warning_windows'] = {k:int(np.sum(active & ((flags&bit)!=0))) for k,bit in
                                    [('linesearch',1024),('solver',512),('other',~1536),('any',-1)]}
        metrics['mirror_policy_rmse'] = np.sqrt(data['mirror_mse'].mean(0))
    stops = data.get('stop',np.full(384,-1))
    at = data.get('restart',np.full(384,-1))
    held = np.zeros(384,bool)
    recovered = held.copy()
    for k in np.flatnonzero((stops>=0)&full):
        a,b = int(stops[k]),int(at[k])
        require(b>a and np.all(cmd[a:b,k]==0.) and data['cue'][b:b+8,k].sum()==8, 'cue and stop interval')
        held[k] = first_completion(np.linalg.norm(v[a:b,k,:2],axis=1)<=.05)
        recovered[k] = (held[k] and first_completion(forward[b:b+75,k]>=.8*cmd[b:b+75,k])
                        and forward[b:b+50,k].sum()>=.5*cmd[b:b+50,k].sum())
    strata = {}
    for label,ids in zip(names,np.split(np.arange(384),len(names)),strict=True):
        g = rec['summary'][label]
        complete = ids[full[ids]]
        require(g['n']==len(ids) and g['finished']==len(complete),'stratum mismatch')
        if len(complete):
            require(abs(g['mean_abs_error_m_s']-metrics['speed_mae'][complete].mean())<1.e-5,
                    'speed score disagrees with raw data')
        if stops[ids[0]]>=0:
            require(g['stopped']==int(held[ids].sum()) and g['stop_and_restart']==int(recovered[ids].sum()),
                    'stop or restart score disagreement')
        strata[label] = ids
    return dict(full=full, stopped=held, recovered=recovered, scheduled=stops>=0, metrics=metrics, groups=strata,
                matrix=matrix, common=common, failures=dict(fall=int(((why&1)!=0).sum()),joint=int(((why&2)!=0).sum()),
                                                          nonfinite=int(((why&4)!=0).sum())), **extra)


def aggregate(rows):
    """Never average a missing stratum as zero or silently omit it from a macro."""
    if not rows:
        return {}
    fields = sorted(set().union(*(x.keys() for x in rows)))
    return {k:float(np.mean([v[k] for v in rows])) if all(v.get(k) is not None for v in rows) else None for k in fields}


def contrast(left,right=None):
    if right is not None:
        require(left['matrix']==right['matrix'],'unequal paired commands or initial state')
    by_group = {}
    matched = jointly_better = 0
    for group,ids in left['groups'].items():
        matched_ids = ids[left['full'][ids]] if right is None else ids[left['full'][ids]&right['full'][ids]]
        matched += len(matched_ids)
        def delta(key,indices):
            values = left[key][indices].astype(float)
            if right is not None:
                values -= right[key][indices].astype(float)
            return float(np.mean(values))
        row = dict(completion_rate=delta('full',ids))
        if left['scheduled'][ids].all():
            row.update(stop_rate=delta('stopped',ids),stop_and_restart_rate=delta('recovered',ids))
        for key,x in left['metrics'].items():
            values = x[matched_ids]
            if right is not None:
                values = values-right['metrics'][key][matched_ids]
            row[key] = float(values.mean()) if len(values) else None
        # Difference of the two P95 values on identical completed cases,
        # distinct from the P95 of the per-world signed differences.
        if len(matched_ids):
            p95 = np.percentile(left['metrics']['cross_track_abs_m'][matched_ids],95)
            if right is not None:
                p95 -= np.percentile(right['metrics']['cross_track_abs_m'][matched_ids],95)
            row['cross_track_p95_m'] = float(p95)
        else:
            row['cross_track_p95_m'] = None
        if right is not None:
            a,b = left['metrics'],right['metrics']
            jointly_better += int(((a['speed_mae'][matched_ids]<b['speed_mae'][matched_ids])&
                                    (a['cross_track_abs_m'][matched_ids]<b['cross_track_abs_m'][matched_ids])).sum())
        by_group[group] = row
    stop_groups = [r for r in by_group.values() if 'stop_rate' in r]
    macro = aggregate(list(by_group.values()))
    if stop_groups:
        stop = aggregate(stop_groups)
        macro.update(stop_rate=stop['stop_rate'],stop_and_restart_rate=stop['stop_and_restart_rate'])
    withheld = [r for k,r in by_group.items() if k.startswith('unseen_combo_')]
    return dict(macro=macro,unseen_combo=aggregate(withheld),groups=by_group,scheduled=384,
                common_completed=matched,stop_cases=int(left['scheduled'].sum()),
                joint_speed_cross_better=jointly_better if right is not None else None)


def compare(plan,state):
    failures = []
    data = {}
    starts = {}
    train = {}
    refs = {}
    records = {}
    def note(k,stage,e):
        failures.append(dict(id=k,stage=stage,problem=type(e).__name__+' '+str(e)[:220]))
    for key,spec in plan.items():
        if not spec.get('train') or not key.startswith(('P03-dev-E08-','P03-dev-E09-')):
            continue
        kind,arm,seed = key.removeprefix('P03-dev-').split('-')
        seed = int(seed)
        run = folder(spec,key)
        track = dict(log_linesearch_lines=warning_lines(run,key),state=state['rows'].get(key,{}).get('state','missing'))
        train[key] = track
        try:
            starts[key] = identity(run,kind,arm,seed,spec['rev'])
            track['initial'] = starts[key]
            evidence(plan,state,key)
        except Exception as e:
            note(key,'training',e)
        for epoch in EPOCHS:
            suffix = str(epoch)
            slot = f'{key}-{epoch}'
            try:
                progress = checkpoint(run,spec['rev'],epoch)
                track[suffix] = {field:progress[field] for field in ('policy_decisions','physics_steps','optimizer_steps',
                         'actor_delta','totals','total_falls','total_full','total_joint_limit_events','first_warning')
                         if field in progress}
                track[suffix]['checkpoint_sha256'] = progress['checkpoint']['sha256']
                if kind=='E08' and epoch==512:
                    eval_key = key
                    d = evidence(plan,state,key)
                    result = read(d/'assessment.json')
                    payload = d/'evaluation'
                else:
                    eval_key = f'P03-dev-{kind}eval-{arm}-{seed}-{epoch}'
                    expected = plan[eval_key]
                    require(expected['depends']==key and int(expected['step'])==epoch,'dependency mismatch')
                    d = evidence(plan,state,eval_key)
                    result = read(d/'summary.json')
                    payload = d
                    require(result['checkpoint_update']==epoch and result['arm']==arm and result['seed']==seed
                            and Path(result['training'])==run, 'evaluation identity')
                require(result['ok'] and result['checkpoint']==progress['checkpoint']['sha256'], 'checkpoint mismatch')
                if kind=='E09':
                    init = starts[key]['equality']
                    require(result['initial_sha256']==init['params'] and result['schedule_sha256']==init['schedule'],
                            'evaluation weight or schedule mismatch')
                records[slot] = dict(key=eval_key,log_linesearch_lines=warning_lines(d,eval_key))
            except Exception as e:
                note(key,'checkpoint_eval_'+suffix,e)
                continue
            for panel in (('legacy','commands') if kind=='E09' else ('legacy',)):
                try:
                    fp = payload/((panel if kind=='E09' else 'evaluation')+'.npz')
                    result_panel = result['panels'][panel] if kind=='E09' else result
                    sample = read_panel(fp,panel,kind,result_panel)
                    require(sample['common']==refs.setdefault(panel,sample['common']), 'cross-run task matrix drift')
                    data[kind,arm,seed,epoch,panel] = sample
                    records[slot][panel] = dict(path=str(fp),digest=result_panel['artifact_sha256'],
                        failures=sample['failures'],complete=int(sample['full'].sum()),matrix=sample['matrix'],
                        warning_windows=sample.get('warning_windows'))
                except Exception as e:
                    note(key,'panel_'+suffix+'_'+panel,e)
    by_seed = {}
    accum = defaultdict(list)
    for kind,seeds in SEEDS.items():
        arms = sorted(set(a for pair in CONTRASTS[kind] for a in pair))
        for seed in seeds:
            for epoch in EPOCHS:
                for panel in (('legacy','commands') if kind=='E09' else ('legacy',)):
                    for arm,ref in [(a,None) for a in arms]+CONTRASTS[kind]:
                        key = f"{kind}/{epoch}/{panel}/{arm}"+('-minus-'+ref if ref else '')
                        accum.setdefault(key,[])
                        a = data.get((kind,arm,seed,epoch,panel))
                        if a is None:
                            continue
                        b = None
                        if ref:
                            b = data.get((kind,ref,seed,epoch,panel))
                            if b is None:
                                continue
                        try:
                            if ref:
                                c,d = [starts[f'P03-dev-{kind}-{x}-{seed}'] for x in (arm,ref)]
                                require(c['equality']==d['equality'] and c['pid']!=d['pid'],
                                        'initial weights, randomization, or process mismatch')
                            block = contrast(a,b)
                            by_seed[key+'/'+str(seed)] = block
                            accum[key].append((seed,block))
                        except Exception as e:
                            note(key,str(seed),e)
    macro = {}
    for key,group in accum.items():
        expected = SEEDS[key.split('/')[0]]
        available = [s for s,_ in group]
        blocks = [b for _,b in group]
        macro[key] = dict(expected=len(expected),available=available,missing=sorted(set(expected)-set(available)),
            macro=aggregate([b['macro'] for b in blocks]),unseen_combo=aggregate([b['unseen_combo'] for b in blocks]),
            common_completed=sum(b['common_completed'] for b in blocks),
            completed_pair_wins=sum(b['joint_speed_cross_better'] or 0 for b in blocks) if '-minus-' in key else None,
            group_means={g:aggregate([b['groups'][g] for b in blocks]) for g in GROUPS[key.split('/')[2]]})
    return dict(training=train,panels=records,issues=failures,task_signature=refs),by_seed,macro,len(data)


def main():
    require(os.environ.get('CODEX_HOOK')=='0' and os.environ.get('W61_SLOTS'), 'shared W61 lease required')
    plan = read(STORE/'plan.json')
    state = read(STORE/'status.json')
    source = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    require(state['source']==source and state['plan_sha']==digest(STORE/'plan.json'), 'scheduler binding')
    OUT.mkdir(parents=True,exist_ok=False)
    audit,by_seed,macro,count = compare(plan,state)
    write(OUT/'audit.json',audit)
    write(OUT/'seed.json',by_seed)
    result = dict(ok=True,passed=False,source=source,plan_sha=state['plan_sha'],
      paired_complete=not audit['issues'] and count==76 and all(not x['missing'] for x in macro.values()),
      expected_training=23,scheduled_training=len(audit['training']),expected_panels=76,valid_panels=count,
      issues=audit['issues'],equal_weight=macro,audit_sha256=digest(OUT/'audit.json'),seed_sha256=digest(OUT/'seed.json'),
      comparison='left minus reference, lower errors and higher completion rates are favorable; no model selection',
      aggregation='means over matched surviving worlds within strata, equal strata then equal available seeds; '
                  'stop rates use all scheduled stop trials including failures. Unseen combo shown separately.',
      warnings='E08 log line occurrences only; E08 512 log includes training. E09 train totals and panel world-decision flags count windows.',
      scope='rigid command development. 128 and 512 evaluated separately. No transfer to the WBC or soft terrain.',
      deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    write(OUT/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('equal_weight','issues')}))


if __name__=='__main__':
    main()
