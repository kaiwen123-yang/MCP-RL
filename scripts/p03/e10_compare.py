"""E10 and E09 matched rigid-control audit. CPU only. No simulation or updates."""
from pathlib import Path
from functools import lru_cache
import hashlib
import itertools
import json
import os
import time
import numpy as np

from p03.cmd_post import ROOT,TRAIN,E09,POOL,FLAGS,sha,read,save,check
from p03.cmd_stability import analyze,RULE

ID='P03-dev-E10-compare'
OUT=ROOT/'work/p03'/ID
OLDER=('track','recover','mirror','nocue','sync')
NEW=('dwell','quiet','restart')
ARMS=OLDER+NEW
SEEDS=(7321,7322,7323)
EPOCHS=(128,512)
PANELS=('legacy','commands','factor')
PRIMARY=[(x,y) for x in NEW for y in ('mirror','recover')]+[
    ('quiet','dwell'),('restart','dwell'),('restart','quiet')]
CONTEXT=[('mirror','recover'),('recover','track'),('sync','mirror'),('nocue','mirror')]
GATES=('before','original_stop','settled','tail100','speed','progress','original','joint',
       'resumed','lost_terminal','step_proxy','tail_step_proxy','entry_settled','recovery_both')
MOTION=('forward_mae_m_s','lateral_mae_m_s','along_m','expected_m','forward_ratio',
        'world_x_m','world_y_m','absolute_world_y_m','cross_track_m','yaw_mae_rad',
        'tilt_peak_rad','height_min_m','position_error_m','yaw_rate_mae_rad_s')
STOP=('before_m','requested_before_m','post_m','requested_post_m','post_position_m',
      'before_margin_m','progress_margin_m','tail_speed_margin_m_s','restart_speed_margin_m_s',
      'speed_mean','speed_peak','last200_peak','last200_speed_rms','net_m','path_m','abs_side_m',
      'stable_tail_ms','restart_speed_ms','joint_speed_rms','foot_xy_path_mean_m',
      'tail_foot_z_range_max_m','endpoint_ref_error_m')


class Missing(Exception):
    pass


def kind(arm):
    return 'E10' if arm in NEW else 'E09'


def runtime(arm):
    return ROOT if arm in NEW else TRAIN


def ticket(key,expected=None,closed=True):
    path=POOL/(key+'.json')
    if not path.is_file():
        raise Missing(key+' has no W61 receipt')
    t=read(path)
    where=Path(t['runtime'])
    check(t['job']==key and where.parent==ROOT.parent and where.name.startswith('MCP-RL-p03-')
          and (expected is None or where==expected),'lease identity '+key)
    if closed and (t['state']!='ended' or t.get('exit_code')!=0):
        raise Missing(f"{key} {t['state']} exit={t.get('exit_code')}")
    return where,dict(key=key,sha256=sha(path),runtime=str(where),state=t['state'],exit_code=t.get('exit_code'))


@lru_cache(None)
def training(arm,seed,epoch):
    k=kind(arm)
    key=f'P03-dev-{k}-{arm}-{seed}'
    root,lease=ticket(key,runtime(arm),closed=(epoch==512))
    d=root/'work/p03'/key
    start=read(d/'start.json')
    files=start['source_files']
    src=files['source']
    check(start['id']==key and start['arm']==arm and start['seed']==seed and
          not start.get('pilot') and start['optimizer_start']==0 and root.name.endswith(src[:12]) and
          (src==E09 if k=='E09' else src==os.environ.get('P03_SHA',src)),'training identity')
    check(start['driver']==sha(root/'scripts/p03'/('cmd_train.py' if k=='E09' else 'e10_train.py')),
          'training driver')
    check(start['spec']['worlds']==512 and start['spec']['updates']==512 and
          (k!='E10' or start['observation_arm']=='mirror'),'training protocol')
    with (d/'progress.jsonl').open('rb') as stream:
        seq=[json.loads(a) for a in stream if a.endswith(b'\n')]
    check([r['update'] for r in seq[:epoch]]==list(range(1,epoch+1)),'incomplete training prefix')
    for j,x in enumerate(seq[:epoch],1):
        check(x['source']==src and x['policy_decisions']==512*32*j and x['feedback_steps']==512*320*j
              and x['physics_steps']==512*3200*j and x['optimizer_steps']==32*j,'training budget')
    row=seq[epoch-1]
    path=d/f'update-{epoch:06d}.pt'
    ck=sha(path)
    check(ck==row['checkpoint']['sha256'] and row['checkpoint']['name']==path.name and
          row['actor_delta']>0,'checkpoint identity')
    if epoch==512:
        r=read(d/'receipt.json')
        check(r['ok'] and r['id']==key and r['training_complete'] and r['update']==epoch and
              r['checkpoint']==row['checkpoint'] and r['initial_sha256']==start['initial_sha256']
              and r['schedule_sha256']==start['schedule_sha256'],'terminal training receipt')
    return dict(key=key,directory=str(d),source=src,lease=lease,epoch=epoch,checkpoint=ck,
        initial=start['initial_sha256'],schedule=start['schedule_sha256'],plant={u:files[u] for u in
        ('common','gpu','rigid_sha')},initial_state=start.get('initial_state_sha256'),
        train_counts=row['totals'],first_warning=row['first_warning'],optimizer_steps=row['optimizer_steps'],
        policy_decisions=row['policy_decisions'],physics_steps=row['physics_steps'],
        actor_delta=row['actor_delta'],terminal_receipt=sha(d/'receipt.json') if epoch==512 else None)


@lru_cache(None)
def design(panel):
    if panel=='factor':
        from p03.factor_eval import matrix
    else:
        from p03.cmd_eval import matrix
    return matrix(panel)


def matrix_check(x,meta,panel):
    check(int(x['hz'])==50 and x['request'].shape==(600,384),'50 Hz panel dimensions')
    if panel=='legacy' and len(x['phases'])==64:
        x['phases']=np.tile(x['phases'],6)
    for key,values in design(panel).items():
        check(np.array_equal(x[key],values),'frozen design mismatch '+key)
    h=hashlib.sha256()
    for key in ('q0','v0','request','phases','omega','down_N','bias','cue'):
        h.update(x[key].tobytes())
    check(h.hexdigest()==meta['matrix_sha256'],'evaluation input checksum')
    for key in ('stop','restart','groups','yaw0','vy0'):
        h.update(x[key].tobytes())
    check(np.array_equal(x['first']==600,x['reason']==0) and
          np.all((x['first']>=0)&(x['first']<=600)),'right censor or terminal record')
    check(meta['requested']==384 and (x['first']==600).sum()==meta['completed']
          and int(np.minimum(x['first']+1,600).sum())*100==meta['physics_steps'],'physical accounting')
    return h.hexdigest()


def motion(x,r):
    good=r['full']
    req=x['request'][:,good]
    turn=x['omega'][:,good]
    heading=np.cumsum(turn*.02,axis=0)
    c,s=np.cos(heading),np.sin(heading)
    q=x['pose'][:,good].astype(float)
    v=x['vel'][:,good].astype(float)
    check(np.isfinite(q).all() and np.isfinite(v).all(),'nonfinite completed state')
    forward=c*v[:,:,0]+s*v[:,:,1]
    lateral=-s*v[:,:,0]+c*v[:,:,1]
    w,a,b,z=np.moveaxis(q[:,:,3:7],2,0)
    yaw=np.arctan2(2*(w*z+a*b),1.-2*(b*b+z*z))
    err=np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading))
    tilt=np.arccos(np.clip(1.-2*(a*a+b*b),-1.,1.))
    dx,dy=(q[-1,:,:2]-x['q0'][good,:2]).T
    refx=.02*(req*c).sum(0)
    refy=.02*(req*s).sum(0)
    cross=-s[-1]*(dx-refx)+c[-1]*(dy-refy)
    expected=.02*req.sum(0)
    achieved=.02*forward.sum(0)
    check((expected>0).all(),'commanded distance')
    stats=(np.mean(abs(forward-req),0),np.mean(abs(lateral),0),achieved,expected,achieved/expected,
           dx,dy,abs(dy),abs(cross),np.mean(abs(err),0),tilt.max(0),q[:,:,2].min(0),
           np.hypot(dx-refx,dy-refy),np.mean(abs(v[:,:,5]-turn),0))
    for k,xs in zip(MOTION,stats):
        r[k]=np.full(384,np.nan)
        r[k][good]=xs
    first=x['first']
    warnings=np.where(np.arange(600)[:,None]<=first[None,:],x['warning'],0)
    r['warn']=(warnings!=0).sum(0)
    r['linesearch']=((warnings&1024)!=0).sum(0)
    r['solver']=((warnings&512)!=0).sum(0)
    r['other_warning']=((warnings&~1536)!=0).sum(0)
    if r['scheduled'].any():
        r['before_margin_m']=r['before_m']-.5*r['requested_before_m']
        r['progress_margin_m']=r['post_m']-.5*r['requested_post_m']
        r['tail_speed_margin_m_s']=.05-r['last200_peak']
        margin=np.full(384,np.nan)
        valid=np.flatnonzero(good)
        for i,j in enumerate(valid):
            if r['scheduled'][j]:
                t=r['restart'][j]
                g=forward[t:t+75,i]-.8*req[t:t+75,i]
                margin[j]=np.lib.stride_tricks.sliding_window_view(g,11).min(1).max()
        r['restart_speed_margin_m_s']=margin
        check(np.array_equal(margin>=0,r['speed']),'restart speed margin')
    return r


def inspect(arm,seed,epoch,panel):
    train=training(arm,seed,epoch)
    k=kind(arm)
    factor=panel=='factor'
    job=f'P03-dev-{k}'+('factor' if factor else 'eval')+f'-{arm}-{seed}-{epoch}'
    expected=ROOT if factor else runtime(arm)
    if factor and arm=='track' and seed==7321 and epoch==128:
        expected=None
    root,lease=ticket(job,expected)
    d=root/'work/p03'/job
    doc=read(d/'summary.json')
    check(doc['id']==job and doc['ok'] and doc['updates']==0 and doc['arm']==arm
          and doc['seed']==seed and doc['checkpoint']==train['checkpoint'] and
          doc['initial_sha256']==train['initial'] and doc['schedule_sha256']==train['schedule'],
          'evaluation source or state identity')
    if factor:
        check(doc['kind']==k and doc['training']==train['key'] and doc['epoch']==epoch and
              root.name.endswith(doc['source'][:12]) and doc['matrix_seed']==873291,'factor source')
        check(sha(d/'cases.npz')==doc['case_sha'] and
              sha(d/'control-prefix.json')==doc['prefix_sha'],'factor diagnostic hashes')
        meta=doc['metrics']
    else:
        check(doc['checkpoint_update']==epoch and doc['training']==train['directory'] and
              doc['source_files']['source']==train['source'] and doc['requested']==768,'standard panel source')
        meta=doc['panels'][panel]
    path=d/(panel+'.npz')
    check(sha(path)==meta['artifact_sha256'],'panel content changed')
    with np.load(path,allow_pickle=False) as z:
        x={key:z[key] for key in z.files if key not in ('ctrl','mirror_mse')}
    identity=matrix_check(x,meta,panel)
    if panel=='legacy':
        r=dict(first=x['first'],reason=x['reason'],scheduled=x['stop']>=0,full=x['first']==600,
               groups=x['groups'],group_id=np.arange(384)//(384//len(x['groups'])))
        check(not r['scheduled'].any(),'unexpected legacy stop')
    else:
        r,info=analyze(x)
        check(r['scheduled'].sum()==(384 if factor else 320),'stop denominator')
        for label,group in info['groups'].items():
            old=meta['summary'][label]
            check(group['counts']['original_stop']==old.get('stopped',0)
                  and group['counts']['original']==old.get('stop_and_restart',0),'original score')
        if factor or k=='E10':
            check(sha(d/'cases.npz')==doc['case_sha'],'case archive checksum')
            with np.load(d/'cases.npz',allow_pickle=False) as case:
                check(set(r)==set(case.files),'case columns')
                for field,value in r.items():
                    stored=case[field]
                    check(np.allclose(value,stored,atol=1e-10,rtol=1e-9,equal_nan=True)
                          if value.dtype.kind=='f' else np.array_equal(value,stored),'case drift '+field)
            check(info['total']['counts']==doc['stop']['total']['counts'],'factor counts')
    proof=dict(lease=lease,train=train,summary_sha256=sha(d/'summary.json'),
        artifact_sha256=meta['artifact_sha256'],matrix=identity,physics_steps=meta['physics_steps'])
    return motion(x,r),proof


def selections(r,panel):
    groups=list(map(str,r['groups']))
    labels=np.asarray(groups)[r['group_id']]
    out={'all':np.arange(len(labels))}
    for key in groups:
        out['cell/'+key]=np.flatnonzero(labels==key)
    if panel!='legacy':
        keys=np.asarray([name.rsplit('_',1)[0] for name in labels])
        for name in sorted(set(keys)):
            out['condition/'+name]=np.flatnonzero(keys==name)
        for sign in ('left','right'):
            out['direction/'+sign]=np.flatnonzero(np.char.endswith(labels,'_'+sign))
        if panel=='factor':
            base=np.char.find(keys,'_')>=0
            out['core']=np.flatnonzero(base)
            out['perturbed']=np.flatnonzero(~base)
            for duration in ('400','1000','2000'):
                out['duration_ms/'+duration]=np.flatnonzero(np.char.endswith(keys,'_'+duration))
            for mode in ('immediate','delayed','straight'):
                out['turn/'+mode]=np.flatnonzero(np.char.startswith(keys,mode+'_'))
    return out


def summaries(r,idx):
    sched=idx[r['scheduled'][idx]]
    complete=idx[r['full'][idx]]
    kept=sched[r['full'][sched]]
    counts={k:int(r[k][sched].sum()) for k in GATES} if len(sched) else {}
    rates={k:n/len(sched) for k,n in counts.items()}
    rates['completion']=len(complete)/len(idx)
    rates['any_warning']=float(np.mean(r['warn'][idx]>0))
    for field,bit in (('fall',1),('joint_limit',2),('nonfinite',4)):
        rates[field]=float(np.mean((r['reason'][idx]&bit)!=0))
    values={}
    for names,indices in ((MOTION,complete),(STOP,kept)):
        if len(indices)==0:
            continue
        for field in names:
            ys=r[field][indices]
            ys=ys[np.isfinite(ys)]
            if len(ys):
                values[field]=float(ys.mean())
                if field in ('absolute_world_y_m','cross_track_m','tilt_peak_rad','last200_peak',
                             'post_m','before_m','path_m','restart_speed_ms'):
                    values[field+'_p95']=float(np.percentile(ys,95))
                if field=='restart_speed_ms':
                    values['restart_speed_confirmed_n']=len(ys)
    return dict(cases=len(idx),scheduled=len(sched),complete=len(complete),complete_stops=len(kept),
        failures=len(idx)-len(complete),stop_failures=len(sched)-len(kept),counts=counts,rates=rates,
        conditional=values,warnings={k:int(r[k][idx].sum()) for k in ('warn','solver','linesearch','other_warning')})


def contrast(a,b,ia,ib):
    check(len(ia)>0 and len(ia)==len(ib) and np.array_equal(a['scheduled'][ia],b['scheduled'][ib]),
          'condition pairing')
    stops=a['scheduled'][ia]
    both=a['full'][ia]&b['full'][ib]
    n=int(stops.sum())
    rates={};discordant={}
    metrics=['full',*GATES] if n else ['full']
    for field in metrics:
        lhs=a[field][ia]
        rhs=b[field][ib]
        denom=len(ia) if field=='full' else n
        if field!='full':
            lhs=lhs[stops];rhs=rhs[stops]
        win=int(np.sum(lhs&~rhs))
        lose=int(np.sum(rhs&~lhs))
        rates[field]=(win-lose)/denom
        if field in ('joint','settled','speed','progress','before','original','full'):
            discordant[field]=dict(a_only=win,b_only=lose,both=int((lhs&rhs).sum()),
                                    neither=int((~lhs&~rhs).sum()))
    delta={}
    for names,mask in ((MOTION,both),(STOP,both&stops)):
        if not mask.any():
            continue
        for field in names:
            diff=a[field][ia[mask]]-b[field][ib[mask]]
            finite=diff[np.isfinite(diff)]
            if len(finite):
                delta[field]=float(finite.mean())
                if field=='restart_speed_ms':
                    delta['restart_speed_confirmed_n']=len(finite)
    return dict(cases=len(ia),scheduled=n,both_complete=int(both.sum()),
                both_complete_stops=int((both&stops).sum()),rates=rates,discordant=discordant,
                conditional=delta)


def factor_effects(r,select):
    # Fixed scenario and side indices identify paired cells, despite
    # separate physical worlds. Do not attribute an ideal common prefix.
    edges=[(mode+'_'+duration,'immediate_'+duration)
           for mode in ('delayed','straight') for duration in ('400','1000','2000')]
    edges.extend((mode+'_'+duration,mode+'_1000') for mode in ('immediate','delayed','straight')
                 for duration in ('400','2000'))
    edges.extend((name,'immediate_1000') for name in ('yaw','bias','load'))
    out={}
    for x,y in edges:
        ia=select['condition/'+x]
        ib=select['condition/'+y]
        check(len(ia)==len(ib)==32 and np.array_equal(ia%32,ib%32) and
              np.array_equal(r['stop'][ia],r['stop'][ib]),'factor pairing')
        out[x+'-minus-'+y]=contrast(r,r,ia,ib)
    return out


def balanced(by_seed,delta=False):
    """Equal seeds among observed pairs, with explicit planned-denominator limits."""
    observed=sorted(by_seed)
    missing=[k for k in SEEDS if k not in observed]
    answer=dict(available_seeds=observed,missing_seeds=missing,complete_three=not missing)
    values=list(by_seed.values())
    for key in ('rates','conditional'):
        keys=sorted(set().union(*(r[key] for r in values)))
        means={};denom={}
        for k in keys:
            if k.endswith('_n'):
                continue
            valid=[r[key][k] for r in values if k in r[key]]
            means[k]=float(np.mean(valid))
            if len(valid)!=len(observed):
                denom[k]=len(valid)
        answer[key]=means
        if denom:
            answer[key+'_available_seeds']=denom
    if 'joint' in answer['rates']:
        numbers={s:by_seed[s]['rates']['joint'] for s in observed}
        answer['joint_by_seed']=numbers
        total=sum(numbers.values())
        answer['planned_joint_bounds']=[(total-(len(missing) if delta else 0))/len(SEEDS),
                                       (total+len(missing))/len(SEEDS)]
    return answer


def comparable(left,right):
    a,b=left['train'],right['train']
    check(left['matrix']==right['matrix'],'different initial states or commands in evaluation')
    for key in ('initial','schedule','plant','epoch','optimizer_steps','policy_decisions','physics_steps'):
        check(a[key]==b[key],'training mismatch '+key)
    if a['initial_state'] and b['initial_state']:
        check(a['initial_state']==b['initial_state'],'training plant initial state')


def key(arm,seed,step,panel):
    return f'{arm}-{seed}-{step}-{panel}'


def main():
    check(os.environ.get('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'W61 lease required')
    OUT.mkdir(exist_ok=False,parents=True)
    rev=os.environ['P03_SHA']
    check(ROOT.name=='MCP-RL-p03-'+rev[:12] and Path.cwd()==ROOT,'frozen tree')
    expected=len(ARMS)*len(SEEDS)*len(EPOCHS)*len(PANELS)
    protocol=dict(id=ID,source=rev,baseline=E09,started=time.time(),pid=os.getpid(),slots=os.environ['W61_SLOTS'],
        registered_panels=expected,arms=ARMS,seeds=SEEDS,epochs=EPOCHS,panels=PANELS,
        primary_pairs=PRIMARY,context_pairs=CONTEXT,rule=RULE,new_physics=0,updates=0,passed=False,
        gate='Scheduled non-completers fail all stop gates. Legacy has no scheduled stops.'
             ' Every checkpoint is reported, with no best-epoch selection.',
        summary='A minus B for paired comparisons. Rates are fractions. Conditional mean differences use'
                ' shared complete trials. Latency requires both speed confirmations. Positive gate margins'
                ' indicate slack. Cross-track error and world Y are absolute unless named signed.',
        weighting='Average across available training seeds equally, within epoch and panel only.'
                  ' Missing or mismatched seed pairs are listed. Planned bounds assign all missing'
                  ' seed rates 0..1 or paired differences -1..1. Not confidence intervals.',
        factor='Matched 16 draws per side, nine stop-duration and turn combinations plus'
               ' three perturbations relative to immediate_1000. Distinct from the original panel.'
               ' Conditions and checkpoints are repeated measures. E09 draw keys may overlap across seeds.',
        scope='Rigid simulation only. Stop and foot motion are 50 Hz kinematic observations.'
              ' No contact, field qualification or causal material claim.',**FLAGS)
    save(OUT/'issued.json',protocol)
    ledger={}; missing={}; mismatch={}; runs={}; pairs={}; factor={}
    arms={}; outcomes={}; factor_means={}
    for epoch,panel in itertools.product(EPOCHS,PANELS):
        states={};groups=None
        for arm,seed in itertools.product(ARMS,SEEDS):
            name=key(arm,seed,epoch,panel)
            save(OUT/'status.json',dict(state='audit',key=name,valid=len(ledger),at=time.time(),
                 invalid=len(missing),registered=expected,**FLAGS))
            try:
                state,proof=inspect(arm,seed,epoch,panel)
                masks=selections(state,panel)
                if groups is None:
                    groups=masks
                check(set(groups)==set(masks) and all(np.array_equal(masks[k],groups[k]) for k in groups),
                      'unpaired stratum indices')
                unique={k:summaries(state,ids) for k,ids in masks.items()}
                if panel=='factor':
                    factor[name]=factor_effects(state,masks)
                states[arm,seed]=state
                runs[name]=unique
                ledger[name]=proof
            except Exception as exc:
                missing[name]=dict(category='unavailable' if isinstance(exc,(Missing,FileNotFoundError)) else 'invalid',
                                   reason=type(exc).__name__+' '+str(exc)[:400])
        block=f'{epoch}-{panel}'
        arms[block]={};outcomes[block]={}
        for arm in ARMS:
            present={s:runs[key(arm,s,epoch,panel)] for s in SEEDS if (arm,s) in states}
            arms[block][arm]={g:balanced({s:v[g] for s,v in present.items()}) for g in (groups or ['all'])}
            if panel=='factor':
                sub={s:factor[key(arm,s,epoch,panel)] for s in present}
                factor_means[f'{arm}-{epoch}']={g:balanced({s:v[g] for s,v in sub.items()},True)
                                               for g in next(iter(sub.values()),{})}
        for a,b in PRIMARY+CONTEXT:
            label=a+'-minus-'+b
            closed={}
            for seed in SEEDS:
                pair_id=f'{label}-{seed}-{block}'
                if (a,seed) not in states or (b,seed) not in states:
                    mismatch[pair_id]='missing evaluation, see panel ledger'
                    continue
                try:
                    comparable(ledger[key(a,seed,epoch,panel)],ledger[key(b,seed,epoch,panel)])
                    left,right=states[a,seed],states[b,seed]
                    aligned={g:contrast(left,right,idx,idx) for g,idx in groups.items()}
                    pairs[pair_id]=aligned
                    closed[seed]=aligned
                except Exception as exc:
                    mismatch[pair_id]=type(exc).__name__+' '+str(exc)[:300]
            outcomes[block][label]={g:balanced({s:r[g] for s,r in closed.items()},True)
                                    for g in (groups or ['all'])}
    artifacts={}
    for f,data in [('ledger',ledger),('by-seed',runs),('paired',pairs),('factors',factor)]:
        path=OUT/(f+'.json')
        save(path,data)
        artifacts[path.name]=sha(path)
    complete=len(ledger)==expected and not mismatch
    summary=dict(protocol,ok=complete,state='done' if complete else 'partial',valid=len(ledger),
        unavailable_or_invalid=missing,pair_issues=mismatch,matched_seed_pairs=len(pairs),arms_by_panel=arms,
        effects=outcomes,independent_factor_effects=factor_means,artifacts=artifacts,finished=time.time())
    save(OUT/'summary.json',summary)
    save(OUT/'status.json',dict(state=summary['state'],valid=len(ledger),missing=len(missing),
        pair_issues=len(mismatch),summary_sha256=sha(OUT/'summary.json'),**FLAGS))
    print(json.dumps(dict(complete=complete,panels=len(ledger),issues=len(missing),pair_issues=len(mismatch))),
          flush=True)


if __name__=='__main__':
    main()
