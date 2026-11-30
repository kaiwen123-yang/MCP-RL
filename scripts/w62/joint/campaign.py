"""One genuine physical support per signed pair, with fork-isolated material and control histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from w62.joint.candidate import CausalUpdates, Proposal, adapt
from w62.motion.b0 import FootprintB0
from w62.motion.world import make_world, read, run_query, run_support, save

ROOT=Path(__file__).resolve().parents[3]
BASE=Path('/root/autodl-tmp/MCP-RL-w62')
CONFIG=ROOT/'experiments/terrain_memory/w62/joint'/os.environ.get('W62_F_CONFIG','f16-v1.json')
SPEC=read(CONFIG)
MIXED='entries' in SPEC
VERSION=SPEC['identity'].rsplit('-',1)[-1]
STORE=BASE/'work/w62'/SPEC['identity']
WEIGHTS=BASE.parent/'MCP-RL-w61-material/work/w61/material/weights.pt'
X=BASE.parent/'MCP-RL-w62-control/work/w62/runtime-d80f11c1597f/work/w62-results/w62-c0-d80f11c159/episodes'
MOTION=BASE.parent/'MCP-RL-w62-motion/work/w62/motion'
NA, NC = 6,16


def initial(seed):
    return np.random.default_rng(np.random.SeedSequence([seed,62,1])).normal(0,.08,NA+NC)


def objective(r,cal):
    incomplete=float(not r['completed_query_window'])
    failed=float(not r['route_returned'])
    unmatched=float(not r['history']['matches'])
    trajectory=(max(0.,.70-r['progress_m'])/.70)**2+(r['home_error_m']/.12)**2
    physical=1000*incomplete+100*failed+10*unmatched+trajectory+.1*r['absolute_work_J']/400+.1*r['slip_m']/.5+.1*r['max_vertical_force_N']/200
    calibration=None if cal is None else (cal/40)**2
    return physical,calibration,physical+.05*(calibration if calibration is not None else 0.)


def evaluate_branch(w,path,theta,raw,common_rng,prefix_hash):
    # Only this fork reads the candidate. Native simulator, terrain, actor RNG, controller,
    # solver workspaces and all Python object graphs are private snapshots of the parent.
    bank,ident=adapt(WEIGHTS,theta[:NA],raw)
    if MIXED:
        from w62.joint.revisit import RevisitProposal
        regime=SPEC['entries'][w.case]
        policy=RevisitProposal(theta[NA:],bank,common_rng,ident['calibration_rmse_N'],
            float(w.data.time),w.case,regime,w.protocol)
    else:
        regime=SPEC['primary_history']
        policy=Proposal(theta[NA:],bank,common_rng,ident['calibration_rmse_N'])
    w.ctl.query_belief=bank
    w.ctl.next_belief_sample=float(w.data.time)+.008
    result=run_query(w,path,None if path.name=='fixed_B0' else policy,regime)
    physical,cal,joint=objective(result,ident['calibration_rmse_N'])
    save(path/'observed-history-decisions.json',policy.log)
    save(path/'candidate.json',dict(theta=theta,adaptation=ident,support_array_digest=prefix_hash,
        query_rng=common_rng,source_commit=w.identity['code'],physical_cost=physical,calibration_cost=cal,
        joint_cost=joint,completed=result['completed_query_window'],success=result['success'],reason=result['reason'],
        query_steps=result['query_steps'],decisions=len(policy.log),matches=result['history']['matches'],
        case=w.case,gap_regime=regime,route_returned=result['route_returned'],
        total_B0_decisions=result['query_decisions'],
        active_C_decisions=sum(row.get('planner_enabled',True) for row in policy.log),
        source_opportunities=result['history']['source_opportunities'],physical_progress_m=result['progress_m']))


def from_child(w,path,theta,raw,seed,prefix_hash):
    child=os.fork()
    if child==0:
        try:
            evaluate_branch(w,path,theta,raw,seed,prefix_hash)
            os._exit(0)
        except BaseException:
            (path.parent/(path.name+'-error.txt')).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(child,0)
    if os.waitstatus_to_exitcode(status)!=0:
        raise RuntimeError(f'Physical query child {child} ended without a candidate result in {path}')
    return read(path/'candidate.json')


def worker(kind,arm,seed,index):
    target=STORE/arm/str(seed)
    key=f'{kind}-{index:02d}'
    folder=target/key;result=folder/'outcome.json'
    if result.exists():return
    folder.mkdir(parents=True,exist_ok=True)
    if MIXED:
        case=(list(SPEC['entries'])[index%2] if kind=='development' else
              SPEC['training_cases'][index] if kind=='train' else
              list(SPEC['entries'])[(SPEC['outer_seeds'].index(seed)+index)%2])
    else:case=SPEC['case']
    mat=(SPEC['development_specimens'][index//2 if MIXED else index] if kind=='development' else
         SPEC['train_specimens'][index%3] if kind=='train' else SPEC['final_specimens'][index])
    cfg=read(ROOT/'experiments/terrain_memory/w62/motion/history-dev-v1.json')
    w=make_world(folder/'support',case,mat,protocol=cfg,controller_mixins=(CausalUpdates,FootprintB0))
    raw=run_support(w)
    if w.stop:
        save(result,dict(phase=kind,arm=arm,seed=seed,index=index,specimen=mat,queries=[],support_steps=w.joint.physics_steps,
            status='support_interrupted',reason=w.stop,error=w.error,updates_A=0,updates_C=0));return
    prefix=hashlib.sha256()
    with np.load(folder/'support'/'support-end.npz') as z:
        for key in sorted(z):prefix.update(key.encode());prefix.update(z[key].tobytes())
    rng=np.random.default_rng(np.random.SeedSequence([seed,62,index,2]))
    scene_query_seed=int(np.random.default_rng(np.random.SeedSequence([mat,62,3])).integers(2**31))
    init=initial(seed);theta=init.copy()
    if kind=='train' and index>0:
        theta=np.array(read(target/f'train-{index-1:02d}/outcome.json')['theta_after'])
    if kind in ('final','factorial'):
        theta=np.array(read(target/'train-11/outcome.json')['theta_after'])
    block='AC' if arm in ('simultaneous','development') else 'A' if (index<6 if arm=='A_then_C' else index%2==0) else 'C'
    direction=rng.normal(size=len(theta))
    if block=='A':direction[NA:]=0.
    if block=='C':direction[:NA]=0.
    base=theta.copy()
    if arm=='independent':
        if block=='A':base[NA:]=init[NA:]
        else:base[:NA]=init[:NA]
    if MIXED and kind=='development':
        trials=[('fixed_B0',init.copy()),('fixed_AC',init.copy())]
    elif kind in ('train','development'):
        trials=[(name,base+sign*SPEC['smoothing_sigma']*direction) for name,sign in (('plus',1),('minus',-1))]
    elif kind=='final':
        trials=[('frozen',theta)]
    else:
        trials=[(f'A{a}C{c}',np.r_[theta[:NA] if a else init[:NA],theta[NA:] if c else init[NA:]]) for a,c in ((0,0),(1,0),(0,1),(1,1))]
    queries=[from_child(w,folder/name,trial,raw,scene_query_seed,prefix.hexdigest()) for name,trial in trials]
    ans=dict(phase=kind,specimen=mat,case=case,gap_regime=SPEC['entries'][case] if MIXED else SPEC['primary_history'],arm=arm,seed=seed,index=index,source=w.identity['code'],
        physical_support_digest=prefix.hexdigest(),support_steps=w.joint.physics_steps,queries=queries,
        query_names=[n for n,_ in trials],block=block,status='complete',updates_A=0,updates_C=0,theta_before=theta)
    if kind=='train':
        obj=('calibration_cost' if block=='A' and arm in ('independent','A_then_C') else
             'physical_cost' if arm=='independent' else 'joint_cost')
        if any(q['reason']=='technical_interruption' or q[obj] is None for q in queries):
            ans.update(status='technical_or_unavailable_objective',theta_after=theta)
        else:
            delta=-(queries[0][obj]-queries[1][obj])*SPEC['outer_step']*direction/(2*SPEC['smoothing_sigma'])
            delta*=min(1.,SPEC['max_step_norm']/max(np.linalg.norm(delta),1.e-15))
            updated=np.clip(theta+delta,-SPEC['theta_box'],SPEC['theta_box'])
            ans.update(theta_after=updated,objective=obj,updates_A=int(np.any(updated[:NA]!=theta[:NA])),
                       updates_C=int(np.any(updated[NA:]!=theta[NA:])))
    save(result,ans)


def leased(kind,arm,seed,index):
    name=f'w62-f16-{VERSION}-{kind}-{arm}-{seed}-{index:02d}'
    result=STORE/arm/str(seed)/f'{kind}-{index:02d}'/'outcome.json'
    if result.exists():return read(result)['status']=='complete'
    if MIXED:
        previous=BASE.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'/(name+'.json')
        if previous.exists():
            owner=read(previous)
            while owner['state'] in ('waiting','running') and Path('/proc',str(owner['owner_pid'])).exists():
                time.sleep(8);owner=read(previous)
            return result.exists() and read(result)['status']=='complete'
    cmd=[sys.executable,str(BASE/'scripts/w61/lease.py'),'--runtime',str(ROOT),'--job',name,'--slots','1',
         '--cores','1.4','--ram-gib','2.6','--scratch-gib','1.8' if kind=='factorial' else '.95','--',
         sys.executable,'-u','-m','w62.joint.campaign','work',kind,arm,str(seed),str(index)]
    (STORE/'logs').mkdir(parents=True,exist_ok=True)
    with (STORE/'logs'/(name+'.log')).open('a') as f:rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
    result=STORE/arm/str(seed)/f'{kind}-{index:02d}'/'outcome.json'
    return rc==0 and result.is_file() and read(result)['status']=='complete'


def head(arm,seed):
    for i in range(SPEC['rounds']):
        if not leased('train',arm,seed,i):
            return dict(arm=arm,seed=seed,blocked_at_round=i)
    final=[];factorial=[]
    for i in range(8):
        final.append(leased('final',arm,seed,i))
        if arm=='simultaneous':factorial.append(leased('factorial',arm,seed,i))
    return dict(arm=arm,seed=seed,training_rounds=12,final_completed=sum(final),
                factorial_instances_completed=sum(factorial))


def mixed_gate():
    # These pre-existing nominal controls test both preregistered definitions on their
    # original complete physics windows; never count an old trajectory as a new query.
    passes={case:[] for case in SPEC['entries']}
    frozen_basis=[]
    for case,regime in SPEC['entries'].items():
        q=MOTION.parents[2]/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/motion/observations'/f'w62-b0-dev-v1-{case}.json'
        if q.exists():
            r=read(q)
            src=r['paired_scores_same_physical_window'].get(regime,{})
            if r['result']['completed_query_window'] and r['result']['route_returned'] and src.get('matches',0):
                passes[case].append(dict(source=str(q),scope='existing nominal B0 development',matches=src['matches'],
                                         pairs=src['pairs']))
    save(STORE/'eligibility.json',dict(state='development_in_progress',prior_F_v3_formal_queries=0,
             prior_nominal_B0_evidence=passes,development_cells=4,formal_queries=0))
    with ThreadPoolExecutor(4) as pool:
        dev=list(pool.map(lambda i:leased('development','development',6281,i),range(4)))
    for i in range(4):
        f=STORE/'development/6281'/f'development-{i:02d}'/'outcome.json'
        if not f.exists():continue
        o=read(f);case=o.get('case')
        for n,r in zip(o.get('query_names',[]),o['queries']):
            if n=='fixed_B0' and r['completed'] and r['route_returned'] and r['matches']:
                passes[case].append(dict(source=str(f),scope='mixed fixed B0 development',specimen=o['specimen'],
                                         matches=r['matches']))
            if n=='fixed_AC' and r['completed'] and r['active_C_decisions']:
                frozen_basis.append(dict(source=str(f),case=case,specimen=o['specimen'],
                    active_C_decisions=r['active_C_decisions'],matches=r['matches'],success=r['success']))
    evidence=dict(B0_task_match=passes,fixed_AC_exposure=frozen_basis,development=dev,prior_F_v3_formal_queries=0)
    if not all(dev) or not all(passes.values()) or not frozen_basis:
        save(STORE/'eligibility.json',dict(state='blocked',why='Predeclared B0/working-interface evidence incomplete',
                                          formal_queries=0,**evidence))
        return False
    for case in 'ab':
        p=X/f'w62-c0-d80f11c159-{case}-e60.json'
        while not p.exists():time.sleep(15)
        if read(p)['stage_status']!='passed':
            save(STORE/'eligibility.json',dict(state='blocked',why='original X E60',case=case,receipt=str(p),**evidence))
            return False
    save(STORE/'eligibility.json',dict(state='qualified',**evidence))
    return True



def manager():
    STORE.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(STORE/'campaign.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    save(STORE/'runtime.json',dict(source=code,root=str(ROOT),config=SPEC,protocol=read(ROOT/'experiments/terrain_memory/w62/motion/history-dev-v1.json'),
        checkpoint_sha256=hashlib.file_digest(WEIGHTS.open('rb'),'sha256').hexdigest(),deadline=None,wall_deadline_enabled=False,
        kill_on_conversation_end=False))
    if MIXED:
        if not mixed_gate():return
    else:
        with ThreadPoolExecutor(2) as pool:dev=list(pool.map(lambda i:leased('development','development',6281,i),range(2)))
        dr=[STORE/'development/6281'/f'development-{i:02d}'/'outcome.json' for i in range(2)]
        evidence=[str(p) for p in dr if p.is_file() and any(q['completed'] and q['matches'] for q in read(p)['queries'])]
        baseline=MOTION/'w62-b0-dev-v1-B/query/result.json'
        while not baseline.exists() and not evidence:
            support=baseline.parent.parent/'support/support-result.json'
            if support.is_file() and read(support).get('stop'):break
            time.sleep(15)
        if baseline.exists():
            r=read(baseline)
            if r['completed_query_window'] and r['history']['matches']:evidence.append(str(baseline))
        if not evidence or not all(dev):
            save(STORE/'eligibility.json',dict(state='blocked',opportunity_sources=evidence,development=dev,
                 why='No registered opportunity in a full development window or a development implementation interruption',formal_queries=0));return
        for case in 'ab':
            p=X/f'w62-c0-d80f11c159-{case}-e60.json'
            while not p.exists():time.sleep(15)
            if read(p)['stage_status']!='passed':
                save(STORE/'eligibility.json',dict(state='blocked',why='common C0 preceding stage',case=case,receipt=str(p)));return
        save(STORE/'eligibility.json',dict(state='qualified',opportunity_sources=evidence))
    with ThreadPoolExecutor(12) as pool:
        jobs=[pool.submit(head,arm,seed) for arm in SPEC['arms'] for seed in SPEC['outer_seeds']]
        completed=[j.result() for j in as_completed(jobs)]
    save(STORE/'dispatch-complete.json',completed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('entry',choices=['manager','work'])
    p.add_argument('job',nargs='*');a=p.parse_args()
    if a.entry=='manager':manager()
    else:worker(a.job[0],a.job[1],int(a.job[2]),int(a.job[3]))
