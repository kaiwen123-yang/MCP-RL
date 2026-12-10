"""Run one unique, pre-qualified RR timing pair. One common acquisition; two COW queries."""
import json, os, subprocess, sys, time, traceback, hashlib
from pathlib import Path
import numpy as np
from w63.next.registry import ROOT,OUT,CFG,J,read,write,sha,now
from w63.next.contact import ContactRegistry,TargetControl,Margin,FootChart
from w63.next.target_timing import TimedTreatment,screen
from w63.ab_physics import acquire,run_one
from w63.cd_projection import CurrentChartProjection
from w63.fr_causal_epoch import VERSION
from w63.reorient_oracle_physics import common_prefix,public_state,digest_array,integration
from w62.motion.world import save
from w63.next.execution_gate import hard_rows

WORK=ROOT/'work/w63'
JOBS=WORK/'jobs'
D=OUT/'b1-timing-admission.json'
def stem(parent):return parent.replace('rv3-value-','next-b1-timed-')
def status(root):
    return {p.name:read(p) for p in root.glob('*-exit.json')}

def one(w,root,hist,ix,area,m,off,left,lead,prior):
    folder=root/(hist+'-0')
    try:
        response=run_one(w,folder,TimedTreatment(hist,ix,area,m,off),task='choice',target='dynamic',horizon=left)
        tx=response['target_execution'];pick=tx['chosen']
        rr=response['history'];tested=bool(tx['actual_prior_transfer'] and pick is not None)
        actual=rr.get('first_sustained_onset_s')
        if actual is None:
            actual=next((e['onset_s'] for e in rr['events'] if e['event']=='sustained_reload'),None)
        time_ok=bool(actual is not None and abs(actual-tx['transfer_plan']['expected_load_s'])<=m.tolerance_s)
        changed=bool(tx['actual_prior_transfer'] and abs(tx['actual_prior_transfer']['new_s']-tx['actual_prior_transfer']['old_s'])>0)
        before=next(z for z in prior['branches'] if z['mode']==0 and z['history']==hist)
        certificate=hard_rows(folder,w.model) if list((folder/'w55-f').glob('control-*.npz')) else None
        ok=bool(response['success'] and tested and changed and tx['outcome']=='sustained_reload' and
            time_ok and certificate and not certificate['bad_ticks'])
        out=dict(history=hist,query_started=response['query_started'],physics_steps=response['query_steps'],
            end_s=response['query_end_s'],route_complete=response['success'],stop=response['reason'],
            commanded_change=changed,realized_target=tx['outcome'],causal_timing_pass=time_ok,
            sustained_onset_s=actual,requested_s=tx['transfer_plan']['expected_load_s'],target_identity=tx['target_id'],
            world_cells=tx['world_cells'],prior_transfer=tx['actual_prior_transfer'],chosen=pick,
            first_load=tx['actual_first'],grid_min_m=tx['minimum_grid_clearance_m'],peak_RR_N=tx['RR_peak_Fz_N'],
            max_continuous_s=rr.get('max_loaded_s'),peak_overlap_fraction=rr.get('max_overlap_fraction'),
            work_J=lead+response['absolute_work_J'] if response['success'] else None,
            prior_full_work_J=before['work_J'] if before['success'] else None,
            prefix_plus_partial_work_J=lead+response['absolute_work_J'],prior_route=before['success'],
            home_error_m=response['home_error_m'],progress_m=response['progress_m'],terminal_stability=response['terminal_stability_100ms'],
            result_sha256=sha(folder/'result.json'),source_public=read(folder/'intervention.json')['robot_control_observation_digest'],
            hard_rows=certificate,accepted=ok)
        save(root/(hist+'-exit.json'),out)
        return 0
    except BaseException as exc:
        (root/(hist+'-error.txt')).write_text(traceback.format_exc())
        save(root/(hist+'-exit.json'),dict(history=hist,technical=True,error=type(exc).__name__,accepted=False,
              physics_steps=int(w.joint.physics_steps)-round((w.protocol['support_s']+24.-left)*5000)))
        return 1

def run(parent):
    key=stem(parent);root=JOBS/key
    reg=read(D);g=reg['evidence'][parent];limit=read(CFG/'next-evidence-v2.json')
    assert g['eligible'] and g['R1']['eligible'] and all(x['passing'] for x in g['R2'].values())
    assert sha(ROOT/'scripts/w63/next/target_timing.py')==reg['frozen_source']
    assert reg['previous_reg']==sha(OUT/'r6-registration.json')
    assert limit['budget_caps_not_quotas']['B1_repaired_task_24s']==20 and not limit['old_ticket_reissue']
    assignment=next(x for x in read(OUT/'r6-registration.json')['B1']['assignments'] if x['parent']==parent and x['option']=='quick_reload')
    assert assignment['paired_histories']==['loaded','fresh']
    assert len([a for a in reg['evidence'].values() if a['eligible']])*2<=20
    orig=J/parent;prior=read(orig/'receipt.json');p=prior['parent']
    assert sha(orig/'receipt.json')==g['prior_sha256'] and p['case']=='A'
    assert sha(orig/'split.json')==prior['split_sha256']
    assert sha(J/p['registered_job']/'support/registration.json')==p['original_registration_sha256']
    groups=json.loads(os.environ['W61_PAIR_CPUS']);assert len(groups)==2
    spec=dict(job=key,stage='B1',parent=parent,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              eligibility_sha256=sha(D),protocol_sha256=sha(CFG/'next-evidence-v2.json'),started=now(),
              seed=p['seed'],material=p['material'],case='A',option='quick_reload',histories=['loaded','fresh'],
              controller='rv3 CurrentChartProjection and unchanged CPU WBC. Target-specific RR transfer timing only.',
              deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,training_updates=0)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'acquisition.json').open('x') as f:json.dump(spec,f)
    rec=dict(spec,acquisitions=1,acquisition_steps=0,common_steps=0,query_steps=0,issued=0,branches=[],expected=2)
    def finish(reason):
        rec.update(status=reason,finished=now(),physics_steps=rec['acquisition_steps']+rec['common_steps']+rec['query_steps'])
        save(root/'receipt.json',rec);print(now(),key,reason,rec['physics_steps'],flush=True)
    print(now(),key,'acquisition',flush=True)
    w=acquire(root/'support','A',p['material'],p['seed'],mixins=(TargetControl,CurrentChartProjection),
        registry_factory=ContactRegistry,source_epoch_version=VERSION)
    rec.update(acquisition_steps=w.joint.physics_steps,source_sha256=w.prefix_sha)
    if w.stop or w.registry.geometry is None or w.prefix_sha!=p['native_prefix_sha256']:
        finish(w.stop or 'source_not_matched');return
    at=float(w.data.time)
    if at+2.>12.:finish('prefix_limit');return
    valid,why=common_prefix(w,root/'common',at);rec['common_steps']=w.joint.physics_steps-rec['acquisition_steps']
    if valid is None:finish(why);return
    ix,area,proof=valid;fork=float(w.data.time)
    old=read(orig/'split.json');obs=public_state(w);new_digest=digest_array(integration(w))
    keys={i:list(k) for k,i in w.joint.ground.ids.items()};cells=[keys[i] for i in ix]
    if new_digest!=old['robot_integration_state_sha256'] or cells!=old['treated_cell_keys'] or abs(fork-old['fork_s'])>1.e-8:
        finish('unmatched_live_fork');return
    m=Margin(**read(OUT/'r1-contact.json')['calibration']['frozen'])
    off=reg['calibration']['signed_median_body_m']
    forecast=w.ctl.plan_publication[3]
    live=screen(obs['target'],m,fork,forecast,w.mission.v,w.data.xmat[w.base].reshape(3,3),at+11.,off)
    save(root/'split.json',dict(robot_integration_state_sha256=new_digest,parent_support_sha256=w.prefix_sha,
        confirmed_release_s=w.registry.release,fork_s=fork,registered_fork_s=at,absolute_end_s=at+24.,
        treated_cell_keys=cells,pre_action_public=obs,compatibility=proof,common_work_J=w.work_j,
        prior_publication=forecast,live_plan=live))
    rec.update(split_sha256=sha(root/'split.json'),fork_s=fork)
    if not live['eligible'] or abs(live['requested_extra_s']-g['R1']['requested_extra_s'])>1.e-9:
        finish('masked_live_transfer');return
    assert rec['acquisition_steps']+rec['common_steps']<=60000
    children={};lead=w.work_j;left=at+24.-fork
    for hist,cpu in zip(['loaded','fresh'],groups):
        with (root/(hist+'-issued.json')).open('x') as f:
            json.dump(dict(parent=parent,history=hist,source=spec['source_commit'],split=rec['split_sha256'],at=now(),remaining_s=left),f)
        rec['issued']+=1
        pid=os.fork()
        if pid==0:
            os.sched_setaffinity(0,cpu)
            os._exit(one(w,root,hist,ix,area,m,off,left,lead,prior))
        children[pid]=hist
    print(now(),key,'live pair',fork,children,flush=True)
    for pid,hist in children.items():
        _,status=os.waitpid(pid,0);ff=root/(hist+'-exit.json')
        b=read(ff) if ff.exists() else dict(history=hist,accepted=False,technical=True,exit=os.waitstatus_to_exitcode(status),physics_steps=None)
        rec['branches'].append(b)
        if b['physics_steps'] is not None:rec['query_steps']+=b['physics_steps']
    done=rec['branches']
    rec['matched_public']=bool(all(v.get('source_public') for v in done) and done[0]['source_public']==done[1]['source_public'])
    rec['fully_observed_steps']=all(v['physics_steps'] is not None for v in done)
    passed=rec['matched_public'] and all(v['accepted'] for v in done)
    finish('pair_verified' if passed else 'pair_not_qualified')
if __name__=='__main__':
    run(sys.argv[1])
