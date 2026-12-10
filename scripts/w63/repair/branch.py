"""One matched native prefix per new execution version, one unique issue per prescribed history and option."""
import json,sys,os,subprocess as sp,traceback
import numpy as np
from w63.next.registry import ROOT,OUT,J,read,sha,now,CFG
from w63.next.contact import TargetControl,ContactRegistry,TargetPolicy,TargetOptions,Margin,WAIT,QUICK,PROTECT,TARGET
from w63.next.target_timing import TimedTreatment,screen
from w63.repair.register import ADMISSION,R
from w63.repair.wait import DelayedTreatment,wait_plan,DELAY_RANGE
from w63.repair.wbc import ReachableSupport
from w63.causal.confirmation import confirmed
from w63.reorient_oracle_physics import common_prefix,public_state,digest_array,integration,Treatment
from w63.ab_physics import acquire,run_one
from w63.fr_causal_epoch import VERSION
from w63.cd_projection import CurrentChartProjection
from w63.next.execution_gate import hard_rows
from w62.motion.world import save

JOBS=ROOT/'work/w63/jobs'
BASELINE=ROOT.parent/'MCP-RL-w63-auto-runtime/work/w63/jobs'
LABELS=('quick_reload','protect','wait')
class FirstProtect(Treatment):
    options_type=TargetOptions
    def __init__(self,h,ix,area,m,offset):
        super().__init__(PROTECT,h,ix,area);self.option=TargetPolicy(PROTECT,m)
    def finish(self,r):
        super().finish(r);self.option.finish(r)
def single(w,folder,mode,h,ix,area,m,off,window,lead,prior,split):
    p=folder/f'{h}-{mode}';n=w.joint.physics_steps
    try:
        w.ctl.enable_reach_repair(float(w.data.time))
        policy=(TimedTreatment,FirstProtect,DelayedTreatment)[mode](h,ix,area,m,off)
        r=run_one(w,p,policy,task='choice',target='dynamic',horizon=window)
        motion=r['target_execution'];hist=r['history'];onset=hist.get('first_sustained_onset_s')
        gate=hard_rows(p,w.model) if list((p/'w55-f').glob('control-*.npz')) else None
        trigger=w.ctl.reach_summary
        commits=[x for x in r['events'] if x['event']=='support_commit']
        took=confirmed(hist,motion)
        arrival=None;paired_delay=None;quick=None
        if mode==WAIT:
            base=next(x for x in prior['branches'] if x['history']==h)
            quick=base['sustained_onset_s']
            paired_delay=None if onset is None else onset-quick
            desired=motion['delay']['requested_s'];span=motion['hold_elapsed_s']
            arrival=bool(took and abs(onset-desired)<=m.tolerance_s and DELAY_RANGE[0]<=paired_delay<=DELAY_RANGE[1]
                    and span is not None and .50-1e-8<=span<=.50+.002+1e-8 and any(x['option']==WAIT and x['b0_mode']==1 and TARGET in x['pair'] for x in commits))
        elif mode==QUICK:
            desired=motion['transfer_plan']['expected_load_s']
            arrival=bool(took and motion['actual_prior_transfer'] is not None and abs(onset-desired)<=m.tolerance_s)
        else:
            desired=None
            arrival=bool(commits and commits[0]['option']==PROTECT and commits[0]['b0_mode']==0 and commits[0]['action'][3]==.09)
        accepted=bool(r['success'] and arrival and gate and gate['bad_ticks']==0)
        d=dict(history=h,mode=mode,option=LABELS[mode],exit_status='physical_result',route_complete=r['success'],local_pass=arrival,accepted=accepted,
            stop=r['reason'],query_steps=r['query_steps'],end_s=r['query_end_s'],home_error_m=r['home_error_m'],progress_m=r['progress_m'],
            stable=r['terminal_stability_100ms'],sustained_reload=took,measured_onset_s=onset,requested_s=desired,reference_quick_s=quick,
            actual_delay_s=paired_delay,hold_s=motion.get('hold_elapsed_s'),actual_grid_first_s=motion['first_grid_load_s'],
            first_load=motion['actual_first'],peak_overlap=hist['max_overlap_fraction'],continuous_s=hist['max_loaded_s'],
            whole_sole_impulse_Ns=hist['target_whole_sole_impulse_Ns'],target=motion['target_id'],chosen=motion['chosen'],
            work_J=lead+r['absolute_work_J'] if r['success'] else None,observed_partial_or_full_J=lead+r['absolute_work_J'],
            wbc=trigger,hard_rows=gate,public_state=read(p/'intervention.json')['robot_control_observation_digest'],
            result_sha256=sha(p/'result.json'),split_sha256=sha(folder/'split.json'))
        save(folder/f'{h}-{mode}-exit.json',d)
        return 0
    except BaseException as e:
        (folder/f'{h}-{mode}-error.txt').write_text(traceback.format_exc())
        save(folder/f'{h}-{mode}-exit.json',dict(history=h,mode=mode,exit_status='technical_interruption',error=type(e).__name__,
            query_steps=int(w.joint.physics_steps-n),accepted=False,route_complete=False))
        return 1

def execute(key):
    a=read(ADMISSION);job=a['authorized'][key]
    reg=read(CFG/'next-evidence-v2.json')
    assert sha(CFG/'next-evidence-v2.json')==a['v2_sha256'] and reg['budget_caps_not_quotas']['B1_repaired_task_24s']==20
    assert all(sha(OUT/n)==v for n,v in a['gates'].items())
    for fn,h in a['source_digests'].items():
        file=(R/fn) if fn in ('branch.py','register.py','wbc.py','wait.py') else ROOT/'scripts/w63/next'/fn
        if fn=='confirmation.py':file=ROOT/'scripts/w63/causal/confirmation.py'
        assert sha(file)==h
    assert a['prior_B1']+sum(len(z['modes'])*2 for z in a['authorized'].values())<=20
    assert read(OUT/'repair-wbc-admission.json')['gate'][key]['admissible_R2']
    assert sha(J/key/'receipt.json')==job['source_receipt_sha256'] and sha(J/key/'split.json')==job['original_split_sha256']
    old=read(J/key/'receipt.json');base=old['parent'];original=read(J/key/'split.json')
    assert sha(J/base['registered_job']/'support/registration.json')==base['original_registration_sha256']
    prior=None
    if job['modes']==[WAIT]:
        gate=read(OUT/'repair-wait-screen.json')['rows'][key]
        previous=BASELINE/key.replace('rv3-value-','next-b1-timed-')/'receipt.json'
        assert gate['eligible_R1'] and sha(previous)==gate['paired_quick_sha256']
        prior=read(previous);assert prior['status']=='pair_verified'
    else:assert job['modes']==[QUICK,PROTECT]
    groups=json.loads(os.environ['W61_PAIR_CPUS']);assert len(groups)==2
    source=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert source==os.environ['W63_REPAIR_SOURCE']
    folder=JOBS/job['name'];folder.mkdir(parents=True,exist_ok=True)
    rec=dict(job=folder.name,parent=key,stage='B1',case='A',seed=job['seed'],material=job['material'],source_commit=source,
        registration_sha256=sha(ADMISSION),started=now(),authorized_modes=job['modes'],acquisition_steps=0,common_steps=0,
        issued=0,query_steps=0,training_updates=0,branches=[],deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    with (folder/'acquisition.json').open('x') as f:json.dump(rec,f)
    def close(reason):
        rec.update(status=reason,finished=now(),physics_steps=rec['acquisition_steps']+rec['common_steps']+rec['query_steps'])
        save(folder/'receipt.json',rec);print(now(),key,reason,rec['physics_steps'],flush=True)
    print(now(),'single acquisition',key,flush=True)
    w=acquire(folder/'support','A',base['material'],base['seed'],mixins=(ReachableSupport,TargetControl,CurrentChartProjection),
        registry_factory=ContactRegistry,source_epoch_version=VERSION)
    rec.update(acquisition_steps=int(w.joint.physics_steps),source_sha256=w.prefix_sha)
    if w.stop or w.registry.geometry is None or w.prefix_sha!=base['native_prefix_sha256']:
        close(w.stop or 'unmatched_source');return
    at=float(w.data.time)
    if at+2.>12.:close('prefix_limit');return
    valid,reason=common_prefix(w,folder/'common',at)
    rec['common_steps']=int(w.joint.physics_steps-rec['acquisition_steps'])
    if valid is None:close(reason);return
    ix,area,certificate=valid;fork=float(w.data.time)
    g=w.joint.ground;mapping={i:list(k) for k,i in g.ids.items()};cells=[mapping[i] for i in ix]
    identity=digest_array(integration(w));ctx=public_state(w)
    if (identity!=original['robot_integration_state_sha256'] or cells!=original['treated_cell_keys'] or
        abs(fork-original['fork_s'])>1e-8 or ctx['target']!=original['pre_action_public']['target']):
        close('original_fork_mismatch');return
    m=Margin(**read(OUT/'r1-contact.json')['calibration']['frozen'])
    offset=read(OUT/'b1-timing-admission.json')['calibration']['signed_median_body_m']
    planner=wait_plan if job['modes']==[WAIT] else screen
    plan=planner(ctx['target'],m,fork,w.ctl.plan_publication[TARGET],w.mission.v,w.data.xmat[w.base].reshape(3,3),at+11.,offset)
    split=dict(robot_integration_state_sha256=identity,parent_support_sha256=w.prefix_sha,confirmed_release_s=w.registry.release,
        fork_s=fork,registered_fork_s=at,absolute_end_s=at+24.,treated_cell_keys=cells,pre_action_public=ctx,
        compatibility=certificate,common_work_J=w.work_j,live_plan=plan)
    save(folder/'split.json',split);rec.update(fork_s=fork,split_sha256=sha(folder/'split.json'))
    if not plan.get('available',plan.get('eligible')):close('live_action_masked');return
    assert rec['acquisition_steps']+rec['common_steps']<=60000
    lead=w.work_j;window=at+24.-fork
    for mode in job['modes']:
        if mode==PROTECT and not rec['quick_qualified']:
            close('protect_blocked_by_same_parent_quick');return
        pids={}
        for hist,cpu in zip(job['paired'],groups):
            with (folder/f'{hist}-{mode}-issued.json').open('x') as f:
                json.dump(dict(parent=key,history=hist,mode=mode,source=source,split=rec['split_sha256'],at=now(),remaining_s=window),f)
            rec['issued']+=1
            pid=os.fork()
            if pid==0:
                os.sched_setaffinity(0,cpu)
                os._exit(single(w,folder,mode,hist,ix,area,m,offset,window,lead,prior,split))
            pids[pid]=hist
        print(now(),key,'paired',LABELS[mode],fork,pids,flush=True)
        replies=[]
        for pid,hist in pids.items():
            _,status=os.waitpid(pid,0);file=folder/f'{hist}-{mode}-exit.json'
            b=read(file) if file.exists() else dict(history=hist,mode=mode,accepted=False,route_complete=False,
                exit_status='technical_interruption',exit_code=os.waitstatus_to_exitcode(status),query_steps=None)
            replies.append(b)
            if b['query_steps'] is not None:rec['query_steps']+=b['query_steps']
        paired=bool(replies[0].get('public_state') and replies[0]['public_state']==replies[1].get('public_state'))
        for b in replies:b['matched_public']=paired
        passed=paired and all(b['accepted'] for b in replies)
        if mode==QUICK:rec['quick_qualified']=passed
        rec['branches'].extend(replies)
        save(folder/f'pair-{mode}.json',dict(job=folder.name,mode=mode,qualified=passed,branches=replies,at=now()))
        print(now(),key,'pair_closed',mode,passed,flush=True)
    close('all_qualified' if all(b['accepted'] and b['matched_public'] for b in rec['branches']) else 'closed_with_failures')
if __name__=='__main__':execute(sys.argv[1])
