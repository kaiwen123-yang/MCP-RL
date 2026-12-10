"""One live acquisition per registered development parent, two COW histories at a time.
Run only through p01.runner and the shared D57 lease. A closed negative is still evidence.
"""
import os, sys, json, traceback, math
import numpy as np
from p01.protocol import CFG, R, ROOT, H, JOBS, head, check, require, read, sha
from w63.next.registry import J, now
from w63.next.contact import ContactRegistry, TargetControl, Margin, paired_policy, TARGET
from w63.next.execution_gate import hard_rows
from w63.causal.confirmation import confirmed
from w63.ab_physics import acquire, run_one
from w63.cd_projection import CurrentChartProjection
from w63.fr_causal_epoch import VERSION
from w63.reorient_oracle_physics import common_prefix, public_state, digest_array, integration
from w62.motion.world import save


def native(paths, registered_start=None):
    n, total, last = 0, 0., None
    if registered_start is not None:
        last = round(registered_start*5000)
    for path in paths:
        for f in sorted(path.glob('actuation-*.npz')):
            with np.load(f) as a:
                x = a['signal'].astype(float)
            ticks = np.rint(x[:,0]*5000).astype(np.int64)
            require((last is None or ticks[0]==last+1) and np.all(np.diff(ticks)==1),'5 kHz gap')
            n += len(x)
            last = ticks[-1]
            total += .0002*float(np.abs(x[:,1:13]*x[:,13:25]).sum())
    return n,total


def one(w, root, mode, h, ix, area, margin, left, reference, common_cert):
    label = f'{h}-{mode}'
    path = root/label
    out = root/(label+'-exit.json')
    start = w.joint.physics_steps
    lead = w.work_j
    try:
        r = run_one(w,path,paired_policy(mode,h,ix,area,margin),task='choice',target='dynamic',horizon=left)
        tx = r['target_execution']
        hist = r['history']
        takes = confirmed(hist,tx)
        commits = [e for e in r['events'] if e['event']=='support_commit']
        same = read(path/'intervention.json')['robot_control_observation_digest']==reference['source_public']
        old = reference['prior_transfer']
        if mode==0:
            signal = any(TARGET in e['pair'] and abs(e['t']-old['t'])<1e-8 and e['option']==0
                         and abs(e['action'][3]-.07)<1e-9 for e in commits)
            local = signal and takes
        elif mode==1:
            signal = bool(commits and commits[0]['option']==1 and commits[0]['b0_mode']==0
                          and abs(commits[0]['action'][3]-.09)<1e-9)
            local = signal
        elif mode==3:
            signal = bool(tx['chosen'] and tx['chosen']['option']==3 and not tx['chosen']['guided'])
            local = signal and tx['outcome']=='passed_clear' and tx['first_grid_load_s'] is None
        else:
            raise ValueError('not registered')
        cert = hard_rows(path,w.model) if list((path/'w55-f').glob('control-*.npz')) else None
        safe = bool(cert and cert['samples']>0 and not cert['bad_ticks'] and
                    math.isfinite(cert['max_native_tolerance_fraction']))
        split = read(root/'split.json')
        n, work = native((root/'common',path),split['registered_fork_s'])
        safe = safe and common_cert['bad_ticks']==0 and math.isfinite(common_cert['max_native_tolerance_fraction'])
        safe = safe and (not r['success'] or cert['samples']+common_cert['samples']==12000)
        metered = bool(n>0 and abs(work-lead-r['absolute_work_J'])<.0005 and
                       (not r['success'] or n==120000))
        good = bool(r['success'] and same and local and metered and safe)
        technical = r['reason']=='technical_interruption'
        record = dict(mode=mode,history=h,exit_status='technical_interruption' if technical else 'physical_result',accepted=good,
            public_digest=read(path/'intervention.json')['robot_control_observation_digest'],
            common_hard_rows=common_cert,hard_pass=bool(safe),wall_s=r['wall_s'],progress_m=r['progress_m'],
            first_rr=tx['actual_first'],RR_peak_Fz_N=tx['RR_peak_Fz_N'],
            target_impulse_Ns=hist['target_whole_sole_impulse_Ns'],max_overlap_fraction=hist['max_overlap_fraction'],
            actual_end_s=r['query_end_s'],registered_start_s=split['registered_fork_s'],
            route_complete=r['success'],local_pass=local,commit_pass=signal,sustained_reload=takes,
            matched_public=same,stop=r['reason'],query_steps=r['query_steps'],native_samples=n,
            hard_rows=cert,metered=metered,work_J=work if metered and r['success'] else None,
            observed_partial_or_full_J=lead+r['absolute_work_J'],reference_90_J=reference['work_J'],
            onset_s=hist.get('first_sustained_onset_s'),interference_s=hist.get('interference_s'),
            home_error_m=r['home_error_m'],terminal_stability=r['terminal_stability_100ms'],
            slip_m=r['slip_m'],peak_N=r['max_vertical_force_N'],outcome=tx['outcome'],
            target=tx['target_id'],chosen=tx['chosen'],first_grid_load_s=tx['first_grid_load_s'],
            split_sha256=sha(root/'split.json'),result_sha256=sha(path/'result.json'))
        from p01.gait import full_query
        try:
            record['gait'] = full_query(root/'common',path,r)
        except Exception as exc:
            # An analysis exception must not erase the sealed physical trajectory.
            record['gait_error'] = type(exc).__name__
            (root/(label+'-gait-error.txt')).write_text(traceback.format_exc())
        save(out,record)
        return 0
    except BaseException as e:
        (root/(label+'-error.txt')).write_text(traceback.format_exc())
        save(out,dict(mode=mode,history=h,exit_status='technical_interruption',error=type(e).__name__,
                      query_steps=int(w.joint.physics_steps-start),accepted=False))
        return 1


def run(key):
    require(__debug__ and head()==os.environ['P01_COMMIT'],'changed runtime')
    panel = check()['cases'][key]
    parent = panel['parent']
    ref = read(R/(parent.replace('rv3-value','b1-timed')+'.json'))
    adm = read(R/'b1-timing-admission.json')['evidence'][parent]
    orig = J/parent
    require(sha(orig/'receipt.json')==adm['prior_sha256'],'parent')
    prior = read(orig/'receipt.json')
    p = prior['parent']
    require(p['case']=='A' and sha(orig/'split.json')==prior['split_sha256'],'parent split')
    require(sha(J/p['registered_job']/'support/registration.json')==p['original_registration_sha256'],'source')
    groups = json.loads(os.environ['W61_PAIR_CPUS'])
    require(len(groups)==2 and all(groups) and not set(groups[0]).intersection(groups[1]),'atomic pair lease')
    root = JOBS/key
    root.mkdir(parents=True,exist_ok=False)
    rec = dict(job=key,parent=parent,case='A',source_commit=head(),protocol_sha256=sha(CFG),started=now(),
               material=p['material'],seed=p['seed'],stage='P01',arms=panel['arms'],deadline=None,
               wall_deadline_enabled=False,kill_on_conversation_end=False,training_updates=0,
               acquisitions=1,acquisition_steps=0,common_steps=0,query_steps=0,issued=0,
               branches=[],expected=len(panel['arms'])*2)
    save(root/'acquisition.json',rec)

    def finish(status):
        observed = all(b.get('query_steps') is not None for b in rec['branches'])
        steps = sum(rec[x+'_steps'] for x in ('acquisition','common','query')) if observed else None
        rec.update(status=status,finished=now(),physics_steps=steps)
        save(root/'receipt.json',rec)

    w = acquire(root/'support','A',p['material'],p['seed'],mixins=(TargetControl,CurrentChartProjection),
                registry_factory=ContactRegistry,source_epoch_version=VERSION)
    rec.update(acquisition_steps=int(w.joint.physics_steps),source_sha256=w.prefix_sha)
    at = float(w.data.time)
    if w.stop or w.registry.geometry is None or w.prefix_sha!=p['native_prefix_sha256'] or at+2.>12.:
        return finish(w.stop or 'unmatched_acquisition')
    valid,why = common_prefix(w,root/'common',at)
    rec.update(common_steps=int(w.joint.physics_steps)-rec['acquisition_steps'])
    if valid is None:
        return finish(why)
    ix,area,proof = valid
    old = read(orig/'split.json')
    fork = float(w.data.time)
    digest = digest_array(integration(w))
    keys = {i:list(k) for k,i in w.joint.ground.ids.items()}
    cells = [keys[i] for i in ix]
    if (old['robot_integration_state_sha256']!=digest or old['treated_cell_keys']!=cells
            or abs(fork-old['fork_s'])>1e-8 or w.joint.physics_steps>60000):
        return finish('unmatched_fork')
    save(root/'split.json',dict(robot_integration_state_sha256=digest,parent_support_sha256=w.prefix_sha,
        confirmed_release_s=w.registry.release,fork_s=fork,registered_fork_s=at,absolute_end_s=at+24.,
        treated_cell_keys=cells,pre_action_public=public_state(w),compatibility=proof,common_work_J=w.work_j))
    rec.update(split_sha256=sha(root/'split.json'),fork_s=fork)
    m = Margin(**read(R/'r1-contact.json')['calibration']['frozen'])
    common_cert = hard_rows(root/'common',w.model)
    rec['common_hard_rows'] = common_cert
    for mode in panel['arms']:
        children = {}
        for h,cpus in zip(H,groups):
            refrow = next(b for b in ref['branches'] if b['history']==h)
            with (root/f'{h}-{mode}-issued.json').open('x') as f:
                json.dump(dict(history=h,mode=mode,at=now(),split=rec['split_sha256']),f)
            rec['issued'] += 1
            pid = os.fork()
            if pid==0:
                try:
                    os.sched_setaffinity(0,cpus)
                    os._exit(one(w,root,mode,h,ix,area,m,at+24.-fork,refrow,common_cert))
                except BaseException:
                    traceback.print_exc()
                    os._exit(2)
            children[pid] = h
        for pid,h in children.items():
            _,status = os.waitpid(pid,0)
            f = root/f'{h}-{mode}-exit.json'
            b = read(f) if f.exists() else dict(history=h,mode=mode,accepted=False,query_steps=None,
                                                  exit_status='technical_interruption')
            if status!=0:
                b.update(accepted=False,exit_status='technical_interruption')
            rec['branches'].append(b)
            rec['query_steps'] += b['query_steps'] or 0
        save(root/f'pair-{mode}.json',dict(branches=rec['branches'][-2:],job=key))
        if any(b.get('matched_public') is not True or b['exit_status']!='physical_result'
               for b in rec['branches'][-2:]):
            return finish('technical_or_fork_mismatch')
    finish('observed' if all(b['accepted'] for b in rec['branches']) else 'observed_with_negatives')


if __name__=='__main__':
    run(sys.argv[1])
