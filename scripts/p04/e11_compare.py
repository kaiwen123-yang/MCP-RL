"""CPU-only matched scoring of the five E11 execution filters, no simulation steps."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

from pathlib import Path
import itertools
import numpy as np
from p03.e11_signal import BW, panel_metrics
from p03.e11_work import model, sphere
from p04.e11_dose import (ACTOR, MATRIX, ORDER, ROOT, REV, check, closed, failures, halves,
                           now, read, save, sha)

ID = 'P04-dev-E11-compare-7321-512'
N = 384
W = ('initial', 'common', 'post', 'late')
FEATURES = ('progress_m', 'requested_m', 'side_m', 'work_J', 'work_J_per_m', 'loaded_travel_mm',
            'raw25_rms', 'actual25_rms_rad', 'actual25_share', 'joint25_rms_rad', 'fz25_rms_N',
            'torque25_rms_Nm', 'gyro25_rms_rad_s', 'peak_tilt_deg', 'min_height_m',
            'air_feet', 'transfer_feet', 'two_diagonals', 'fresh_diagonals', 'max_clearance_mm',
            'no_loaded_foot_fraction', 'one_loaded_foot_fraction', 'longest_air_ms')
RULES = dict(
    denominators='384 commanded worlds. 320 scheduled stops. Full completion required for 50 Hz joint and dense_joint. '
                 'Each command draw is shared across groups. A single actor. No independent-seed claim.',
    clocks='Trial failure is first 20 ms decision endpoint with any termination. Independent 2 ms first limit and '
           'warning ticks are recorded through this endpoint only. -1 is unobserved. Earlier warning != termination. '
           'Control and torque are sampled at 2 ms. The last 0.2 ms force evaluation precedes the state endpoint.',
    windows='1 s each, scheduled stops. initial starts at t=0. common ends before the first failing decision across '
            'all five doses for that world, or at 12 s if all complete. post starts at release, late 0.2 s later. '
            'No failing decision or post-reset tail. post and late allow subsequent failure, separately count full trials.',
    gait='All criteria confined to each window. Air requires Fz <1 N and sphere clearance >1 mm for 21 consecutive '
         '2 ms samples (40 ms span). A transfer foot requires a later 40 ms run of load >=10% XML body weight. '
         'Two diagonals requires both FL/RR and FR/RL each loaded together for 40 ms. Fresh requires each member '
         'previously airborne under the same criterion. Kinematic/contact proxies only. The PPO has no discrete '
         'swing authorization interface, so these events cannot prove native command attribution.',
    power='500 Hz sampled absolute joint work. J/m only with progress >= half requested and >1 mm. '
          'Loaded travel sums sphere-bottom tangential speed over feet at >=10% body weight. No slip-rate claim.',
    spectrum='Per-channel RMS at 25 Hz pooled by mean square. Raw actor at 50 Hz Nyquist, all others at 500 Hz. '
             'Actual share uses all 12 held targets sampled at 500 Hz after demeaning, not selected endpoints.',
    precision='Clip fraction counts joints changed by the hard target clamp. Torque at limit uses 1e-5 Nm tolerance. '
              'First 2 ms joint limit excess uses 1e-6 rad. Pair comparisons require the same world and finite values.')


def q(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return dict(n=len(v), p05_p50_p95=np.percentile(v, [5,50,95]).tolist() if len(v) else None)


def first_ms(mask):
    """First positive endpoint on the 500 Hz clock per world. Time axis first."""
    return np.where(mask.any(0), (mask.argmax(0)+1)*2, -1)


def spans(mask):
    """Number of consecutive positive samples up to each instant, with reset at the first tick."""
    t = np.arange(1, mask.shape[1]+1)[None,:,None]
    return t - np.maximum.accumulate(np.where(mask, 0, t), axis=1)


def gait(fz, clearance):
    air = spans((fz < 1.) & (clearance > .001))
    lifted = np.maximum.accumulate(air >= 21, axis=1)
    high = fz >= .1*BW
    transfer = (spans(high & lifted) >= 21).any(1)
    def diagonal(loaded):
        pair = loaded[:,:,[0,1]] & loaded[:,:,[3,2]]
        return (spans(pair) >= 21).any(1).all(1)
    return dict(air_feet=lifted[:,-1].sum(1), transfer_feet=transfer.sum(1),
                two_diagonals=diagonal(high), fresh_diagonals=diagonal(high & lifted),
                max_clearance_mm=clearance.max((1,2))*1000,
                no_loaded_foot_fraction=(high.sum(2)==0).mean(1),
                one_loaded_foot_fraction=(high.sum(2)==1).mean(1),
                longest_air_ms=np.maximum(0, air.max((1,2))-1)*2)


def component(a):
    n = a.shape[1]
    check(n in (50,500), '1 s spectrum')
    ac = a.astype(float) - a.mean(axis=1, keepdims=True, dtype=float)
    c = np.fft.rfft(ac, axis=1)[:,25] / n
    bin_power = np.mean(np.abs(c)**2, axis=1) * (1 if n==50 else 2)
    total = np.mean(ac**2, axis=(1,2))
    fraction = np.divide(bin_power, total, out=np.full(len(a), np.nan), where=total>1.e-18)
    return np.sqrt(bin_power), fraction


def extract(x, dense, heading, starts, ids):
    """Only include worlds observed through the end of this window, even on failed trajectories."""
    chosen = ids[(starts[ids] >= 0) & (starts[ids]+50 <= x['first'][ids])]
    result = {k:np.full(N, np.nan) for k in FEATURES}
    for off in range(0,len(chosen),24):
        i = chosen[off:off+24]
        h = i[:,None]
        t = starts[h]*10+np.arange(500)
        decisions = starts[h]+np.arange(50)
        yaw, request = heading[t//10,h], x['request'][t//10,h]
        pose, vel, force, torque, u = (dense[k][t,h].astype(float)
                                      for k in ('qpos','qvel','fz','torque','ctrl'))
        raw = dense['normalized_actor'][decisions,h]
        prev = np.where((t==0)[:,:,None], x['q0'][h,:2], dense['qpos'][np.maximum(t-1,0),h,:2])
        dp = pose[:,:,:2]-prev
        forward = (np.cos(yaw)*dp[:,:,0] + np.sin(yaw)*dp[:,:,1]).sum(1)
        side = (np.cos(yaw)*dp[:,:,1] - np.sin(yaw)*dp[:,:,0]).sum(1)
        travel = request.sum(1)*.002
        work = np.abs(vel[:,:,6:]*torque).sum((1,2))*.002
        centres, speed = sphere(pose.reshape(-1,19), vel.reshape(-1,18))
        clearance = centres.reshape(len(i),500,4,3)[:,:,:,2]-.022
        loaded_distance = (np.linalg.norm(speed.reshape(len(i),500,4,2), axis=3)*(force>=.1*BW)).sum((1,2))*2
        rms, share = component(u)
        upright = 1-2*(pose[:,:,4]**2+pose[:,:,5]**2)
        check(all(np.isfinite(a).all() for a in (pose,vel,force,torque,u,raw)), 'nonfinite retained window')
        values = dict(progress_m=forward, requested_m=travel, side_m=side, work_J=work,
                      work_J_per_m=np.divide(work, forward, out=np.full(len(i),np.nan),
                                             where=(forward>.001) & (forward>=.5*travel)),
                      loaded_travel_mm=loaded_distance, raw25_rms=component(raw)[0],
                      actual25_rms_rad=rms, actual25_share=share, joint25_rms_rad=component(pose[:,:,7:])[0],
                      fz25_rms_N=component(force)[0], torque25_rms_Nm=component(torque)[0],
                      gyro25_rms_rad_s=component(vel[:,:,3:6])[0],
                      peak_tilt_deg=np.degrees(np.arccos(upright.min(1).clip(-1.,1.))),
                      min_height_m=pose[:,:,2].min(1), **gait(force,clearance))
        check(values.keys()==result.keys(), 'untracked feature')
        for name, value in values.items():
            result[name][i] = value
    return result


def telemetry(x, dense, alpha, cfg, mj):
    """Reconstruct both actuator targets. Report measured first crossings, including failed episodes."""
    first = x['first']
    indices = mj.actuator_trnid[:,0]
    qlo, qhi = mj.jnt_range[indices].T.astype(np.float32)
    ulo, uhi = mj.actuator_ctrlrange.T.astype(np.float32)
    tlo, thi = mj.actuator_forcerange.T.astype(np.float32)
    scale = np.asarray(cfg['action_scale'], dtype=np.float32)
    raw = dense['normalized_actor']
    prev = np.concatenate((np.zeros_like(raw[:1]),raw[:-1]))
    keep = np.arange(600)[:,None] <= first
    clips, error = [], []
    for j, action in enumerate(halves(prev, raw, alpha)):
        target = x['q0'][None,:,7:] + scale*action
        target[:,:,::3] += x['bias'].astype(np.float32)[:,:,None]
        clamped = np.clip(target, ulo, uhi)
        clips.append(((clamped!=target).sum(2)*keep).sum(0))
        for phase in range(j*5,j*5+5):
            error.append(float(np.max(abs(dense['ctrl'][phase::10][keep]-clamped[keep]))))
    check(max(error) < 3.e-5, 'target replay')
    t = np.arange(6000)[:,None]
    valid = (t//10 <= first)
    p = dense['qpos']
    joint = p[:,:,7:]
    tau = dense['torque']
    sat = ((tau<=tlo+1.e-5) | (tau>=thi-1.e-5)).sum(2)
    spent = valid.sum(0)*12
    by_world = dict(clip_first=clips[0], clip_second=clips[1], targets_per_half=keep.sum(0)*12,
                    torque_limit_samples=(sat*valid).sum(0), torque_samples=spent,
                    first_warning_ms=first_ms((dense['warning']!=0)&valid),
                    first_torque_limit_ms=first_ms((sat>0)&valid),
                    first_joint_limit_ms=first_ms((((joint<qlo-1.e-6)|(joint>qhi+1.e-6)).any(2))&valid),
                    first_fall_proxy_ms=first_ms(((p[:,:,2]<.12)|(1-2*(p[:,:,4]**2+p[:,:,5]**2)<.36))&valid))
    report = dict(max_error_rad_by_phase=error, clipped_targets_by_half=[int(z.sum()) for z in clips],
                  target_count_per_half=int(by_world['targets_per_half'].sum()),
                  clipped_fraction_by_half=[float(z.sum()/by_world['targets_per_half'].sum()) for z in clips],
                  torque_limit_fraction=float(by_world['torque_limit_samples'].sum()/spent.sum()))
    for k,z in by_world.items():
        if k.endswith('_ms'):
            report[k]=q(z[z>=0])
    return report, by_world


def windows(data, full, ids):
    out = {}
    for label in W:
        v = {k:data[label+'__'+k][ids] for k in FEATURES}
        observed = np.isfinite(v['progress_m'])
        out[label] = dict(requested=len(ids), observed=int(observed.sum()),
                          complete=int((observed & full[ids]).sum()),
                          any_air=int((v['air_feet']>0).sum()), any_transfer=int((v['transfer_feet']>0).sum()),
                          two_diagonals=int((v['two_diagonals']==1).sum()),
                          fresh_diagonals=int((v['fresh_diagonals']==1).sum()),
                          physical_and_joint=int(((v['fresh_diagonals']==1)&data['joint'][ids]).sum()),
                          measures={k:q(z) for k,z in v.items()})
    return out


def score(code, src, metadata, x, common, cfg, mj, reference, dest):
    with np.load(src/'native500.npz') as z:
        check(float(z['dt'])==.002, 'native clock')
        dense = {k:z[k] for k in ('qpos','qvel','fz','torque','ctrl','warning','normalized_actor')}
    check(all(np.array_equal(dense[a][9::10], x[b], equal_nan=True)
              for a,b in [('qpos','pose'),('qvel','vel'),('ctrl','ctrl'),('warning','warning')]), '500 Hz alignment')
    ids = np.flatnonzero(x['stop']>=0)
    full = x['first']==600
    base, stop = panel_metrics(x, ids, full[ids], dense['qvel'])
    check(base['counts']['joint']==metadata['stop']['total']['counts']['joint'], 'legacy score')
    control, data = telemetry(x, dense, int(code)/100, cfg, mj)
    data.update({k:x[k] for k in ('first','reason','stop','restart','groups')})
    data.update(full=full, fall=(x['reason']&1)!=0, common_end=common,
                fall_ms_from_stop=np.where((x['stop']>=0)&((x['reason']&1)!=0),
                                           (x['first']+1-x['stop'])*20, np.nan))
    for k in ('joint','dense_joint','settled','before','progress','speed'):
        data[k] = np.zeros(N, dtype=bool)
        data[k][ids] = stop[k]
    for k in ('ctrl','torque'):
        # Compare the first observed response to delay10 before independent closed-loop states accumulate.
        data[k+'_first_decision'] = dense[k][:10].copy()
        if reference is not None:
            delta = abs(data[k+'_first_decision']-reference[k+'_first_decision'])
            first = first_ms(delta.max(2)>1.e-5)
            data[k+'_delta_onset_ms'] = first
            control[k+'_delta_onset_ms_vs_delay10'] = q(first[first>=0])
            control[k+'_delta_rms_at_2ms_vs_delay10'] = q(np.sqrt((delta[0]**2).mean(1)))
    data['initial_actor'] = dense['normalized_actor'][0].copy()
    if reference is not None:
        control['first_actor_max_error'] = float(abs(data['initial_actor']-reference['initial_actor']).max())
        check(control['first_actor_max_error']<1.e-5, 'initial actor drift')
    heading = np.cumsum(.02*x['omega'],axis=0)
    starts = dict(initial=np.zeros(N,dtype=int), common=common-50, post=x['restart'], late=x['restart']+10)
    for label, start in starts.items():
        sample = extract(x,dense,heading,start,ids)
        data.update({label+'__'+k:v for k,v in sample.items()})
    dest_file = dest/f'cases-{code}.npz'
    with dest_file.open('xb') as f:
        np.savez_compressed(f, **data)
    by_group = {}
    for j,name in enumerate(x['groups']):
        idx = np.arange(j*32,j*32+32)
        falls = data['fall'][idx]
        by_group[str(name)] = dict(n=32, completed=int(full[idx].sum()), falls=int(falls.sum()),
                                    before_stop=int((falls&(x['first'][idx]<x['stop'][idx])).sum()),
                                    joint=int(data['joint'][idx].sum()) if x['stop'][idx[0]]>=0 else None)
    common_failed = ids[common[ids]<600]
    row = dict(source=str(src), source_summary_sha=sha(src/'summary.json'), cases_sha=sha(dest_file),
               artifact_sha=metadata['metrics']['artifact_sha256'], native_sha=metadata['native_sha'],
               alpha=int(code)/100, legacy=base, failures=failures(x), control=control, groups=by_group,
               windows=windows(data,full,ids),
               common_failed_subset=windows(data,full,common_failed)['common'])
    return data, row


def matched(a,b,ids):
    binary = {}
    for k in ('full','fall','joint','dense_joint'):
        left,right = a[k][ids], b[k][ids]
        binary[k] = dict(left_only=int((left&~right).sum()), right_only=int((~left&right).sum()),
                         both=int((left&right).sum()), neither=int((~left&~right).sum()))
    delta = {}
    for w in W:
        delta[w] = {}
        for k in ('progress_m','work_J','work_J_per_m','actual25_rms_rad','fz25_rms_N',
                  'torque25_rms_Nm','peak_tilt_deg','longest_air_ms'):
            field = w+'__'+k
            diff = b[field][ids]-a[field][ids]
            delta[w][k] = dict(q(diff), positive=int((diff>0).sum()), negative=int((diff<0).sum()))
    return dict(scheduled=len(ids),binary=binary,right_minus_left=delta)


def run():
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0', 'W61 lease')
    sources = {code:closed(code) for code in ORDER}
    panels = {}
    for code,(src,_) in sources.items():
        with np.load(src/'commands.npz') as z:
            x = panels[code] = dict(z)
        for k in ('q0','v0','request','phases','omega','down_N','bias','cue','stop','restart','groups'):
            check(np.array_equal(x[k],panels['000'][k]), 'matched input '+k)
    ids = np.flatnonzero(x['stop']>=0)
    check(len(ids)==320 and len(x['first'])==N, 'denominator')
    common = np.minimum.reduce([z['first'] for z in panels.values()])
    cfg = read(ROOT/'experiments/terrain_memory/p02x/rigid.json')
    mj,_,pin = model()
    out = ROOT/'work/p04'/ID
    out.mkdir(parents=True, exist_ok=False)
    m = dict(id=ID, source=REV, started=now(), rules=RULES, xml_sha=pin, checkpoint=ACTOR, matrix_sha=MATRIX,
             driver_sha=sha(Path(__file__)), new_physics_steps=0, updates=0, passed=False)
    save(out/'issued.json',m)
    data = {}
    rows = {}
    for code,(src,metadata) in sources.items():
        data[code], rows[code] = score(code,src,metadata,panels[code],common,cfg,mj,data.get('000'),out)
        save(out/f'score-{code}.json',rows[code])
        print(code, rows[code]['legacy']['counts'], rows[code]['failures'], flush=True)
    pairs = {a+'__'+b:matched(data[a],data[b],ids) for a,b in itertools.combinations(ORDER,2)}
    save(out/'summary.json', dict(m,ok=True,finished=now(),arms=rows,pairs=pairs))


if __name__ == '__main__':
    run()
