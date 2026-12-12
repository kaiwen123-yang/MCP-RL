"""CD01 registered physical development. Linux fork keeps a common full-state prefix.

The only privileged measurements are in scoring. Motion control uses the old
W62/W63 stack, body feedback, geometric setpoints and the past flight clocks.
No controller receives a material identity, material state or history label
after preparation. Neither result opens an older qualification.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
import json
import os
import subprocess
import sys
import traceback

import numpy as np

from .cdaudit import (NAME, PAIRS, HISTORY, FLAGS, BASE, HALF, HZ, CELL, NEW_MARK, NEW_RECT,
                      tick, cells, put, read, sha, evaluate, ensure)

ROOT = Path(__file__).resolve().parents[2]
MODES = ('fixed', 'phase', 'joint')
ROUTES = {'outbound': (7.350, 9.5), 'Shuttle_reverse': (22.750, 30.2)}
WIDTH = .65
# Common rounded P02 development bias. No per-parent inverse at runtime.
BIAS = np.array([.00074, .00006])
LEAD = .012
BOX = .0035
GOAL = NEW_MARK-BIAS
RANGE = np.array([.022, .015])
CORNERS = np.array([(i, j) for i in (-1., -.5, 0., .5, 1.) for j in (-1., -.5, 0., .5, 1.)])*RANGE
PATCH = np.array(list(cells(NEW_RECT)))
LOW, HIGH = PATCH.min(0)*CELL, (PATCH.max(0)+1)*CELL


def registration():
    return dict(id=NAME, source=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                text=True).strip(), development=True, terrain='TM02 reference, uncalibrated',
                parents=PAIRS, histories=HISTORY, preparation='FR swing lifted in (5.15,5.90), independently simulated',
                routes_stamp_end_s=ROUTES, methods=MODES, prefix_s=6.2, physics_hz=HZ,
                new_mark_m=NEW_MARK, rect_m=NEW_RECT, cells=PATCH, common_bias_m=BIAS,
                calibration=str(BASE/'MCP-RL-p02x-a6abc1fd87f6/work/p02x/L4_inverse.json'),
                common_lead_s=LEAD, planning_buffer_m=BOX, local_offset_limit_m=RANGE,
                width_m=WIDTH, narrow_geometry_only=True, narrow_pad_margin_mm=1000*(.15-HALF-abs(NEW_MARK[1])),
                narrow_after_10mm_margin_mm=1000*(.15-HALF-.01-abs(NEW_MARK[1])),
                recorded_endpoint='5 kHz rising edge, <=10 mm and <=30 ms, 201 consecutive 1 N soft samples with >=20% overlap',
                return_requirement='0.70 m progress, within 0.12 m of support endpoint, last 100 ms stable',
                interference='any non-source/target activation of intersected 20 mm cells, including sub-1N',
                denominator=48, new_prefixes=8, noise_repeats=0, G2=False, G3=False, E600=False, **FLAGS)


def avoid(nominal, frame, must_clear):
    """Legal endpoints minimizing strip breach then contact with the dilated cell box."""
    y_limit = WIDTH/2-HALF-BOX
    close = np.all(nominal >= LOW-HALF-BOX) and np.all(nominal <= HIGH+HALF+BOX)
    if not (must_clear and close) and abs(nominal[1]) <= y_limit:
        return np.zeros(2)
    points = nominal+CORNERS@frame
    breach = np.where((points[:, 0] >= .8-HALF) & (points[:, 0] <= 2.2+HALF),
                      np.maximum(np.abs(points[:, 1])-y_limit, 0.), 0.)
    contact = np.maximum(0, np.minimum(points+HALF+BOX, HIGH)-np.maximum(points-HALF-BOX, LOW)).prod(axis=1)
    dist = np.linalg.norm(CORNERS, axis=1)
    idx = np.lexsort((dist, contact if must_clear else np.zeros_like(dist), breach))[0]
    return CORNERS[idx].copy()


def phase_feedback(t, target, lifts, upcoming_rr, allow_hold):
    # Number of transfers to the registered RR lift, conditional on the current pair.
    # Use the most recent three periods measured before the decision only.
    cycle = float(np.median(np.diff(lifts[-4:]))) if len(lifts) >= 4 else .62
    half = float(np.clip(.5*cycle, .26, .38))
    room = target-.20-LEAD-t
    if upcoming_rr and .12 < room <= .19 and allow_hold:
        return 1, float(np.clip(round((room-.07)/.002)*.002, .05, .10))
    candidates = list(range(0 if upcoming_rr else 1, 10, 2))
    n = min(candidates, key=lambda j: abs(room-.07-j*half))
    change = (room-.07-n*half)/(n+1)
    return 0, float(np.clip(round((.07+change)/.002)*.002, .05, .09))


def attach_body(world, route, stamp, commands):
    old = world.mission.update
    m = world.mission

    def servo(t, dt, pos, velocity, ori, omega, standing):
        prev = m.v[:2].copy()
        body, yaw = old(t, dt, pos, velocity, ori, omega, standing)
        outbound = m.phase == 'outbound'
        target = None
        if route == 'Shuttle_reverse' and outbound and t < 8.25:
            # Steer the outgoing RR away from the four protected cells before crossing.
            target = np.array([m.v[0], np.clip((-.056-pos[1])/.42, -.12, .12)])
        elif ((route == 'outbound' and outbound) or (route == 'Shuttle_reverse' and m.phase == 'return')) and t < stamp:
            hip = (world.data.xmat[world.base].reshape(3, 3)@world.ctl.nominal_feet_body[3])[:2]
            h = max(0., stamp-.20-LEAD-t)
            target = (GOAL-pos[:2]-hip-.04*velocity[:2])/(h+.31)
            if outbound:
                target[0] = max(.12, target[0])
            else:
                target[0] = min(0., target[0])
        if target is None or world.ctl.commit:
            return body, yaw
        cap = min(.215, float(m.task['command_speed_m_s']))
        target[1] = np.clip(target[1], -min(.12, cap), min(.12, cap))
        xmax = np.sqrt(max(0., cap**2-target[1]**2))
        target[0] = np.clip(target[0], -xmax, xmax)
        delta = target-prev
        cmd = prev+delta*min(1., .5*dt/max(1e-12, np.max(np.abs(delta))))
        integrated = m.v[:2].copy()
        if outbound:
            integrated[1] = 0.
        m.body_target[:2] += (cmd-integrated)*dt
        m.v[:2] = cmd
        commands.append([t, *cmd, cap, np.max(np.abs(cmd-prev))/dt, *target])
        return m.body_target.copy(), yaw
    m.update = servo


def parent(root, pair, hist):
    from w62.motion.b0 import FootprintB0, RADIUS, TRANSFER
    from w62.motion.world import MotionWorld, PROTOCOL, run_support
    from w63.cd_projection import CurrentChartProjection
    from w63.next.execution_gate import hard_rows
    from w63.reorient_oracle_physics import integration, digest_array
    from p02x.margin import floor_fraction

    ensure(np.array_equal(RADIUS[:2], RANGE), 'changed endpoint limits')
    cfg = read(PROTOCOL)
    cfg.update(id=NAME, support_s=6.2, query_s=24., query_turn_s=11., far_progress_min_m=.70,
               home_radius_m=.12, world_key=[46, -6])
    mat, seed = map(int, pair.split('-'))
    rng = np.random.default_rng(seed)
    cfg['development_cases']['A']['vy'] += float(rng.uniform(-.01, .01))
    cfg['development_cases']['A']['yaw_rad'] += float(rng.uniform(-.008, .008))

    class Guard(CurrentChartProjection, FootprintB0):
        actual = None
        commit = None
        method = None
        stamp = None

        def w62_decide(self, t, mission, mq, grf, mask):
            cmd = TRANSFER.copy()
            if self.method in ('phase', 'joint') and not self.commit and self.stamp-2.0 <= t < self.stamp:
                past = [s['time_s'] for s in self.applied_trajectories if s['leg']==3]
                mode, cmd[3] = phase_feedback(t, self.stamp, past, 3 in self.next_pair, mask[1])
                return mode, cmd
            return 0, cmd

        def _start_swing(self, t, leg, *args):
            self.actual = (t, leg)
            super()._start_swing(t, leg, *args)
            self.actual = None

        def _foot_shift(self, t, leg, nominal, mq):
            actual = self.actual == (t, leg)
            unit = mq['R'][:2, 0]
            unit = unit/np.linalg.norm(unit)
            frame = np.array([unit, [-unit[1], unit[0]]])
            point = nominal[:2]
            req = np.zeros(2)
            action = np.zeros(2)
            decision = 'default'
            if self.method is None and leg == 1 and 5.15 < t < 5.90:
                req = frame@(NEW_MARK-point) if hist == 'loaded' else np.array([.022, -.015])
                action = np.clip(req, -RANGE, RANGE)
                decision = 'prepare'
            if self.method is not None:
                seeking = leg == 3 and self.commit is None and abs(t+.20+LEAD-self.stamp) <= .0300001
                if seeking:
                    req = frame@(GOAL-point)
                    action = np.clip(req, -RANGE, RANGE)
                    prediction = point+frame.T@action+BIAS
                    miss = float(np.linalg.norm(prediction-NEW_MARK))
                    if actual:
                        self.commit = dict(lift_s=t, predicted_xy=prediction, planned_miss_mm=miss*1000,
                             guaranteed_overlap=floor_fraction(prediction, NEW_RECT, BOX),
                             predicted_upper_mm=1000*np.linalg.norm(np.abs(prediction-NEW_MARK)+BOX))
                    # A clipped but legal attempt stays in the denominator even
                    # when predicted to miss. Only measured contact can score.
                    decision = 'RR_attempt'
                elif self.method == 'joint':
                    action = avoid(point, frame, t < self.stamp+.40)
                    req = action.copy()
                    decision = 'protect'
            if actual:
                self.endpoint_log.append(dict(t=t, leg=int(leg), mode=decision, nominal=point.copy(),
                                              requested_local=req, applied_local=action,
                                              endpoint=point+frame.T@action))
            return np.r_[frame.T@action, 0.], 0., False

    folder = root/'physics'/f'{pair}-{hist}'
    folder.mkdir()
    put(folder/'prefix.issued', dict(pair=pair, hist=hist, config=cfg, pid=os.getpid(),
        cores=sorted(os.sched_getaffinity(0)), **FLAGS), True)
    prefix = folder/'prefix'
    w = MotionWorld(prefix, 'A', mat, cfg, (Guard,))
    w.ctl.endpoint_log = []
    w.ctl.w62_target_xy = None
    g = w.joint.ground
    g.interior = lambda xy: .8+g.half <= xy[0] <= 2.2-g.half and abs(xy[1]) <= WIDTH/2-g.half
    run_support(w)
    w.flush()
    pre = dict(stop=w.stop, error=w.error, steps=w.joint.physics_steps,
               integration_sha256=digest_array(integration(w)), state_sha256=sha(prefix/'support-end.npz'),
               endpoint=w.ctl.endpoint_log,
               hard=hard_rows(prefix, w.model) if list((prefix/'w55-f').glob('control-*.npz')) else None)
    put(folder/'prefix.json', pre, True)
    if w.stop or not pre['hard'] or pre['hard']['bad_ticks']:
        put(folder/'blocked.json', dict(reason=w.stop or 'prefix_hard', count=6), True)
        return
    for route, (stamp, end) in ROUTES.items():
        for method in MODES:
            key = f'{route}-{method}'
            dest = folder/key
            put(folder/(key+'.issued'), dict(pair=pair, hist=hist, route=route, stamp=stamp, end=end, method=method,
                prefix_sha256=sha(folder/'prefix.json'), state_sha256=pre['state_sha256'], **FLAGS), True)
            pid = os.fork()
            if not pid:
                try:
                    ensure(digest_array(integration(w)) == pre['integration_sha256'], 'fork mismatch')
                    w.branch_outputs(dest)
                    w.ctl.method = method
                    w.ctl.stamp = stamp
                    w.ctl.endpoint_log = []
                    commands = []
                    if method == 'joint':
                        attach_body(w, route, stamp, commands)
                    w.advance(round(end*500))
                    w.save_trajectory()
                    body = np.array(commands).reshape(-1, 7)
                    np.savez_compressed(dest/'body.npz', t_vx_vy_cap_maxaccel_goalxy=body)
                    v = np.linalg.norm(body[:, 1:3], axis=1)
                    cmd_bad = int(np.sum((v > .2150001) | (np.abs(body[:, 2]) > .120001) | (body[:, 4] > .500001)))
                    log = w.ctl.endpoint_log
                    bad_offsets = sum(np.any(np.abs(a['applied_local']) > RANGE+1e-10) for a in log)
                    cert = hard_rows(dest, w.model) if list((dest/'w55-f').glob('control-*.npz')) else None
                    tr = np.asarray(w.trace)
                    home = float(np.linalg.norm(w.data.qpos[:2]-w.mission.home))
                    stable = len(tr)>=50 and np.linalg.norm(tr[-50:, 20:23], axis=1).max()<.1 and np.linalg.norm(tr[-50:, 23:26], axis=1).max()<.35
                    progress = float(w.max_x-w.mission.home[0])
                    returned = bool(not w.stop and home <= .12 and progress >= .70 and stable and tick(w.data.time) == tick(30.2))
                    commit = w.ctl.commit
                    rec = dict(pair=pair, history=hist, method=method, route=route, stamp_s=stamp, stop=w.stop,
                               query_steps=w.joint.physics_steps-pre['steps'], end_s=float(w.data.time),
                               progress_m=progress, home_m=home, stable=bool(stable), returned=returned if route=='Shuttle_reverse' else None,
                               committed=bool(commit), hard=cert, command_violations=cmd_bad, endpoint_violations=int(bad_offsets),
                               slew_limited_above_requested_cap=int(np.sum(v > body[:, 3]+1e-7)),
                               error=w.error, peak_N=w.peak_fz, work_J=w.work_j, prefix=pre['integration_sha256'])
                    put(dest/'physical.json', dict(rec, commit=commit, endpoints=log, transitions=w.mission.transitions), True)
                    ev = evaluate(prefix, dest, hist, NEW_MARK, NEW_RECT, stamp, WIDTH,
                                  commit['lift_s'] if commit else None, end)
                    put(dest/'audit.json', ev, True)
                    outside = sum(o['samples'] for o in ev['outside'])
                    following = len(ev['following']) == 4 and all(s['supported_tick'] for s in ev['following'])
                    failures = []
                    for fail, name in (
                        (w.stop, w.stop), (ev['final_tick'] != tick(end), 'incomplete'),
                        (not cert or cert['bad_ticks'] or cert['samples'] != len(tr), 'hard_limit'),
                        (cmd_bad or bad_offsets or rec['slew_limited_above_requested_cap'], 'command_limit'),
                        (not ev['prepared'], 'preparation'), (not ev['isolated'], 'shared_cell_or_direct'),
                        (not commit, 'uncommitted'), (ev['error_mm'] is None or ev['error_mm'] > 10, 'position'),
                        (ev['clock_ms'] is None or abs(ev['clock_ms']) > 30, 'time'),
                        (ev['consecutive'] < 201, 'no_sustained_overlap'),
                        (not ev['common_400ms'], 'common_window'), (outside, 'strip'),
                        (not following, 'following_support'), (route == 'Shuttle_reverse' and not returned, 'return')):
                        if fail:
                            failures.append(name)
                    rec.update(failures=failures, eligible_dev=not failures, audit_sha256=sha(dest/'audit.json'),
                        prepared=ev['prepared'], isolated=ev['isolated'], outside_samples=outside,
                        age_s=ev['material']['last_source_unloaded_s'], xy_mm=ev['error_mm'], clock_ms=ev['clock_ms'],
                        sustained=ev['consecutive'], no_cell_intrusion=not ev['material']['intrusions'],
                        common_400ms=ev['common_400ms'], loss_mm=32. if failures else ev['common_400ms']['sinkage_mm'])
                    put(dest/'result.json', rec, True)
                    os._exit(0)
                except BaseException:
                    put(folder/(key+'.error'), dict(error=traceback.format_exc()), True)
                    os._exit(1)
            _, rc = os.waitpid(pid, 0)
            if rc and not (folder/(key+'.error')).exists():
                put(folder/(key+'.error'), dict(exit_code=os.waitstatus_to_exitcode(rc)), True)


def progress(root):
    path = root/'physics'
    rows = [read(f) for f in sorted(path.glob('*/*/result.json'))]
    errors = list(path.glob('*/*.error'))
    pres = list(path.glob('*/prefix.json'))
    counts = dict(id=NAME, expected=48, prefixes=len(pres), issued=len(list(path.glob('*/*-*.issued'))),
                  closed=len(rows), blocked=6*len(list(path.glob('*/blocked.json'))),
                  simulation_errors=len(errors), valid_dev=sum(r['eligible_dev'] for r in rows),
                  steps_closed=sum(read(f)['steps'] for f in pres)+sum(r['query_steps'] for r in rows),
                  first_failures=dict(Counter(r['failures'][0] for r in rows if r['failures'])), **FLAGS)
    put(root/'progress.json', counts)
    return counts, rows


def run(root):
    (root/'physics').mkdir()
    put(root/'registration.json', registration(), True)
    cpus = sorted(os.sched_getaffinity(0))
    ensure(len(cpus)>=4 and len(os.environ['W61_SLOTS'].split(','))==2, 'requires four cores in two leases')
    def one(i):
        codes = {}
        for j, hist in enumerate((HISTORY if i%2 == 0 else HISTORY[::-1])):
            pair = PAIRS[i]
            key = pair+'-'+hist
            with (root/(key+'.log')).open('xb') as out:
                codes[key] = subprocess.call(['taskset', '-c', str(cpus[i]), sys.executable, '-B', '-u', '-m',
                    'p03.cdsim', str(root), pair, hist], stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
        return codes
    with ThreadPoolExecutor(4) as pool:
        pending = futures = [pool.submit(one, i) for i in range(4)]
        while pending:
            _, pending = wait(pending, timeout=10)
            progress(root)
    codes = {k:v for task in futures for k,v in task.result().items()}
    summary, rows = progress(root)
    blocks = []
    for route in ROUTES:
        for method in MODES:
            group = [r for r in rows if r['route']==route and r['method']==method]
            ok = {(r['pair'],r['history']) for r in group if r['eligible_dev']}
            pairs = [p for p in PAIRS if all((p,h) in ok for h in HISTORY)]
            blocks.append(dict(route=route, method=method, closed=len(group), denominator=8, valid_dev=len(ok),
                               paired_parents=pairs, committed=sum(r['committed'] for r in group),
                               sustained=sum(r['sustained']>=201 for r in group),
                               isolated=sum(r['isolated'] for r in group), narrow_repeats=0, repeat_sd=None))
    ranking = []
    for pair in PAIRS:
        for route in ROUTES:
            group = [r for r in rows if r['pair']==pair and r['route']==route]
            # Rank purely descriptive common-window sinkage only on complete
            # matched interventions. Fixed failure accounting stays separate.
            valid = [m for m in MODES if sum(r['method']==m and r['eligible_dev'] for r in group)==2]
            if len(valid) >= 2:
                scores = {h:{r['method']:r['loss_mm'] for r in group if r['history']==h and r['method'] in valid}
                          for h in HISTORY}
                ranking.append(dict(pair=pair, route=route, sinkage_mm=scores))
    done = not any(codes.values()) and summary['closed']+summary['blocked']==48 and not summary['simulation_errors']
    summary.update(ok=done, passed=False, blocks=blocks, paired_rank_sets=len(ranking), scientific_release=False,
                   status='completed_dev_only' if done else 'technical_review')
    put(root/'run.json', dict(summary, rows=rows, ranking=ranking, codes=codes), True)
    return summary


if __name__ == '__main__':
    if os.environ.get('CODEX_HOOK') != '0' or not os.environ.get('W61_SLOTS'):
        raise RuntimeError('shared lease required')
    parent(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
