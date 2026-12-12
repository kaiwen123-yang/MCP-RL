"""Frozen E09 actor, E11 panel, two 10 ms target holds per decision. No optimizer."""
from pathlib import Path
import os
import sys

import numpy as np

from p02x.storage import now
from p03.e11_run import Drive, Sensor, analyze, check, check_job, key, legacy, load_policy, net, read, save, sha
from p03.next_pool import ROOT, REV, lease

NEW = ('025', '050', '075')
OLD = {'000': 'delay10', '100': 'mean2'}
ORDER = ('000', *NEW, '100')
ACTOR = '90c8a504d317a9e2b6f433bf45d02cbb416641c7177ad50044112812f2a0c96d'
MATRIX = 'af203ed1ed877a450510f9926897603ae85f1204a80b83e0033002e5384e1d8c'
PROTOCOL = dict(
    period_ms=20, half_period_ms=10, policy_hz=50, measurement_hz=500, physics_hz=5000,
    target='First half (1-alpha/2)*previous+(alpha/2)*current. Second half exchange coefficients. '
           'Apply scale, neutral and constant bias, then original clamp. Neutral prehistory. '
           'Previous action observation remains the raw actor action. No preview.',
    linear_gain='1-alpha+alpha*cos(2*pi*f*.01), phase delay 10 ms before clipping on [0,25] Hz where nonzero',
    evaluation='Same 384 commands (320 scheduled restarts), no extra panel. First failure only. '
               'Separate GPU realizations. This changes bandwidth over a range of frequencies.',
    old_endpoints=OLD, additional_arms=NEW, seed_count=1)


def job_id(code):
    check(code in ORDER, 'unknown dose')
    return key(OLD[code]) if code in OLD else f'P04-dev-E11-dose{code}-7321-512'


def closed(code):
    job = job_id(code)
    ticket = lease(job)
    check(ticket.get('state') == 'ended' and ticket.get('exit_code') == 0, f'open source {job}')
    src = Path(ticket['runtime']) / ('work/p03' if code in OLD else 'work/p04') / job
    row = read(src / 'summary.json')
    check(row['id'] == job and row['ok'] and row['checkpoint'] == ACTOR and row['updates'] == 0
          and row['metrics']['matrix_sha256'] == MATRIX and row['total_native_steps'] == 23040000
          and row['requested'] == 384 and row['source'][:12] == src.parents[2].name[-12:], 'wrong E11 source')
    if code in OLD:
        check(row['source'].startswith('e1743a5548f0') and row['method'] == OLD[code], 'historical arm')
        for script in ('cmd_common', 'cmd_eval', 'cmd_bandwidth', 'e11_run'):
            p = Path('scripts/p03') / (script + '.py')
            check(sha(ROOT / p) == sha(src.parents[2] / p), f'changed E11 code {script}')
    else:
        check(row['alpha'] == int(code)/100, 'alpha binding')
    check(sha(src / 'commands.npz') == row['metrics']['artifact_sha256']
          and sha(src / 'native500.npz') == row['native_sha'], 'damaged E11 input')
    return src, row


def halves(previous, current, alpha):
    w = .5 * alpha
    return (1-w)*previous + w*current, w*previous + (1-w)*current


class SplitSensor(Sensor):
    def transform(self, action, bias):
        step, remainder = divmod(self.count, 10)
        check(not remainder and step < 600, 'policy clock')
        self.requests[step].copy_(action)
        early, late = halves(self.left, action, self.alpha)
        target = self.sim.neutral + self.sim.scale * late
        target[:, ::3] += bias[:, None]
        self.late = target.clamp(self.sim.lo, self.sim.hi)
        self.left.copy_(action)
        return early


def verify(x, raw, u, sim, alpha, replay=False):
    """Check an independent 100 Hz three-tap FIR and all ten measured targets per decision."""
    keep = np.arange(600)[:, None] <= x['first'][None]
    previous = np.concatenate((np.zeros_like(raw[:1]), raw[:-1]))
    scale, neutral, lo, hi = [t.cpu().numpy() for t in (sim.scale, sim.neutral, sim.lo, sim.hi)]
    bias = x['bias'].astype(np.float32)
    check(not np.any(np.diff(bias, axis=0)), 'bias must be constant')
    u = u.reshape(600, 10, 384, 12)
    errors, clips = [], []
    for i, mix in enumerate(halves(previous, raw, alpha)):
        # ZOH samples at 100 Hz are [a0,a0,a1,a1,...]. Delay by one and two half-periods.
        fir = (1-alpha)*(previous if i == 0 else raw) + .5*alpha*(previous+raw)
        check(np.max(np.abs(fir[keep]-mix[keep])) < 1.e-6, 'FIR replay failed')
        target = neutral + scale * mix
        target[..., ::3] += bias[..., None]
        clamped = np.clip(target, lo, hi)
        clips.append(int(np.count_nonzero((target != clamped)[keep])))
        if not replay:
            predicted = clamped[keep]
            errors.extend(float(np.max(np.abs(predicted-u[:, j][keep]))) for j in range(i*5, i*5+5))
    check(replay or max(errors) < 3.e-5, 'target clock or clamp drift')
    return dict(valid_decisions=int(keep.sum()), max_error_rad_by_phase=errors,
                clipped_joint_targets_by_half=clips, joint_targets=int(keep.sum())*24,
                clip_fraction_by_half=[v/(int(keep.sum())*12) for v in clips])


def failures(x):
    first, stop, restart = (x[k] for k in ('first','stop','restart'))
    fall = (x['reason'] & 1) != 0
    scheduled = stop >= 0
    offsets = (first[fall & scheduled]+1-stop[fall & scheduled])*20
    return dict(all=384, stop_cases=int(scheduled.sum()), first_fall=int(fall.sum()),
                falls_without_stop=int((fall & ~scheduled).sum()),
                falls_before_stop=int((fall & scheduled & (first < stop)).sum()),
                falls_during_stop=int((fall & scheduled & (first >= stop) & (first < restart)).sum()),
                falls_after_release=int((fall & scheduled & (first >= restart)).sum()),
                fall_endpoint_from_stop_ms_p05_p50_p95=np.percentile(offsets,[5,50,95]).tolist()
                if len(offsets) else None,
                clock='20 ms endpoint. Failure in last decision before stop counts before it, offset zero.')


def preflight(sim):
    checks = {}
    for code in OLD:
        src, row = closed(code)
        with np.load(src / 'commands.npz') as z:
            x = {k: z[k] for k in ('bias','first')}
        with np.load(src / 'native500.npz') as z:
            raw, u = z['normalized_actor'], z['ctrl']
        checks[code] = dict(source=row['id'], native_sha=row['native_sha'],
                            observed=verify(x, raw, u, sim, int(code)/100),
                            frozen_replay={a: verify(x, raw, u, sim, int(a)/100, True) for a in NEW})
        del u, raw
    return checks


def run(code):
    import torch
    from p02x.rigid_train import qualification
    check(code in NEW and qualification()['passed'], 'E11 dose protocol')
    torch.set_num_threads(1)
    cfg = check_job('track', 7321)
    weights, meta = load_policy('E09', 'track', 7321, 512)
    check(meta['checkpoint'] == ACTOR and meta['source'] == REV, 'actor binding')
    out = ROOT / 'work/p04' / job_id(code)
    out.mkdir(parents=True, exist_ok=False)
    alpha = int(code) / 100
    meta.update(id=out.name, method='dose'+code, alpha=alpha, design=PROTOCOL, actor_sha=ACTOR,
                driver_sha=sha(Path(__file__)), pid=os.getpid(), at=now())
    save(out/'issued.json', meta)
    sim = Drive(384, cfg)
    actor = net(12)
    actor.load_state_dict(weights['actor'])
    actor.eval()
    # Inherit the existing delay10 switch at graph 5, including raw-history reset on failure.
    sim.wp = SplitSensor(sim, 'delay10')
    sim.wp.alpha = alpha
    save(out/'preflight.json', preflight(sim))
    print(out.name, 'both endpoint replays verified', flush=True)
    panel = legacy.run_panel(sim, actor, 'track', 'commands', out)
    check(panel['matrix_sha256'] == MATRIX, 'matrix identity')
    signals = sim.wp.arrays()
    with np.load(out/'commands.npz') as z:
        x = dict(z)
    check(all(np.array_equal(signals[k][9::10], x[v], equal_nan=True)
              for k,v in [('qpos','pose'), ('qvel','vel'), ('ctrl','ctrl'), ('warning','warning')]),
          '500 Hz endpoint mismatch')
    raw = sim.wp.requests.cpu().numpy()
    np.savez_compressed(out/'native500.npz', **signals, normalized_actor=raw, dt=.002)
    control = verify(x, raw, signals['ctrl'], sim, alpha)
    _, stats = analyze(x)
    save(out/'summary.json', dict(meta, ok=True, requested=384, completed=panel['completed'],
         metrics=panel, stop=stats, control=control, failures=failures(x), physics_steps=panel['physics_steps'],
         total_native_steps=panel['simulated_steps_including_excluded_tail'],
         native_sha=sha(out/'native500.npz'), preflight_sha=sha(out/'preflight.json'), finished=now()))
    print(code, panel['completed'], stats['total']['counts'], control, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
