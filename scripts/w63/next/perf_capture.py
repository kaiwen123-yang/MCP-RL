"""Capture 64 input packets of the unmodified observed-foot M1 path for offline replay.

Saved arrays are ephemeral D57 working data. std::vector correction and the
original w57_packet are called, not estimated from model output labels.
"""
from pathlib import Path
import hashlib
import json
from time import perf_counter
import sys
import numpy as np
from s1_w57_material import W57MaterialObserver
from w62.material.revisit_data import soft_mask

WEIGHTS = Path('work/assets/B_random1000--ideal-potentials.npz')
PARAMETERS = json.loads(Path('experiments/tm02/r2-multihistory.json').read_text())['reference_material']['parameters']


class Capture:
    def __init__(self, observer):
        self.observer = observer
        self.cpu = observer.native
        self.output = None

    def w57_packet(self, model, n, ticks, dt, normal, area, owner, gamma, state,
                   settled, loaded, forces, stats, trace, correct, measured, diagnostics):
        if self.output is not None:
            assert correct==1 and ticks==10 and gamma==.025
            fields = dict(dt=dt, normal=normal, area=area, owner=owner, state=state.copy(),
                          settled=settled.copy(), loaded=loaded.copy(), measured=measured)
        status = self.cpu.w57_packet(model,n,ticks,dt,normal,area,owner,gamma,state,settled,
                    loaded,forces,stats,trace,correct,measured,diagnostics)
        if self.output is not None:
            assert status < 0
            np.savez(self.output, **fields, expected_state=state, expected_settled=settled,
                     expected_loaded=loaded, expected_force=forces, expected_stats=stats,
                     expected_trace=trace, expected_diag=diagnostics)
        return status


def frames(folder):
    for p, a in zip(sorted(folder.glob('material-*.npz')), sorted(folder.glob('actuation-*.npz')), strict=True):
        with np.load(p) as z, np.load(a) as y:
            foot = z['foot']
            signal = y['signal']
        if len(foot) != len(signal) or np.max(np.abs(foot[:,1]-signal[:,0])) > 4e-6:
            raise ValueError('Recorded clock mismatch')
        yield foot,signal


def main(jobs, scratch):
    scratch.mkdir(parents=True,exist_ok=True)
    report = []
    sources = sorted(jobs.glob('p2-ac-m*'))
    assert len(sources)==16
    start = perf_counter()
    for source in sources:
        support = source/'support'
        ctrl = source/'A0C0'
        reg = json.loads((support/'registration.json').read_bytes())
        fork = json.loads((ctrl/'result.json').read_bytes())['query_start_s']
        from itertools import islice
        rows = list(frames(support)) + list(islice(frames(ctrl),2))
        foot, act = (np.concatenate(v) for v in zip(*rows))
        t = foot[:,1]
        assert np.all(np.diff(np.rint(t/.0002))==1)
        bottom = foot[:,6:18].reshape(-1,4,3)
        velocity = foot[:,18:30].reshape(-1,4,3)
        loads = act[:,27:37:3].astype('d')
        # Four packet endpoints per immutable source. They are windows, not
        # statistically independent specimens. Include load and free recovery.
        ids = {round((fork+d)/.002): d for d in (0.,.06,.30,.48)}
        obs = W57MaterialObserver(PARAMETERS,WEIGHTS,mode='M1')
        obs.native = Capture(obs)
        first = int(np.flatnonzero(soft_mask(bottom[:,:,:2]).any(axis=1))[0])//10
        obs.time = float(foot[first*10,0])
        for j in range(first, max(ids)):
            block = range(j*10,j*10+10)
            for i in block:
                obs.completed(foot[i,0],t[i],bottom[i],velocity[i],loads[i])
            end = float(t[i])
            key = round(end/.002)
            assert key==j+1
            record = key in ids
            dest = scratch/f'packet-{len(report):02d}.npz'
            obs.native.output = dest if record else None
            obs.observe(end,bottom[i],velocity[i])
            if record:
                with np.load(dest) as f:
                    np.savez(dest, **{k:f[k] for k in f.files}, xyz=bottom[block], vel=velocity[block])
                report.append(dict(job=source.name,arm='A0C0',fork_from_support_sha256=reg['parent_support_sha256'],
                    t=end,offset_s=ids[key],packet=dest.name,source_material_sample=round(t[i]/.0002),
                    source_observer_windows=obs.windows,source_observer_columns=obs.integration_column_steps))
        print(source.name,len(report),perf_counter()-start,flush=True)
    assert len(report)==64
    (scratch/'sources.json').write_text(json.dumps(dict(packets=report,source_wall_s=perf_counter()-start,
        weights_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        cpu_library_sha256=hashlib.sha256(Path('work/w57-m/material.so').read_bytes()).hexdigest()),indent=1))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
