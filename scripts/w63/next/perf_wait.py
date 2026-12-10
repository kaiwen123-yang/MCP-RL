"""Search-local replay of W63's original XY-independent wait. No new physics.

Only use inside one synchronous search over an immutable common fork. Sampling
must precede this wrapper. A strategy with coupled XY/wait is not eligible.
"""
import copy
import hashlib
import json
from pathlib import Path
from collections import Counter
from time import perf_counter
import numpy as np

RUNTIME = '60f305f6ac67fc4b48385e779f6b97b5cc23cca7'


class SearchWaitReuse:
    """One search, no process-global state. The caller supplies the fork identity.

    stamp must include world, generation, queue, model/observer version, mask,
    RNG and issue/expiry clocks, or identify the same immutable COW snapshot.
    The wrapper consumes no random numbers; it retains each nominal option.
    """
    def __init__(self):
        self.cache = {}
        self.reused = self.model_steps_saved = 0

    def evaluate(self, option, stamp, predict):
        if option[0] != 2:
            return predict()
        key = (stamp, float(option[1]).hex())
        if key not in self.cache:
            prediction = predict()
            # An interrupted prediction is evidence, never a reusable success.
            if prediction['error'] is None:
                self.cache[key] = prediction
            return prediction
        out = copy.deepcopy(self.cache[key])
        out['option'] = list(option)
        for event in out['predicted_modes']:
            if event['event'] == 'option_issued' and event['option'] == 2:
                event['bias_m'] = list(option[2])
        self.reused += 1
        self.model_steps_saved += out['steps']
        return out


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_signature(folder):
    """All 110 physical control columns and every native actuation channel."""
    h = hashlib.sha256()
    with np.load(folder/'trajectory.npz') as trace:
        h.update(trace['control'][:, :110].tobytes())
    samples = 0
    for path in sorted(folder.glob('actuation-*.npz')):
        with np.load(path) as data:
            signal = data['signal']
            h.update(signal.tobytes())
            samples += len(signal)
    return h.hexdigest(), samples


def read(file):
    return json.loads(file.read_bytes())


def check_arm(base):
    from w63.cd_response import PlannerPolicy, RADIUS, TEMP
    old = read(base/'c-decisions.json')
    id_ = read(base/'identity.json')
    assert id_['code'] == RUNTIME
    seed = int(base.parent.name.split('-s')[-1][:-2])
    policy = PlannerPolicy('mppi_cpu', seed)
    count = Counter()
    h = hashlib.sha256()
    examples = {}
    for serial, decision in enumerate(old, 1):
        folder = base/'candidate-model'/f'event-{serial:03d}'
        wait_enabled = len(decision['scores']) == 16
        mask = (True, True, wait_enabled, True)
        # Same RNG schedule as the frozen policy; no selection data enters sampling.
        policy.serial = serial
        ctx = dict(mask=mask, target=True)
        draws = policy.candidates(ctx)
        stamp = (base.parent.name, base.name, serial, decision['t'], RUNTIME, seed, mask)
        # The frozen forward model forks immediately per option. The parent is
        # never advanced by a child. No reuse across calls to search or parents.
        reuse = SearchWaitReuse()
        traces = {}
        def record(name, option):
            path = folder/name
            raw = (path/'model-prediction.json').read_bytes()
            h.update(hashlib.sha256(raw).digest())
            prior = json.loads(raw)
            assert prior['option'] == list(option), (path, prior['option'], option)
            sample = reuse.evaluate(option, stamp, lambda: prior)
            if option[0] == 2:
                signature, steps = native_signature(path)
                assert steps == prior['steps']
                key = float(option[1]).hex()
                steps_equal = traces.setdefault(key, signature) == signature
                if len(traces)>1 and name=='mean-2':
                    count['nonidentical_mean_wait_duration'] += 1
                count['wait_trajectories'] += 1
                count['native_rows_compared'] += steps
                if prior != sample or not steps_equal:
                    count['mismatched_predictions'] += 1
                    examples.setdefault('mismatch', dict(event=serial, name=name,
                        differing_fields=[k for k in prior if prior[k]!=sample[k]],
                        physical_trajectory_equal=steps_equal))
            return sample
        rows = [record(f'candidate-{i:02d}', draw) for i,draw in enumerate(draws)]
        results = []
        for mode in sorted(set(x[0] for x in draws)):
            selected = [r for r in rows if r['option'][0]==mode]
            scores = np.asarray([r['score'] for r in selected])
            weights = np.exp(-(scores-scores.min())/TEMP)
            weights /= weights.sum()
            xy = np.average([r['option'][2] for r in selected], axis=0, weights=weights)
            hold = float(np.dot(weights,[r['option'][1] for r in selected]))
            mean = (mode,hold,np.clip(xy,-RADIUS,RADIUS).tolist())
            results.append(record(f'mean-{mode}', mean))
        complete = [r for r in results if r['steps']==1750 and r['error'] is None]
        winner = min(complete,key=lambda r:r['score']) if complete else rows[0]
        disposition = ('best_validated_discrete_option' if complete else
                       'ordinary_route_revalidated_by_current_native_WBC_after_no_complete_prediction')
        scores = [r['score'] for r in rows+results]
        assert scores == decision['scores']
        assert winner['option'] == decision['selected'] and disposition == decision['disposition']
        assert winner['predicted_modes'] == decision['predicted_modes']
        assert winner['samples'] == decision['samples']
        assert sum(r['steps'] for r in rows+results)==decision['predicted_steps']
        count.update(searches=1, rng_reconstructed=1, rank_winner_and_fallback_matched=1,
                     waits_allowed=int(wait_enabled), masked=int(not wait_enabled),
                     fallbacks=int(not complete), candidates=len(scores), reusable_candidates=reuse.reused,
                     reusable_model_steps=reuse.model_steps_saved)
    return dict(job=base.parent.name, arm=base.name, index_sha256=digest(base/'c-decisions.json'),
                ordered_model_fingerprint=h.hexdigest(), counts=dict(count), examples=examples)


def main(jobs, dest):
    tic = perf_counter()
    results = []
    total = Counter()
    for path in sorted(jobs.glob('p2-ac-m*/A?C1')):
        row = check_arm(path)
        results.append(row)
        total.update(row['counts'])
        print(path.parent.name, path.name, total, flush=True)
    assert len(results)==32 and total['searches']==2176
    report = dict(scope='P2 native record replay only. No new MPPI model rollouts or robot steps.',
        frozen_code=RUNTIME, implementation_sha256=digest(Path(__file__)),
        inputs='Same search selected by immutable fork, seed, serial, model and issue clock; regenerated every symmetric draw with original RNG. No cross-event caching.',
        native_check='All 110 non-timing control channels and 49 actuation channels. Full prediction dictionaries include material calls, projection diagnostics, masks, support commits and costs. Issued XY is retained per sample.',
        limits='Frozen snapshot identity follows from synchronous COW in cd_response. Private future RNG state and the full MuJoCo continuation were not serialized. No claim for a coupled wait, another model or end-to-end runtime.',
        counts=dict(total), wall_s=perf_counter()-tic, reuse_fraction=total['reusable_candidates']/total['candidates'],
        offline_equivalent=not total['mismatched_predictions'], new_model_steps=0,new_robot_steps=0,solves=0, arms=results)
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import sys
    main(*map(Path,sys.argv[1:]))
