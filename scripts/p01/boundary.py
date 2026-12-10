#!/usr/bin/env python3
"""P01 standalone 500 Hz route cost and same-clock admission checks.

Run at repository root with --data DIR containing {key}.npz or --self-test.
Reads only. No solver, simulation, environment changes or implicit live integration.
"""
import argparse
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

MANIFEST = Path("docs/research/20261210-s1-native/p2-return-pose.json")
DIGEST = "d1d42adad5023dadde3775419427dc54e7944796f399b45c6c59983b1be5e1e8"
HZ, TURN, END, DWELL = 500, 5500, 12000, 50
FAR, HOME, HEADING = .70, .12, .03
START, STOP = 5450, 5550


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def angle_error(yaw, ref):
    return np.abs(np.arctan2(np.sin(yaw - ref), np.cos(yaw - ref)))


def pace(t0, r0, t1, r1):
    """Only the observed part of the return leg, in mission ticks."""
    if t0 < TURN or t1 <= t0:
        return 0.
    open_m = max(0., r0 - HOME)
    owed_m = open_m * min(1., (t1 - t0) / max(1, END - DWELL - t0))
    made_m = open_m - max(0., r1 - HOME)
    return float(max(0., owed_m - made_m) / FAR)


def route_terms(ticks, xy, yaw, turning, home, initial_peak_m):
    """Only the route, heading and observed pace terms. Lower is better.

    Inputs are native samples at consecutive *mission-relative* integer ticks,
    both endpoints included. initial_peak_m is frozen after turn, never inferred
    from a branch origin. Other costs and event witnesses are handled separately.
    """
    t = np.asarray(ticks)
    x, y, h = (np.asarray(a, dtype=float) for a in (xy, yaw, home))
    phase = np.asarray(turning)
    require(t.ndim == 1 and len(t) >= 2 and t.dtype.kind in "iu"
            and 0 <= t[0] < t[-1] <= END and np.all(np.diff(t.astype(np.int64)) == 1),
            "nonconsecutive mission ticks")
    t = t.astype(np.int64)
    require(x.shape == (len(t), 2) and h.shape == (2,) and y.shape == phase.shape == t.shape
            and phase.dtype.kind == "b", "invalid state dimensions")
    require(all(np.isfinite(a).all() for a in (x, y, h)) and math.isfinite(initial_peak_m)
            and initial_peak_m >= 0., "invalid state values")
    to_home = np.linalg.norm(x - h, axis=1)
    to_goal = np.linalg.norm(x - [2., 0.], axis=1)
    outbound = t <= TURN
    peak = float(initial_peak_m)
    if outbound.any():
        peak = max(peak, float(x[outbound, 0].max() - h[0]))
    # Legacy endpoint differences include changes to the reference itself.
    def legacy_deficit(i, prior_peak):
        if t[i] < TURN:
            return to_goal[i] + math.dist((2., 0.), h)
        return to_home[i] + 2 * max(0., FAR - prior_peak)
    old_motion = legacy_deficit(-1, peak) - legacy_deficit(0, initial_peak_m)
    ref = np.where(phase & (t < TURN), math.pi, 0.)
    angles = angle_error(y, ref)
    old_heading = HEADING * (angles[-1] - angles[0]) / math.pi
    old_pace = pace(t[0], to_home[0], t[-1], to_home[-1])
    # The interval ending exactly at TURN uses the outbound reference at BOTH
    # endpoints. The following interval uses the return reference at BOTH.
    motion = np.where(t[:-1] < TURN, np.diff(to_goal), np.diff(to_home)).sum()
    heading = HEADING * np.sum(angle_error(y[1:], ref[:-1]) - angles[:-1]) / math.pi
    k = min(len(t) - 1, max(0, TURN - int(t[0])))
    late = pace(t[k], to_home[k], t[-1], to_home[-1])
    old_score = old_motion / FAR + old_heading + old_pace
    score = motion / FAR + heading + late
    return dict(legacy_motion_m=float(old_motion), motion_m=float(motion),
                apparent_progress_removed_m=float(motion - old_motion),
                legacy_heading=float(old_heading), heading=float(heading),
                legacy_pace=old_pace, pace=late,
                legacy_score=float(old_score), score=float(score),
                new_minus_legacy=float(score - old_score),
                peak_m=peak, far_gate=bool(t[-1] < TURN or peak >= FAR))


def compare(candidates, *, expected_ids, parent_sha256, start_tick, end_tick):
    """Reject an incomplete comparison. No truncation, padding or silent filtering.

    The registering caller supplies the full action set and fixed common end
    before rollout. A branch must continue through that end after its support
    event. 'other_score' includes common-horizon work/time/material/stability
    and any remaining hold charge exactly once. No legacy route score in it.
    """
    ids = list(expected_ids)
    require(len(ids) >= 2 and len(set(ids)) == len(ids)
            and len(candidates) == len(ids) and {c["id"] for c in candidates} == set(ids),
            "incomplete or duplicate action set")
    require(isinstance(parent_sha256, str) and len(parent_sha256) == 64
            and all(c in "0123456789abcdef" for c in parent_sha256), "parent digest")
    require(0 <= start_tick < end_tick <= END, "invalid horizon")
    first, scores = None, {}
    for c in candidates:
        require(c["parent_sha256"] == parent_sha256, "different parent")
        t = c["ticks"]
        require(len(t) >= 2 and t[0] == start_tick and t[-1] == end_tick, "unequal comparison clocks")
        require(c["complete"] is True and c["hard_ok"] is True and c["terminal_possible"] is True,
                "censored or invalid branch")
        e = c["support_tick"]
        require(isinstance(e, (int, np.integer)) and start_tick < e <= end_tick, "missing effective support")
        require(end_tick < END or c.get("terminal_success") is True, "terminal gate")
        initial = (tuple(c["home"]), tuple(c["xy"][0]), c["yaw"][0], c["turning"][0], c["initial_peak_m"])
        if first is None:
            first = initial
        require(first == initial, "inconsistent starting state")
        r = route_terms(t, c["xy"], c["yaw"], c["turning"], c["home"], c["initial_peak_m"])
        require(r["far_gate"], "outbound gate")
        total = r["score"] + float(c["other_score"])
        require(math.isfinite(total), "invalid total cost")
        scores[c["id"]] = total
    return dict(winner=min(ids, key=scores.get), scores=scores)


def tests():
    def still(a, b, right=False):
        t = np.arange(a, b + 1)
        return dict(ticks=t, xy=np.tile([1.7, 0.], (len(t), 1)), yaw=np.zeros(len(t)),
                    turning=(t < TURN) & right, home=(.7, 0.), initial_peak_m=1.)
    stops = [5499, 5500, 5750]
    rows = [route_terms(**still(5200, b)) for b in stops]
    require(np.allclose([r["legacy_score"] for r in rows], [0., -6/7, -6/7], atol=1e-12, rtol=0.),
            "legacy score reproduction")
    require(all(r["motion_m"] == r["heading"] == 0. and r["score"] >= 0. for r in rows)
            and rows[-1]["pace"] > 0. and rows[1]["pace"] == 0., "stationary gain")
    require(route_terms(**still(5490, 5510, True))["heading"] == 0., "heading switch gain")
    # Same-leg, fixed-reference route terms stay identical to the original.
    for a, b in [(5400, 5498), (5500, 5550), (5600, 5650)]:
        c = still(a, b)
        c["xy"][:, 0] += np.linspace(0., .01 if b < TURN else -.01, b-a+1)
        r = route_terms(**c)
        require(abs(r["new_minus_legacy"]) < 1e-12, "same-leg regression")
    a = dict(**still(START, STOP), id="quick", parent_sha256="a"*64, support_tick=5480,
             complete=True, hard_ok=True, terminal_possible=True, other_score=0.)
    b = dict(a, id="wait", support_tick=5540)
    reg = dict(expected_ids=["quick", "wait"], parent_sha256="a"*64, start_tick=START, end_tick=STOP)
    require(compare([b, a], **reg)["winner"] == "quick", "registered tie order")
    rejected = []
    def reject(name, group, setup=reg):
        try:
            compare(group, **setup)
        except ValueError as e:
            require(str(e) == name, "unexpected failure " + str(e))
            rejected.append(name)
        else:
            raise ValueError("negative test admitted " + name)
    reject("incomplete or duplicate action set", [a])
    reject("unequal comparison clocks", [a, dict(b, **still(START, STOP-1))])
    reject("different parent", [a, dict(b, parent_sha256="b"*64)])
    reject("inconsistent starting state", [a, dict(b, initial_peak_m=2.)])
    reject("missing effective support", [a, dict(b, support_tick=None)])
    reject("censored or invalid branch", [a, dict(b, complete=False)])
    reject("nonconsecutive mission ticks", [a, dict(b, ticks=np.delete(b["ticks"], 30))])
    z = still(START, STOP)
    z["xy"][:, 0] = 1.
    z["initial_peak_m"] = .3
    reject("outbound gate", [dict(a, **z), dict(b, **z)])
    z = still(11900, END)
    reject("terminal gate", [dict(a, **z, support_tick=11950), dict(b, **z, support_tick=11960)],
           dict(reg, start_tick=11900, end_tick=END))
    return dict(static_start_s=10.4, static_end_s=[i/HZ for i in stops],
                legacy_scores=[r["legacy_score"] for r in rows], new_scores=[r["score"] for r in rows],
                old_new_same_leg_checks=3, frozen_heading=True, negative_tests=rejected)


def checked_bytes(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "digest mismatch " + str(path))
    return data


def analyze(data_dir):
    manifest = json.loads(checked_bytes(MANIFEST, DIGEST))["rows"]
    require(len(manifest) == 64 and len({k.rsplit("-", 1)[0] for k in manifest}) == 16, "manifest size")
    out = {}
    for key, row in sorted(manifest.items()):
        binary = checked_bytes(data_dir / (key + ".npz"), row["sha256"])
        with np.load(io.BytesIO(binary), allow_pickle=False) as z:
            c = z["control"].astype(np.float64)
        require(len(c) == row["rows"] and len(c) > STOP and c.ndim == 2 and c.shape[1] >= 22, "control shape")
        times = c[:, 0] - c[0, 0]
        require(np.max(np.abs(times - np.arange(len(c))/HZ)) < 2e-6, "not 500 Hz " + key)
        home = c[0, 1:3]
        require(abs(np.linalg.norm(c[TURN, 1:3] - home) - row["at"]["11"]["home_m"]) < 1e-8, "home " + key)
        t = np.arange(START, STOP+1)
        xy = c[t, 1:3]
        w, x, y, z = c[t, 4:8].T
        yaw = np.arctan2(2*(w*z+x*y), 1.-2*(y*y+z*z))
        # Same phase reconstruction as w63/next/route_replay.py, not a logged phase.
        near = np.linalg.norm(c[:TURN, 1:3] - [2., 0.], axis=1) < .15
        slow = np.linalg.norm(c[:TURN, 20:22], axis=1) < .06
        onset = np.flatnonzero(near & slow)
        turning = (t >= int(onset[0])) & (t < TURN) if len(onset) else np.zeros_like(t, dtype=bool)
        peak = float(np.max(c[:START+1, 1]) - home[0])
        r = route_terms(t, xy, yaw, turning, home, peak)
        gap = math.dist(c[TURN, 1:3], [2., 0.]) + math.dist([2., 0.], home) - math.dist(c[TURN, 1:3], home)
        require(r["far_gate"] and abs(r["apparent_progress_removed_m"] - gap) < 1e-10, "turn identity " + key)
        out[key] = dict(**r, n_control=len(c), source_sha256=row["sha256"],
                        actual_path_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))
    def report(group):
        a = [r for k, r in out.items() if k.endswith(group)]
        def stats(k):
            return np.percentile([r[k] for r in a], [0, 50, 100]).tolist()
        columns = ("legacy_motion_m", "motion_m", "apparent_progress_removed_m", "actual_path_m",
                   "legacy_heading", "heading", "pace", "legacy_score", "score", "new_minus_legacy")
        return dict(n=len(a), min_median_max={k: stats(k) for k in columns},
                    removed_over_10mm=sum(r["apparent_progress_removed_m"] > .01 for r in a),
                    removed_gt_actual_path=sum(r["apparent_progress_removed_m"] > r["actual_path_m"] for r in a),
                    route_sign_reversals=sum(r["score"]*r["legacy_score"] < 0 for r in a),
                    positive_return_pace=sum(r["pace"] > 0 for r in a))
    return dict(manifest=str(MANIFEST), sha256=DIGEST, verified_files=len(out),
                window_s=[START/HZ, STOP/HZ], samples=STOP-START+1, hz=HZ, shared_parents=16,
                scope="Recorded P2 poses, including partial runs. Retrospective route terms only. Heading uses reconstructed phases. No candidate ranking, work, stability, hold tail or closed-loop effect inferred.",
                summary={"all": report(""), "C0": report("C0"), "C1": report("C1")}, rows=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--data", type=Path)
    option.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        output = dict(schema="p01-boundary-v1", ok=True, new_physics_steps=0, training_updates=0, tests=tests())
        if args.data:
            output.update(analyze(args.data))
        print(json.dumps(output, sort_keys=True, allow_nan=False))
    except (OSError, ValueError, IndexError, TypeError, KeyError, ArithmeticError) as e:
        print(json.dumps(dict(ok=False, error=str(e))))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
