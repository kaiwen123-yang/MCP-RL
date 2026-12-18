"""T-RO exploratory material replay. No policy sees the contact or any future state."""

from collections import Counter
import json
import numpy as np
from p07.common import ROOT, check, read, sha
from p10.plan import P9
from p09.native_plan import FIXED, CARDS, PHASES, job
from tm02.s1_material import ReferenceColumns
from w61.material.coupons import conditions


def summary(v):
    return dict(
        count=len(v), p50_p90_p99_max=np.percentile(v, [50, 90, 99, 100]).tolist() if len(v) else None
    )


def replay(law, events):
    def col(key):
        return np.array([e[key] for e in events])

    e, q = col("e_before_step"), col("q_before_step")
    gap = col("preload_free_e")[:, 0]
    imposed = col("e")[:, 0]
    check(np.all(imposed <= gap + 1e-10), "compressive contact")
    scale = col("area_m2") * 1e6 * 0.025
    actual = col("normal_N")
    fixed = np.ones(len(scale), bool)

    def force(e, q, x, dt):
        y, _, s, _ = law.step(e, q, x, dt, fixed)
        check(np.abs(y).max() < 0.020000001, "material range")
        return np.maximum(0, -s[:, 0]) * scale

    ref = force(e, q, imposed, 0.0002)
    err = np.max(np.abs(ref - actual))
    check(err < 1e-5, "actual force not reproduced")
    zero = np.zeros_like(e)
    reset = force(zero, zero, imposed, 0.0002)
    shifted = force(zero, zero, imposed - gap, 0.0002)
    errors = {"reset_N": np.abs(reset - ref), "height_matched_N": np.abs(shifted - ref)}
    for dt in (0.0002, 0.002):
        for strain in (0.001, 0.004, 0.008):
            full = force(e, q, gap - strain, dt)
            base = force(zero, zero, np.full(len(e), -strain), dt)
            errors[f"probe_{round(dt * 1e6)}us_{round(strain * 50000)}um_N"] = np.abs(full - base)
    # Secondary single-column relaxation test. Same 0.2 mm indentation from each initial surface.
    # One prescribed step then hold depth, no further motion, identical material coefficients.
    both_e = np.vstack([e, zero])
    both_q = np.vstack([q, zero])
    depth = np.r_[gap - 0.004, np.full_like(gap, -0.004)]
    impulse = np.zeros_like(gap)
    for step in range(1, 101):
        both_e, both_q, sig, _ = law.step(both_e, both_q, depth, 0.002, np.ones(len(depth), bool))
        check(np.max(np.abs(both_e)) <= 0.020000001 and np.all(sig[:, 0] < 0), "open or invalid hold")
        past, virgin = np.split(-sig[:, 0], 2)
        diff = (past - virgin) * scale
        impulse += 0.002 * diff
        if step in (1, 10, 50, 100):
            errors[f"hold_{step * 2}ms_N"] = np.abs(diff)
            errors[f"hold_{step * 2}ms_Ns"] = np.abs(impulse)
    return errors, float(err), actual


def analyze(phase):
    stats = Counter()
    eps = 0.0
    aggregate = {}
    counts = []
    effects = []
    hashes = {}
    for i in PHASES[phase]:
        p = P9 / job(i, phase)
        a = read(p / "assignment.json")
        if a["medium"] != "all_patch":
            continue
        stats["scheduled_soft_parents"] += 1
        r = read(p / "result.json")
        if r["status"] != "complete":
            stats["without_entry"] += 1
            continue
        check(r["native_sha256"] == sha(p / "native.json"), "native digest")
        doc = read(p / "native.json")["rows"]
        par, _ = conditions(
            a["specimen"], read(ROOT / "experiments/terrain_memory/w61/material/family-v1.json")
        )
        law = ReferenceColumns(par)
        supplied = read(p / "initial.json")["physical_law"]
        check(all(np.array_equal(supplied[k], getattr(law, k)) for k in supplied), "specimen mismatch")
        total = 0
        for card in CARDS:
            possible = []
            for arm in FIXED:
                key = card + "-" + arm
                t = doc[key]["selector"].get("t0")
                if t is None:
                    continue
                stats["branches"] += 1
                file = p / key / "material-events.jsonl"
                hashes[p.name + "/" + key] = sha(file)
                events = [
                    x
                    for x in map(json.loads, file.read_text().splitlines())
                    if x.get("cross_leg")
                    and x["type"] == "revisit"
                    and (x.get("unloaded_gap_s") or 0) >= 0.04
                    and x["time_s"] >= t * 0.002
                    and x["time_s"] - x["unloaded_gap_s"] <= t * 0.002 - 0.04 + 1e-9
                ]
                # Earliest post-decision reload per coordinate. Do not count micro-chatter.
                seen = set()
                events = [
                    e
                    for e in events
                    if tuple(e["world_key"]) not in seen and not seen.add(tuple(e["world_key"]))
                ]
                stats["branches_with_revisit"] += bool(events)
                stats["cells_within_branch"] += len(events)
                total += len(events)
                possible.append(set(tuple(e["world_key"]) for e in events))
                if not events:
                    continue
                errors, drift, actual = replay(law, events)
                eps = max(eps, drift)
                for k, v in errors.items():
                    aggregate.setdefault(k, []).extend(v.tolist())
                effects.append(
                    dict(
                        parent=i,
                        card=card,
                        arm=arm,
                        n=len(events),
                        max_N=float(actual.max()),
                        max_reset_N=float(errors["reset_N"].max()),
                        max_matched_N=float(errors["height_matched_N"].max()),
                    )
                )
            if len(possible) == 6:
                stats["complete_menus"] += 1
                stats["menus_with_changed_footprint"] += len(set.union(*possible)) > len(
                    set.intersection(*possible)
                )
        counts.append((i, total))
    return dict(
        scope=phase,
        counts=stats,
        by_parent=counts,
        replay_max_N=eps,
        absolute_error={k: summary(v) for k, v in aggregate.items()},
        estimates=effects,
        digests=hashes,
    )


if __name__ == "__main__":
    print(json.dumps({k: analyze(k) for k in PHASES}, allow_nan=False))
