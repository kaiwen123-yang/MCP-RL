"""P08 CPU diagnostic. Matched-age, matched-depth material interventions.

Run with Python + NumPy + Numba + torch (P05 import only), no CUDA or SSH.
python -B scripts/p08/long_pairs.py PATH_TO_NEW_OUTPUT_DIRECTORY
Inputs are the frozen P05/P06 Git tables plus P05's exact extreme generator.
The follow-up is a new synthetic experiment, not a replay of a robot trial.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
# Avoid shadowing Python's queue when executed directly next to p08/queue.py.
if Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    del sys.path[0]
sys.path.insert(0, str(ROOT / "scripts"))
from p05 import soil
import numpy as np
import numba

BASE = "0614649840aa9d761ded643a6b1abce4eb9e6fea"
PREFIX = "results/terrain_memory/"
PER_BLOCK = 512
CAP = 110.
SHA = {}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def frozen(path):
    b = subprocess.check_output(["git", "show", BASE + ":" + path], cwd=ROOT)
    SHA[path] = hashlib.sha256(b).hexdigest()
    return b


def rows(path):
    return list(csv.DictReader(io.StringIO(frozen(PREFIX + path).decode("utf-8-sig"))))


def prior():
    for path in ["scripts/p05/soil.py", "scripts/p03/soil_core.py"]:
        check((ROOT / path).read_bytes().replace(b"\r\n", b"\n") == frozen(path), path)
    r = json.loads(frozen(PREFIX + "p05/receipts/soil-data.json"))
    check(r["seed"] == soil.SEED and tuple(r["actions_mm"]) == soil.DEPTHS
          and tuple(r["laws"]) == soil.LAWS, "P05 constants drifted")
    by_depth = {a["arm"]: int(a["above"]) for a in rows("p05/material-rows.csv")
                if a["part"] == "extreme" and a["arm"].startswith("fixed-")}
    p = [a for a in rows("p05/material-paired.csv")
         if (a["part"], a["left"], a["right"]) == ("extreme", "trace", "stats")]
    columns = ("both_choose", "left_only_above", "right_only_above",
               "both_feasible", "left_only_near", "right_only_near")
    pairs = {a["seed"]: {k: int(a[k]) for k in columns} for a in p}
    visits = [a for a in rows("p06/visits.csv") if a["split"].startswith("extreme")]
    table = []
    for arm in ("geometry", "statistics", "history", "wrong_site"):
        for visit in range(1, 5):
            group = [a for a in visits if a["visit"] == str(visit)
                     and (a["split"] == "extreme-wrong_site") == (arm == "wrong_site")
                     and ("history" if arm == "wrong_site" else arm) in a["id"]]
            check(len(group) == 3, "incomplete P06 table")
            for a in group:
                check(int(a["n"]) == int(a["refused"]) + int(a["above_limit"]) + int(a["feasible"])
                      and int(a["has_option"]) == int(a["unneeded_refusal"]) +
                      int(a["avoidable_above"]) + int(a["feasible"]), "P06 count mismatch")
            values = {k: sum(int(a[k]) for a in group) / 3 for k in
                      ("n", "has_option", "near_1N", "above_limit", "avoidable_above",
                       "unneeded_refusal", "refused")}
            table.append(dict(arm=arm, visit=visit, **values))
    return r["splits"]["extreme"], by_depth, pairs, table


propagate = soil.cpu.propagate


@numba.njit
def prepare(law, wave, peak, delay, dt):
    z, _, energy = propagate((0., 0., 0., 0.), law, dt, wave * peak, True, 0.)
    z[2] *= np.exp(-delay / law[5])
    z[3] *= np.exp(-delay / law[6])
    return z, energy


@numba.njit
def scores(law, state, standard, depths, dt):
    out = np.empty((5, 2))
    book = np.empty((5, 8))
    for k in range(5):
        _, force, energy = propagate(state, law, dt, standard * (depths[k] * .001), False, 0.)
        out[k, 0] = force.max()
        out[k, 1] = np.sqrt(np.mean((force - 60 * standard) ** 2))
        book[k] = energy
    return out, book


def solve(law, wave, time, level, target, dt):
    # At constant shape the two permanent components are nondecreasing in
    # scale and the two recovery terms are positive linear functions of scale.
    if target is not None:
        lo, hi = 90., 145.
        if (prepare(law, wave, lo, time, dt)[0].sum() > target or
                prepare(law, wave, hi, time, dt)[0].sum() < target):
            return None
        for _ in range(42):
            mid = (lo + hi) * .5
            if prepare(law, wave, mid, time, dt)[0].sum() < target:
                lo = mid
            else:
                hi = mid
        level = (lo + hi) * .5
    state, energy = prepare(law, wave, level, time, dt)
    return state, energy, level


def panel(params, dt, limit, verify_all=False):
    law, kinds, peak, sharp, mix, delay = params
    t = np.arange(1, round(.16 / dt) + 1) / round(.16 / dt)
    standard = np.sin(np.pi * t) ** 2
    twin = np.sin(2 * np.pi * t) ** 2
    depths = np.array(soil.DEPTHS)
    result = []
    above = np.zeros(5, dtype=int)
    worst = 0.
    for i in range(soil.CHUNK if verify_all else limit):
        arms = []
        target = None
        for arm in range(4 if i < limit else 1):
            # 00 original, 01 new pressure shape, 10 new parameters, 11 both.
            m = i + (arm // 2) * (soil.CHUNK // 2)
            h = i + (arm % 2) * (soil.CHUNK // 2)
            x = law[:, m].copy()
            w = (1 - mix[h]) * standard ** sharp[h] + mix[h] * twin
            solved = solve(x, w / w.max(), delay[i], peak[i], target, dt)
            if solved is None:
                arms.append(None)
                continue
            state, prep_energy, mag = solved
            score, book = scores(x, state, standard, depths, dt)
            if arm == 0:
                target = state.sum()
                above += score[:, 0] > CAP
            err_mm = abs(target - state.sum()) * 50
            all_energy = np.vstack([prep_energy, book])
            check(err_mm < 1e-9 and soil.cpu.energy_valid(all_energy)
                  and np.isfinite(score).all(), "match or energy failure")
            worst = max(worst, abs(all_energy[:, 7]).max())
            arms.append((mag, err_mm, score))
        if i < limit:
            result.append((delay[i], int(kinds[i]), int(kinds[i + soil.CHUNK // 2]),
                           target * 50, arms))
    return result, above, worst


def compare(u, v):
    both = np.stack([u, v])
    eligible = both[:, :, 0] <= CAP
    common = eligible.all(0)
    n = int(common.sum())
    row = dict(common=n, different_mask=int(np.any(eligible[0] != eligible[1])),
               one_without=int(eligible.any(1).sum() == 1))
    if not n:
        return row
    costs = both[:, common, 1]
    a, b = costs.argmin(1)
    margin = min(costs[0, b] - costs[0, a], costs[1, a] - costs[1, b])
    gain = costs.mean(0).min() - costs.min(1).mean()
    best = np.where(eligible, both[:, :, 1], np.inf).argmin(1)
    return dict(row, winner0=int(np.flatnonzero(common)[a]), winner1=int(np.flatnonzero(common)[b]),
                switched=int(a != b), own_menu_switched=int(best[0] != best[1]),
                margin_N=margin, gain_N=gain)


def summarize(records):
    feasible = [a for a in records if a.get("common", 0) > 0]
    matched = [a for a in records if "common" in a]
    repeated = [a for a in feasible if a.get("repeat_common", 0) > 0]
    robust = [a for a in repeated if min(a["margin_N"], a["repeat_margin_N"]) > 1
              and all(a[k] == a["repeat_" + k] for k in ["winner0", "winner1"])]
    return dict(planned=len(records), matched=len(matched),
                different_mask=sum(a["different_mask"] for a in matched),
                one_without=sum(a["one_without"] for a in matched),
                common=len(feasible), at_least_two=sum(a["common"] >= 2 for a in feasible),
                common_switch=sum(a["switched"] for a in feasible),
                own_menu_switch=sum(a["own_menu_switched"] for a in feasible),
                cross_grid_common=len(repeated), two_grid_switch_gt1N=len(robust),
                mean_oracle_gain_N=float(np.mean([a["gain_N"] for a in feasible])) if feasible else None,
                worst_match_mm=max((a["match_mm"] for a in matched), default=None))


def main(out):
    ref, expected, p05, p06 = prior()
    out.mkdir(parents=True, exist_ok=False)
    rows_out, residuals = [], []
    above = np.zeros(5, dtype=int)
    for block in range(soil.SPLITS["extreme"]):
        params = soil.inputs(soil.CHUNK, "extreme", block)
        regular, count, w = panel(params, soil.cpu.DT, PER_BLOCK, True)
        fine, _, v = panel(params, soil.cpu.DT / 2, PER_BLOCK)
        residuals.extend([w, v])
        above += count
        for i, ((age, first, second, depth, arms), repeat) in enumerate(zip(regular, fine)):
            complete = int(None not in arms and None not in repeat[4])
            for k, name in enumerate(("shape", "material", "both"), 1):
                row = dict(block=block, index=i, arm=name, complete=complete, age_s=age,
                           law0=soil.LAWS[first], law1=soil.LAWS[first if k == 1 else second],
                           current_mm=depth, peak0_N=arms[0][0])
                for prefix, group in [("", arms), ("repeat_", repeat[4])]:
                    if group[k] is None:
                        continue
                    metrics = compare(group[0][2], group[k][2])
                    metrics.update(peak1_N=group[k][0], match_mm=group[k][1])
                    row.update({prefix + a: b for a, b in metrics.items()})
                rows_out.append(row)
        print("blocks", block + 1, "above", above.tolist(), flush=True)
    counts = {"fixed-" + str(x): int(y) for x, y in zip(soil.DEPTHS, above)}
    check(counts == expected and sum(counts.values()) == ref["above_110N"], "P05 regression")
    summary = {}
    for label, selection in [("all", rows_out), ("complete_both_grids", [a for a in rows_out if a["complete"]])]:
        summary[label] = {k: summarize([a for a in selection if a["arm"] == k])
                          for k in ("shape", "material", "both")}
    with (out / "long_pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = sorted({k for a in rows_out for k in a})
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows_out)
    data = dict(base=BASE, source_sha256=SHA,
                np=np.__version__, numba=numba.__version__, p05_fixed=counts,
                p05_paired_extreme_trace_left_stats_right=p05, p06_extreme_means=p06,
                dt_s=[soil.cpu.DT, soil.cpu.DT / 2], per_block=PER_BLOCK,
                largest_balance_error_J=max(residuals), diagnostics=summary,
                table_sha256=hashlib.sha256((out / "long_pairs.csv").read_bytes()).hexdigest())
    (out / "long_summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
