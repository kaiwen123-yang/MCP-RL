"""Exploratory re-expression of committed RV3 development measurements. Run from repository root."""
import hashlib
import json
from pathlib import Path
from statistics import mean

TABLE = Path("docs/research/20261210-s1-review/segment_decomposition.json")
ENDPOINT = Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/"
                "w63/reorientation/paired-physical-endpoint-v1.json")
HIST = ("fresh", "loaded")
MEASURES = {
    "registered_full_J": lambda x: x["work_J"],
    "matched_progress_J": lambda x: x["out_J"] + x["return_J"],
    "to_first_home_stable_J": lambda x: x["work_J"] - x["after_home_J"],
    "J_per_sampled_xy_m": lambda x: x["work_J"] / x["xy_m"],
}


def evaluate(f, rows):
    parents = sorted({p for p, _, _ in rows})
    recs, simple, oracle = [], [], []
    for p in parents:
        if not all((p, h, m) in rows for h in HIST for m in range(4)):
            continue
        modes = [m for m in range(4) if all(rows[p, h, m]["success"] for h in HIST)]
        assert all(m in modes for m in (0, 1))
        costs = [{m: f(rows[p, h, m]) for m in modes} for h in HIST]
        blind = min(modes, key=lambda m: mean(c[m] for c in costs))
        best = [min(c, key=c.get) for c in costs]
        gain = 1 - mean(min(c.values()) for c in costs) / mean(c[blind] for c in costs)
        savings = [1 - c[1] / c[0] for c in costs]
        oracle.append(gain)
        simple.extend(savings)
        recs.append(dict(parent=p, common_modes=modes, protect_vs_quick_fraction=savings,
                         hindsight_best_per_history=best, best_common_mode=blind,
                         hindsight_history_increment_fraction=gain))
    assert len(recs) == 6
    return dict(paired_histories=len(simple), protect_lower_count=sum(x > 0 for x in simple),
                mean_protect_vs_quick_fraction=mean(simple),
                n_changed_optimum=sum(len(set(r["hindsight_best_per_history"])) > 1 for r in recs),
                mean_hindsight_history_increment_fraction=mean(oracle), by_parent=recs)


def main():
    rows = {(x["id"], x["history"], x["mode"]): x for x in json.loads(TABLE.read_bytes())["rows"]}
    endpoint = json.loads(ENDPOINT.read_bytes())
    assert len(rows) == 52
    for r in endpoint["branch_matrix"]:
        for m, ran in enumerate(r["worked"]):
            key = (r["parent"], r["history"], m)
            assert ran == (key in rows)
            if ran:
                obs = rows[key]
                assert obs["success"] == r["successful"][m]
                if obs["success"]:
                    assert abs(obs["work_J"] - r["recorded_J"][m]) < 1e-7
    values = {name: evaluate(f, rows) for name, f in MEASURES.items()}
    known = endpoint["measured_four_option_reference"]["interval"]["mean"]
    assert abs(known - values["registered_full_J"]["mean_hindsight_history_increment_fraction"]) < 1e-12
    print(json.dumps(dict(input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in [TABLE, ENDPOINT]},
                          new_physics_steps=0, history_order=HIST, modes=["quick", "protect", "wait", "detour"],
                          assigned=64, observed=52, completed=sum(r["success"] for r in rows.values()),
                          missing_parents_in_complete_panel=[x["parent"] for x in endpoint["same_action_intervention"]
                                                             if x["parent"] not in endpoint["full_crossfittable_parents"]],
                          notes=[
                              "Post-hoc development sensitivity, 6 of 8 A parents, 3 materials, both histories, equal weights. No independent 12-trial significance.",
                              "Only full 24s work is the registered endpoint. Matched progress excludes the turn/overshoot. First stable truncates later corrections. XY is measured 500Hz accumulated distance.",
                              "Positive fixed comparison = 1 - protect/quick, a different denominator from history value. Mode denotes first commit, then quick.",
                              "Hindsight increment = 1 - mean(best costs per history)/best mean common action cost. Common successful actions only, including two parents without wait.",
                              "Hindsight uses actual outcomes. These are not policy results or evidence of robust gains. Exclusion of 630804 depends on failed quick, so do not generalize."],
                          measures=values), indent=2))


if __name__ == "__main__":
    main()
