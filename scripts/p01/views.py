#!/usr/bin/env python3
"""W63 R3 frozen-receipt regression. Run from the repository root. Only reads JSON."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean, median

SOURCE = Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next/r3-views.json")
SHA256 = "1ff87c0be4b6132f9f000498473024c1c4621a872f9ac97fe458c728d0f597ba"
ARM = ("shared", "private_per_foot", "reset", "age_only")
MODE = ("quick", "protect", "wait", "detour")
GEOMETRY = ("causal_linear", "measured_future_decomposition_only")
MODELS = ARM + ("fixed_spectrum", "frozen_PANN", "hold_last")
THRESHOLD_UM = 50.0


def require(value, reason):
    if not value:
        raise ValueError(reason)


def decision(rows, name):
    gains, raw, gated = [], Counter(), Counter()
    for row in rows:
        record = row["choices"][name]
        values = record["score_um"]
        require(len(values) == len(row["mask"]) == 4, "action dimension")
        valid = {i: v for i, v in enumerate(values) if v is not None}
        require(0 in valid and all(row["mask"][i] and math.isfinite(v) for i, v in valid.items()),
                "missing quick, masked or nonfinite score")
        best = min(valid, key=lambda i: (valid[i], i))
        gain = valid[0] - valid[best]
        choice = best if gain > THRESHOLD_UM else 0
        require(choice == record["choice"], name + " decoder mismatch")
        gains.append(gain)
        raw[MODE[best]] += 1
        gated[MODE[choice]] += 1
    return dict(argmin_counts=dict(raw), gated_counts=dict(gated),
                median_gain_um=median(gains), max_gain_um=max(gains),
                disagreements_vs_shared=sum(r["choices"][name]["choice"] !=
                    r["choices"]["shared"]["choice"] for r in rows))


def diagnose(data):
    sources = data["sources"]
    rows = [r for s in sources for r in s["records"]]
    errors = [e for r in rows for e in r["errors_8ms"]]
    counts = {s["job"]: len(s["records"]) for s in sources}
    released = sum(r["release"] is not None for r in rows)
    require(len(sources) == len(counts) == 3 and sorted(counts.values()) == [4, 4, 30], "source mix")
    require(len(rows) == 38 and released == 35, "observations")
    require(all(r["release"] is None or r["release"] <= r["t"] + 1e-9 for r in rows), "future release")
    choices = {name: decision(rows, name) for name in ARM}
    require(choices["shared"]["argmin_counts"] == {"detour": 35, "wait": 3}, "raw shared rank")
    require(all(choices[n]["gated_counts"] == {"quick": 38} for n in ARM[:3]), "gated decisions")
    require(choices["age_only"]["disagreements_vs_shared"] == 7, "age comparator")
    phases = dict(Counter(e["phase"] for e in errors))
    common = [e for e in errors if all(e[g][k] is not None and math.isfinite(e[g][k])
                                        for g in GEOMETRY for k in MODELS)]
    require(len(common) == len(errors) == 61 and phases == {"bearing": 61}, "force sample support")
    forecasts = {}
    for g in GEOMETRY:
        y = [e[g] for e in common]
        maes = {k: fmean(abs(v[k]) for v in y) for k in MODELS}
        for k in MODELS:
            stored = data["summary"]["forecast"]["all"][g][k]
            require(stored["common_n"] == len(y) and math.isclose(
                maes[k], stored["common_mae_N"], rel_tol=1e-12, abs_tol=1e-12), g + "/" + k)
        forecasts[g] = dict(common_mae_N=maes,
            shared_worse_than_hold_last_n=sum(abs(v["shared"]) > abs(v["hold_last"]) for v in y),
            shared_private_distinct_n_at_1e_7_N=sum(abs(v["shared"]-v["private_per_foot"]) > 1e-7 for v in y))
    return dict(schema="w63-r3-frozen-receipt-v1", ok=True, receipt=str(SOURCE), sha256=SHA256,
                observations=len(rows), post_release=released, n_sources=len(counts),
                source_counts=counts, threshold_um=THRESHOLD_UM, decisions=choices,
                common_8ms_n=len(common), phase_counts=phases, forecasts=forecasts,
                new_physics_steps=0, new_training_updates=0)


def main():
    try:
        raw = SOURCE.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == SHA256, "receipt hash differs from 48186e9d")
        output = diagnose(json.loads(raw))
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        output = dict(ok=False, error=str(exc))
    print(json.dumps(output, allow_nan=False, sort_keys=True))
    return 0 if output["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
