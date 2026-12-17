"""Compute descriptive comparisons from a sealed snapshot. No network or simulator."""

import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CARDS = ("short_brake", "hidden_hold")
METRICS = (
    "net_m",
    "full_slip_m",
    "post_work_J",
    "post_single_N",
    "post_20ms_Ns",
    "worst_first4_Ns",
    "worst_first10_Ns",
    "tilt_rms_rad",
    "tilt_peak_rad",
    "work_per_m",
    "score",
)


def summarize(records):
    rows = records["rows"]
    data = {}
    for arm in ("serial", "parallel", "blocked_return"):
        pair = [rows[c + "-" + arm] for c in CARDS]
        trials = [u for r in pair for u in r["attempt_clocks"]]
        within = sum(u["elapsed_ns"] <= 20_000_000 for u in trials)
        chosen = sum(u["applied"] and u["selected"] == 2 for u in trials)
        effects = [v["effect"] for v in pair]
        if not (
            within == sum(e["within20"] for e in effects)
            and chosen == sum(e["accepted"] for e in effects)
            and len(trials) == sum(e["attempts"] for e in effects)
        ):
            raise ValueError("mismatch in independent timing count")
        samples = [u for u in trials if u["full_ns"] is not None]
        clocks = {}
        for key in ("1", "2"):
            durations = [
                (u["spans_ns"][key][1] - u["spans_ns"][key][0]) / 1e6
                for u in trials
                if u["spans_ns"]
            ]
            if durations:
                clocks[key] = median(durations)
        data[arm] = {
            "success": sum(r["success"] for r in pair),
            "attempts": len(trials),
            "within20": within,
            "accepted": chosen,
            "changed": sum(e["changed"] for e in effects),
            "full20": sum(u["full_ns"] <= 20_000_000 for u in samples),
            "increment_median_ms": median(u["elapsed_ns"] for u in trials) / 1e6
            if trials
            else None,
            "full_median_ms": median(u["full_ns"] for u in samples) / 1e6
            if samples
            else None,
            "solver_median_ms": clocks,
        }
    for ref in ("blocked_return", "serial"):
        contrasts = {}
        for k in METRICS:
            triplets = []
            for c in CARDS:
                b = rows[c + "-" + ref]
                y = rows[c + "-parallel"]
                if (
                    b["success"]
                    and y["success"]
                    and b[k] is not None
                    and y[k] is not None
                ):
                    triplets.append((b[k], y[k], y[k] - b[k]))
            if len(triplets) == 2:
                x, y = (
                    sum(z) / 2 for z in zip(*[r[:2] for r in triplets], strict=True)
                )
                contrasts[k] = {
                    "base": x,
                    "parallel": y,
                    "rel_pct": 100 * (y - x) / x if x else None,
                    "per_card_delta": [r[2] for r in triplets],
                }
        data["vs_" + ref] = contrasts
    return data


if __name__ == "__main__":
    snapshot = json.loads((HERE / "bridge.json").read_bytes())
    result = {}
    for group in ("P11", "P11H"):
        for key, val in snapshot["owners"][group]["pilot"].items():
            if (
                val.get("accepted")
                and val["accepted"]["status"] == "complete"
                and val["recorded"] == 6
            ):
                result[key] = summarize(val)
    print(json.dumps(result, indent=2, allow_nan=False))
