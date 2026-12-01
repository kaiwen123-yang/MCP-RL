"""Measured W62 native evaluation costs by material case and frozen evaluation stage."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median

from w62.pool_workload import clock_paths

ORIGINAL_SECONDS = {"e30": 30, "e60": 60, "e300": 300, "e600": 600}
WINDOW_SECONDS = {"short": 168, "recovered": 288}
HORIZONS = {**ORIGINAL_SECONDS, **WINDOW_SECONDS}
LEARNED = {"PPO", "SPO", "E-Fisher", "E-nominal", "E-exec"}


def _read(path):
    return json.loads(path.read_bytes())


def _identity(proof, head, case, kind, condition):
    identity = ("w62-e-r12-original-continuous-v2" if kind in ORIGINAL_SECONDS
                else "w62-e-legacy-public-target-v2")
    return (proof.get("head") == head and proof.get("case") == case
            and proof.get("stage", "").lower() == kind and proof.get("condition") == condition
            and proof.get("evaluator_identity") == identity)


def _full_horizon(proof, kind):
    seconds = HORIZONS[kind]
    if (proof.get("error") or proof.get("physical_samples") != seconds * 5000
            or abs(proof.get("physical_s", 0.0) - seconds) > 0.0002):
        return False
    if kind in ORIGINAL_SECONDS:
        return proof.get("stage_status") == "passed" and proof.get("qualification_usable") is True
    # The pass/fail revisit score is independent of the cost of integrating the full window.
    return proof.get("stage_status") in {"passed", "mechanism_criteria_unmet"}


def native_stage_costs(jobs, ledger):
    samples = defaultdict(list)
    paid = defaultdict(float)
    closed = defaultdict(int)
    open_clocks = defaultdict(list)
    blocked = set()
    frozen = {p.parent.name: _read(p) for p in ledger.glob("*-s*/freeze-08192.json")}
    for job in jobs:
        if not job["job"].startswith("w62-e-final-"):
            continue
        cmd = job["command"]
        if cmd[1:3] != ["-m", "w62.learning.final"]:
            continue
        method, seed, version, case, stage, condition = cmd[3:]
        kind = stage.lower()
        head = f"{method.lower()}-s{seed}"
        learned = method in LEARNED and version == "32"
        reference = method in {"Fixed-B0", "Zero-actor"} and version == "0"
        if not (learned or reference) or kind not in HORIZONS:
            continue
        if reference and kind in ORIGINAL_SECONDS and "-continuous-v2-" not in job["job"]:
            continue
        label = head + "-continuous-v2" if reference and kind in ORIGINAL_SECONDS else head
        experiment = job["job"].rsplit("-", 1)[0]
        path = ledger / "final-evaluation" / label / (experiment + "-physical.json")
        key = case, kind
        if learned:
            freeze = frozen.get(head)
            if not freeze or freeze["method"] != method or freeze["seed"] != int(seed) or freeze["cumulative_used"] != 8192:
                continue
        if not path.is_file():
            if learned and job["state"] == "running":
                clocks = [(float(_read(p)["physical_time_s"]), p) for p in clock_paths(job) if p.is_file()]
                if clocks:
                    seconds, source = max(clocks)
                    fraction = min(1.0, max(0.0, seconds / HORIZONS[kind]))
                    paid[key] += fraction
                    open_clocks[key].append(dict(lease=job["job"], physical_s=seconds,
                                                 clock=str(source), fraction=fraction))
            continue
        proof = _read(path)
        if not _identity(proof, head, case, kind, condition):
            continue
        if learned:
            if proof.get("actor_sha256") != freeze["new_checkpoint_sha256"]:
                continue
            if proof.get("physical_samples", 0) > 0:
                closed[key] += 1
                if kind in ORIGINAL_SECONDS and proof["stage_status"] != "passed":
                    later = list(ORIGINAL_SECONDS)[list(ORIGINAL_SECONDS).index(kind) + 1:]
                    blocked.update((head, case, stage_name) for stage_name in later)
        if job["state"] != "ended" or job.get("exit_code") != 0 or not _full_horizon(proof, kind):
            continue
        start, end = (datetime.fromisoformat(job[k]) for k in ("started", "ended"))
        samples[key, learned].append(dict(
            lease=job["job"], receipt=str(path), started=job["started"], ended=job["ended"],
            wall_s=(end - start).total_seconds(), simulation_s=proof["physical_s"],
            physical_steps=proof["physical_samples"], stage_status=proof["stage_status"],
            actor_sha256=proof.get("actor_sha256"), source_condition=condition))

    result = {}
    for case in ("A", "B"):
        stages = {}
        for kind in HORIZONS:
            key = case, kind
            own = samples[key, True]
            controls = samples[key, False]
            selected = own or controls
            if not selected:
                raise ValueError(f"No full verified native timing for material {case}, stage {kind}")
            minutes = median(x["wall_s"] for x in selected) / 60
            nominal = 15 if kind in ORIGINAL_SECONDS else 30
            gated = sum(c == case and k == kind for _, c, k in blocked)
            remaining = max(0.0, nominal - gated - closed[key] - paid[key])
            stages[kind] = dict(
                selected_source="learned_v032" if own else "matched_untrained_v000",
                full_learned_sample_count=len(own), full_reference_sample_count=len(controls),
                minutes_per_complete_native_lease=minutes,
                learned_samples=sorted(own, key=lambda row: row["ended"]),
                reference_lease_ids=sorted(x["lease"] for x in controls),
                planned=nominal, closed_learned_physical_receipts=closed[key],
                blocked_by_earlier_original=gated, open_measured_clocks=open_clocks[key],
                remaining_equivalent_full_leases=remaining, remaining_slot_h=remaining * minutes / 60)
        result[case] = stages
    return result


def case_weighted_costs(case_costs, stages):
    """Equal registered numbers of A and B cases give these per-stage budget averages."""
    return {stage: sum(case_costs[c][stage]["minutes_per_complete_native_lease"]
                       for c in ("A", "B")) / 2 for stage in stages}

