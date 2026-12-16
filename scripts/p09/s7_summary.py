"""P09 S7 aggregation. Same-world contrasts, seed-level slices, no best-checkpoint selection."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .s7_control import GROUPS, MENUS, PANELS, PARENTS, POLICIES, design, require


def expected():
    return {
        (family, arm, seed, panel)
        for family in MENUS
        for arm in POLICIES
        for seed in range(8011, 8017)
        for panel in PANELS
        if family != "B2" or seed == 8015
    }


def termination(row, family):
    """First termination, with the original zero-based policy clock everywhere."""
    if row["full16"]:
        return "none"
    if not row["reason"] & 1:
        return "nonfall"
    if row["fall_extension"]:
        return "extension"
    release = row["fork_tick"] + {"A": -20, "B": 20, "B2": 0}[family]
    first = round(row["first_termination_s"] * 50) - 1
    if first < release - GROUPS[family][2]:
        return "pre"
    if first < release:
        return "wait"
    return "early" if first < release + 75 else "late12"


def paired(rows, family, detail):
    """Rows are (baseline, candidate, usable12, usable16). Keep all counts unconditional."""
    counts = Counter()
    timing = Counter()
    values = defaultdict(list)
    cost = defaultdict(list)
    for base, y, ok12, ok16 in rows:
        keys = (
            "entered",
            "strict",
            "full12",
            "fall12",
            "strict12_alive16",
            "full16",
            "strict16_progress",
            "strict16",
            "sensitivity15",
            "sensitivity40",
            "joint_limit",
            "nonfinite",
            "fall_extension",
        )
        counts.update({k: int(y[k]) for k in keys})
        counts.update(
            n=1,
            modified=int(y["changed_ticks"] > 0),
            warned=int(y["warning_ticks"] > 0),
            lost_after_strict=int(y["strict"] and not y["full16"]),
            late_stall=int(y["strict12_alive16"] and not y["strict16_progress"]),
            late_tilt=int(y["strict16_progress"] and not y["strict16"]),
            changed_after_force=int(
                y["fork_order"].get("force_before_edit", False) and y["changed_ticks"] > 0
            ),
        )
        timing[termination(y, family)] += 1
        for key, ok in (("strict", ok12), ("strict16", ok16)):
            difference = int(y[key]) - int(base[key])
            counts[key + "_gained"] += int(difference > 0)
            counts[key + "_lost"] += int(difference < 0)
            counts[key + "_usable"] += int(ok)
            counts[key + "_gained_usable"] += int(ok and difference > 0)
            counts[key + "_lost_usable"] += int(ok and difference < 0)
        if base["reason"] & 1 and y["reason"] & 1:
            delay = y["first_termination_s"] - base["first_termination_s"]
            values["both_fall_delay_s"].append(delay)
            counts["both_fall_later"] += int(delay > 1e-6)
        if y["recovery_window"]:
            counts["recovery_reached"] += 1
            counts["recovery_missed"] += int(y["max_run"] < 11)
        if "brake" in y:
            counts["release_reached"] += 1
            counts["stop_over"] += int(y["brake"]["stop_over"] > 0)
            counts["stop_rebound"] += int(y["brake"]["stop_rebound_ms"] is not None)
        for key in ("restart_peak20_N", "restart_peak40_N", "work_J_m", "loaded_slip_mm"):
            if y[key] is not None:
                values[key].append(y[key])
            if base["strict16"] and y["strict16"] and base[key] is not None and y[key] is not None:
                cost[key].append(y[key] - base[key])
    counts["both_fall"] = len(values["both_fall_delay_s"])
    counts["both_fall_later"] += 0

    def stat(a):
        return {
            "n": len(a),
            "median": float(np.median(a)) if a else None,
            "mean": float(np.mean(a)) if a else None,
            "p95": float(np.percentile(a, 95)) if a else None,
        }

    keys = ("restart_peak20_N", "restart_peak40_N", "work_J_m", "loaded_slip_mm")
    require(sum(timing.values()) == len(rows), "S7 termination accounting")
    result = {
        "counts": dict(counts),
        "terminations": dict(timing),
        "fall_delay_s": stat(values["both_fall_delay_s"]),
        "paired_cost_delta_both_strict16": {k: stat(cost[k]) for k in keys},
    }
    if detail:
        result["observed_cost"] = {k: stat(values[k]) for k in keys}
    return result


def summarize(result_paths):
    """Read exactly the 78 assigned results and their immutable per-world tables."""
    paths = [Path(p) for p in result_paths]
    seen = set()
    groups = defaultdict(list)
    issues = []
    registry, sources = set(), set()
    physical = 0
    for p in sorted(paths):
        if p.is_dir():
            p = p / "result.json"
        r = json.loads(p.read_bytes())
        family, arm, seed, panel = (r[k] for k in ("family", "arm", "seed", "panel"))
        key = family, arm, seed, panel
        plan = design(*key)
        require(
            r["id"] == f"P04-dev-P9-s7-{family}-{arm}-{seed}-{panel}" and key not in seen,
            "S7 duplicate or altered cell",
        )
        seen.add(key)
        sources.add(r["source"])
        registry.add(r["registry"])
        require(
            r["status"] == "complete"
            and not r["blocked"]
            and r["positions"] == r["physical"] == plan["positions"]
            and r["replicas"] == PARENTS,
            "S7 incomplete",
        )
        physical += r["physical"]
        payload = (p.parent / "cases.json").read_bytes()
        require(hashlib.sha256(payload).hexdigest() == r["cases_sha256"], "unbound S7 table")
        data = json.loads(payload)
        require(
            all(data["plan"][k] == r[k] for k in ("family", "arm", "seed", "panel", "checkpoint"))
            and data["counts"] == r["counts"]
            and tuple(data["plan"]["arms"]) == plan["arms"],
            "S7 arm or score mismatch",
        )
        table = data["rows"]
        require(
            len(table) == plan["positions"]
            and len(data["comparable"]) == PARENTS
            and len(data["extension_comparable"]) == PARENTS,
            "S7 denominator",
        )
        if (
            r["replica_disagreements"]
            or r["extension_disagreements"]
            or not r["replica_gate"]
            or not r["extension_gate"]
        ):
            issues.append(
                {
                    k: r[k]
                    for k in (
                        "id",
                        "replica_disagreements",
                        "extension_disagreements",
                        "replica_gate",
                        "extension_gate",
                        "valid_pairs",
                        "extension_valid_pairs",
                    )
                }
            )
        for index, y in enumerate(table):
            slot, i = divmod(index, PARENTS)
            label = plan["arms"][slot]
            require(y["arm"] == label and y["world"] == GROUPS[family][1] + i, "S7 world misalignment")
            clean12 = r["replica_gate"] and data["comparable"][i]
            clean16 = r["replica_gate"] and r["extension_gate"] and data["extension_comparable"][i]
            # Only retain selected summary fields, not dense samples or nested time windows.
            row = {
                k: y[k]
                for k in (
                    "entered",
                    "full12",
                    "strict",
                    "fall12",
                    "fall_extension",
                    "reason",
                    "first_termination_s",
                    "fork_tick",
                    "strict12_alive16",
                    "full16",
                    "strict16_progress",
                    "strict16",
                    "sensitivity15",
                    "sensitivity40",
                    "nonfinite",
                    "joint_limit",
                    "warning_ticks",
                    "changed_ticks",
                    "fork_order",
                    "recovery_window",
                    "restart_peak20_N",
                    "restart_peak40_N",
                    "work_J_m",
                    "loaded_slip_mm",
                    "max_run",
                    "brake",
                )
                if k in y
            }
            if slot == 0:
                table[i] = row
            groups[family, arm, label, seed].append((table[i], row, clean12, clean16))
    require(
        seen == expected() and len(registry) == len(sources) == 1 and physical == 26496,
        "S7 missing cells or changed provenance",
    )
    families = {}
    for f, menus in MENUS.items():
        out = families[f] = {}
        seeds = [8015] if f == "B2" else range(8011, 8017)
        for arm in POLICIES:
            methods = out[arm] = {}
            for label in menus:
                per = {str(s): paired(groups[f, arm, label, s], f, False) for s in seeds}
                all_rows = [r for s in seeds for r in groups[f, arm, label, s]]
                require(len(all_rows) == len(seeds) * len(PANELS) * PARENTS, "S7 arm size")
                methods[label] = {"all": paired(all_rows, f, True), "by_seed": per}
    return {
        "families": families,
        "jobs": len(paths),
        "positions": physical,
        "replicas": PARENTS * len(paths),
        "scientific": physical - PARENTS * len(paths),
        "source": next(iter(sources)),
        "registry": next(iter(registry)),
        "failed_base_gate": sum(not x["replica_gate"] for x in issues),
        "failed_extension_gate": sum(not x["extension_gate"] for x in issues),
        "replica_issues": issues,
        "scope": "S7 development forks only. Never pool as independent seeds or native MPC-WBC evidence.",
        "counts": "All rows retain early failures. Usable counts also require block gate and world replica match.",
        "costs": "Absolute values conditional on availability. Paired costs are candidate minus original on both strict16 only.",
        "delay": "Positive delay among pairs of falls does not count as a rescue.",
    }
