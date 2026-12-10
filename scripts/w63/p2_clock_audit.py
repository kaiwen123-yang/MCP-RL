"""Replay P2 clocks from the frozen result and C1 c-decisions JSON members.
From repository root: python path/to/p2_clock_audit.py --download > audit.json
Optional --raw DIR for a persistent or prepopulated cache. Only reads GitHub.
"""
import argparse
import bisect
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

SOURCES = Path("docs/research/20261210-s1-review")
RUNTIME = "60f305f6ac67fc4b48385e779f6b97b5cc23cca7"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def metadata():
    end = json.loads((SOURCES / "endpoints.json").read_text())
    ports = json.loads((SOURCES / "ports.json").read_text())
    assert end["P2_code"] == ports["P2_frozen_runtime"] == RUNTIME
    items = {}
    for job, case in end["P2"].items():
        for arm, record in case["arms"].items():
            asset, member, start, last, digest = record["source"]
            items[job, arm, "result"] = asset, start, last, digest
            assert member == f"job/{arm}/result.json"
    for row in ports["P2_rows"]:
        asset, member, start, length, digest = row["sources"][1]
        items[row["job"], row["arm"], "decisions"] = asset, start, start + length - 1, digest
        assert member == f"job/{row['arm']}/c-decisions.json"
    index = json.loads(Path(end["audit"]["index"]).read_text())
    for job in end["P2"]:
        for v in index["jobs"][job]["verified_assets"]:
            end["volumes"][str(v["id"])] = [v["name"], v["tag"]]
    assert len(items) == 96
    return end, items


def fetch(item, cache, download, volumes):
    key, (asset, start, last, digest) = item
    path = cache / ("-".join(key) + ".json")
    if path.exists() and checksum(path.read_bytes()) == digest:
        return
    if not download:
        raise ValueError(f"Cache missing or corrupt: {path}")
    filename, tag, *_ = volumes[str(asset)]
    url = f"https://github.com/kaiwen123-yang/MCP-RL/releases/download/{tag}/{filename}"
    data = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--range", f"{start}-{last}",
                                    "--max-filesize", str(last - start + 1), url])
    if len(data) != last - start + 1 or checksum(data) != digest:
        raise ValueError(f"Unexpected member length/hash for {key}")
    path.write_bytes(data)


def events(records, kind):
    return [v for v in records if v["event"] == kind]


def millis(t):
    return round(t * 1000)


def audit_overlap(cached):
    phases = {}
    entries = []
    for (job, arm, kind), r in cached.items():
        if kind != "result":
            continue
        h = r["history"]
        fr = events(h["events"], "intervening_load")
        source = h["source_samples"]
        assert len(source) == 201 and abs(source[-1][0] - source[0][0] - .040) < 1e-8
        delay = None if not fr else round(1000 * (fr[0]["t"] - h["release_s"]), 3)
        entries.append(dict(job=job, arm=arm, peak_RR_fraction=round(h["max_overlap_fraction"], 8),
                            route_pass=r["success"], frozen_mechanism=r["mechanism"],
                            FR_reentry_ms=delay if fr and fr[0]["foot"] == 1 else None))
        c = phases.setdefault(f"{r['case']}_{arm[-2:]}", Counter())
        c["branches"] += 1
        c["old_mechanism_pass"] += r["mechanism"]
        c["FR_first_interference_within_10ms"] += bool(fr and fr[0]["foot"] == 1 and delay < 10)
        c["no_interference"] += not fr
        c["peak_ge_20pct"] += h["max_overlap_fraction"] >= .2
        c["peak_ge_20pct_and_route_pass"] += h["max_overlap_fraction"] >= .2 and r["success"]
    return dict(by_case_planner=phases, per_branch=entries)


def occupancy(r, commits):
    # Only the interval from a support_commit through the next commit (or censoring).
    # Times are integers in ms. The first issue may lead the first commit.
    start = millis(r["query_start_s"])
    pairs = zip(commits, commits[1:] + [dict(t=r["query_end_s"])])
    spans = [(millis(e["t"]) - start, millis(nxt["t"]) - start, e["option"]) for e, nxt in pairs]
    def cover(a, b):
        cs = [sum(max(0, min(b, y) - max(a, x)) for x, y, k in spans if k == mode)
              for mode in range(4)]
        assert sum(cs) == b - a
        return cs
    return dict(ms8_11=cover(8000, 11000), ms11_14=cover(11000, 14000), ms11_24=cover(11000, 24000),
                wait_carried_into_11s=any(x < 11000 < y and k == 2 for x, y, k in spans),
                new_wait_commits11_14=sum(11000 <= x < 14000 and k == 2 for x, y, k in spans))


def aggregate_occupancy(rows):
    return dict(branches=len(rows), with_new_wait_11_14=sum(bool(r["new_wait_commits11_14"]) for r in rows),
                wait_carried_into_11s=sum(r["wait_carried_into_11s"] for r in rows),
                total_new_wait_11_14=sum(r["new_wait_commits11_14"] for r in rows),
                windows_ms={w: dict(median_wait=median(r[w][2] for r in rows),
                                    median_wait_plus_protect=median(r[w][1]+r[w][2] for r in rows),
                                    summed_by_mode=[sum(r[w][m] for r in rows) for m in range(4)])
                            for w in ("ms8_11","ms11_14","ms11_24")})


def analyze(cached, end, items):
    src = []
    per = {}
    windows = {}
    all_ages = []
    offsets = []
    first = {}
    for job, parent in end["P2"].items():
        fixed = []
        for arm in parent["arms"]:
            r = cached[job, arm, "result"]
            assert r["source_prefix_sha256"] == parent["support_sha256"] and r["code"] == RUNTIME
            src.append([job, arm, items[job, arm, "result"][-1]])
            if arm.endswith("C0"):
                fixed.append(r)
                continue
            dec = cached[job, arm, "decisions"]
            key = f"{job}-{arm}"
            first[key] = dec[0]["selected"][0]
            issues = events(r["events"], "option_issued")
            commits = events(r["events"], "support_commit")
            assert len(issues) == len(commits)
            windows[key] = occupancy(r, commits)
            times = [millis(d["t"]) for d in dec]
            c = Counter()
            c["search"] = len(dec)
            c["issued"] = len(issues)
            c["prediction_steps"] = sum(d["predicted_steps"] for d in dec)
            assert c["prediction_steps"] == r["c_prediction_steps"]
            for d in dec:
                scores = d["scores"]
                assert len(scores) in (12, 16)
                c["rollouts"] += len(scores)
                if len(scores) == 16:
                    # Frozen cd_response.candidates/search emits 4 x 3 raw actions, then four means.
                    # Mode 2 uses scores at zero-based indices 6,7,8,14. No XY enters wait transfer.
                    c["wait_enabled_search"] += 1
                    c["four_wait_scores_exact"] += len({scores[i] for i in (6, 7, 8, 14)}) == 1
                    c["all_wait_raw_scores_exact"] += len(set(scores[6:9])) == 1
                predicted = events(d["predicted_modes"], "support_commit")
                c["search_winner_no_commit"] += not predicted
                if d["selected"][0] == 2:
                    c["wait_wins"] += 1
                    c["wait_win_no_next_commit"] += len(predicted) < 2
                    c["wait_win_no_first_commit"] += not predicted
                    if predicted:
                        e = predicted[0]
                        assert e["option"] == 2
                        c["wait_win_request_beyond_window"] += e["t"] + e["action"][3] > d["t"] + .35

                c["all_candidates_complete_by_step_count"] += d["predicted_steps"] == len(scores) * 1750
                c["search_fallback"] += d["disposition"] != "best_validated_discrete_option"
            used = Counter()
            for e, b in zip(issues, commits):
                i = bisect.bisect_right(times, millis(e["t"])) - 1
                assert i >= 0 and b["option"] == e["option"] and b["t"] >= e["t"] - 1e-8
                d = dec[i]
                pred = events(d["predicted_modes"], "support_commit")
                age = millis(e["t"]) - times[i]
                all_ages.append(age)
                c["issued_after_2ms"] += age > 2
                c["issued_exactly_2ms"] += age == 2
                c["issued_same_tick"] += age == 0
                c["issued_after_350ms"] += age > 350
                c["issued_mode_changed"] += e["option"] != d["selected"][0]
                c["issued_without_matching_predicted_ordinal"] += used[i] >= len(pred)
                c["first_issue_pred_without_commit"] += used[i] == 0 and not pred
                c["is_repeat_issue"] += used[i] > 0
                if used[i] < len(pred):
                    p = pred[used[i]]
                    diff = millis(b["t"]) - millis(p["t"])
                    offsets.append(abs(diff))
                    c["ordinal_comparisons"] += 1
                    c["ordinal_clock_equal"] += diff == 0
                    c["ordinal_mode_pair_equal"] += p["option"] == b["option"] and p["pair"] == b["pair"]
                    c["ordinal_clock_mode_pair_equal"] += (diff == 0 and p["option"] == b["option"]
                                                            and p["pair"] == b["pair"])
                used[i] += 1
                if b["option"] == 3:
                    c["detour"] += 1
                    c["detour_plus15"] += abs(b["action"][1] - .015) < 1e-12
                    c["detour_pair_excludes_RR"] += 3 not in b["pair"]
                if b["option"] == 2:
                    c["wait_commits"] += 1
                    c["wait_commits_above_350ms"] += b["action"][3] > .35
                    c["wait_end_outside_source_model_window"] += millis(b["t"]) + b["action"][3] * 1000 > times[i] + 350
            c["unused"] = len(dec) - len(used)
            c["search_at_least_two_issues"] = sum(n >= 2 for n in used.values())
            per[key] = dict(c)
        assert len(fixed) == 2
        assert {k for k in fixed[0] if fixed[0][k] != fixed[1][k]} <= {
            "material_fit", "material_forecast_method", "worker_pid", "wall_s"}
    src_digest = checksum(json.dumps(sorted(src), sort_keys=True).encode())
    assert src_digest == end["B3"]["report"]["source_set_sha256"]
    counts = Counter()
    for c in per.values():
        counts.update(c)
    counts["parents_first_C1_mode_diff_between_A0_A1"] = sum(
        first[f"{k}-A0C1"] != first[f"{k}-A1C1"] for k in end["P2"])
    counts["issues_median_age_ms"] = median(all_ages)
    counts["ordinal_median_abs_clock_diff_ms"] = median(offsets)
    counts["potential_redundant_wait_rollouts"] = 3 * counts["four_wait_scores_exact"]
    counts["potential_redundant_wait_prediction_steps"] = counts["potential_redundant_wait_rollouts"] * 1750
    return dict(runtime=RUNTIME, input_members=len(items), sha256_verified=len(items),
                raw_bytes=sum(z-a+1 for _,a,z,_ in items.values()), source_set_sha256=src_digest,
                new_physics_steps=0, new_predictor_steps=0,
                methods=["Read 64 result and 32 C1 c-decisions JSON members. Member digests from endpoints and ports, not a full archive audit.",
                         "Only C1 for search counts. Time in simulated ms rounded on the 2ms grid. Match latest search at/before issue.",
                         "2ms refers to model-prediction valid_until, not a measured wall delay or a hard safety violation.",
                         "Ordinal: match k-th issue using a search with k-th predicted support_commit of that search winner. No post-hoc nearest alignment.",
                         "A matching clock, mode and pair does not establish equivalent pre-commit reference, trajectory or GRF.",
                         "Wait XY is discarded by transfer. Reusing duplicate results must preserve original weights, masks, RNG, hard checks and timing.",
                         "Pending pair excludes RR is a commit attribute. Detour is not an observed footstep or a measured bypass.",
                         "Wait win no next commit: no second support_commit in predicted_modes, includes absent first commit.",
                         "Occupancy by mode = quick, protect, wait, detour. Commit to next commit or censoring, clipped to query-relative windows. Not duration of physical stillness.",
                         "Old footprint peak only: RR center soft, Fz >=1 N, whole-sole overlap after low-load release. Ignores intervening load and continuity. Not a B3 per-branch classification.",
                         "64 result histories each have 201 FR source samples spanning 40ms. This is not a fresh replay of the native force streams."],
                occupancy_C1=aggregate_occupancy(list(windows.values())), occupancy_C1_by_branch=windows,
                frozen_overlap=audit_overlap(cached),
                counts=counts, per_C1_branch=per)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    end, items = metadata()
    with TemporaryDirectory() as tmp:
        cache = args.raw or Path(tmp)
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda i: fetch(i, cache, args.download, end["volumes"]), items.items()))
        cached = {key: json.loads((cache / ("-".join(key) + ".json")).read_text()) for key in items}
        print(json.dumps(analyze(cached, end, items), indent=2))


if __name__ == "__main__":
    main()
