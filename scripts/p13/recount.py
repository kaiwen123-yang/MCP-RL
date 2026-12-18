"""Independent final recount of the 48 P12C confirm parents. Read only on D57."""

import json
import numpy as np
from p07.common import BASE, POOL, read, sha, check
from p10.plan import PUB
from p11.report import delta
from p09.native_plan import CARDS
from p12.c import ARMS

C = BASE / "MCP-RL-p04-c449e89393ea/work/p04"


def main():
    state = read(C / "P12C/status.json")
    done = read(C / "P12C/complete.json")
    check(
        sha(C / "P12C/status.json") == done["results"]
        and done["published"] == len(state["tasks"]) == 66,
        "closure",
    )
    for k, x in state["tasks"].items():
        certificate = read(PUB / "complete" / (k + ".json"))
        check(
            x["stage"] == "done"
            and x["lease"] == sha(POOL / (k + ".json")) == certificate["ticket_sha256"]
            and x["result"] == sha(C / k / "result.json")
            and x["assets"] == [a["id"] for a in certificate["assets"]]
            and all(
                a["state"] == "uploaded" and a == read(PUB / "proofs" / (a["name"] + ".json"))
                for a in certificate["assets"]
            ),
            "receipt",
        )
    q = C / "P04-dev-PX12C-report-confirm"
    check(read(q / "result.json")["effects"] == sha(q / "effects.json"), "release report changed")
    frozen = read(q / "effects.json")
    rows = []
    files = []
    stops = {}
    for i in range(2528, 2576):
        k = f"P04-dev-PX12C-control-confirm-{i}"
        work = C / k
        main = read(work / "result.json")
        check(main["control_sha256"] == sha(work / "control.json"), "panel")
        z = read(work / "control.json")
        check(not z["blocked"] and z["phase"] == "confirm" and z["parent"] == i, "cohort")
        files.append(
            dict(
                job=k,
                assets=state["tasks"][k]["assets"],
                control=main["control_sha256"],
                status=z["status"],
            )
        )
        if z["status"] != "complete":
            stops[str(i)] = z["reason"]
        for card in CARDS:
            v = dict(i=i, card=card, medium="soft" if i % 2 else "rigid")
            for arm in ARMS:
                key = card + "-" + arm
                d = z["rows"].get(key)
                if d is None:
                    check(z["status"] != "complete", "partial")
                    v[arm] = None
                    continue
                p = work / key
                check(sha(p / "result.json") == d["receipt"], "raw score")
                if not d["success"]:
                    a = read(p / "result.json")
                    stops[f"{i}-{key}"] = dict(
                        cause=a["failure_class"],
                        hold=a["hold_last200"],
                        release=a["window"][1],
                        recovered100_ms=a["recovered100_ms"],
                        progress=a["directed_progress_m"],
                    )
                v[arm] = {
                    q: d[q]
                    for q in (
                        "success",
                        "score",
                        "net_m",
                        "work_J",
                        "post_20ms_Ns",
                        "full_slip_m",
                        "post_single_N",
                        "worst_first4_Ns",
                        "worst_first10_Ns",
                        "tilt_rms_rad",
                        "tilt_peak_rad",
                        "work_per_m",
                        "post_work_J",
                    )
                }
                if arm == "parallel":
                    log = p / "p9-feedback.jsonl"
                    check(sha(log) == d["feedback"]["sha256"], "clock digest")
                    trace = [json.loads(line) for line in log.open()]
                    changed = [
                        r
                        for r in trace
                        if r["selected"] == 2 and r["applied"] and r["mapped"] != r["initial"]["mapped"]
                    ]
                    check(
                        all(
                            r["solution_audit"]
                            and r["mapped"] == r["correction"]["mapped"]
                            and r["received"]["available_tick"] <= r["tick"]
                            and 1 <= r["tick"] - r["received"]["tick"] <= 20
                            and r["elapsed_ns"] <= 20000000
                            for r in changed
                        ),
                        "uncertified write",
                    )
                    v["clocks"] = dict(
                        attempts=sum(r["correction"] is not None for r in trace),
                        within20=sum(
                            r["correction"] is not None and r["elapsed_ns"] <= 20000000 for r in trace
                        ),
                        changes=len(changed),
                        full20=sum(r["sense_to_port_ns"] <= 20000000 for r in changed),
                    )
                    v["prefix"] = z["pairs"][key + "-vs-blocked_return"]["at_first_actual_correction"]
            rows.append(v)
    results = {}
    for domain in ("all", "rigid", "soft"):
        sub = [x for x in rows if domain == "all" or x["medium"] == domain]
        counts = {arm: sum(bool(z[arm] and z[arm]["success"]) for z in sub) for arm in ARMS}
        met = {
            k: sum(d["clocks"][k] for d in sub if d["parallel"])
            for k in ("attempts", "within20", "changes", "full20")
        }
        for k, val in met.items():
            field = {"changes": "changed", "full20": "changed_full20"}.get(k, k)
            check(val == frozen[domain]["parallel"]["feedback"][field], "timing recount")
        pairs = {}
        for arm in ("blocked_return", "replan", "serial"):
            bins = []
            sign = []
            prefix = []
            outcomes = []
            for idx in range(0, len(sub), 2):
                group = sub[idx : idx + 2]
                dy = [(x[arm], x["parallel"]) for x in group]
                bins.append(dy)
                clean = [
                    d
                    for x, d in zip(group, dy)
                    if x.get("prefix") and x["prefix"]["equal_before"] and x["prefix"]["different_at"]
                ]
                if clean:
                    prefix.append(clean)
                sign.append(float(np.mean([b["score"] - a["score"] if a and b else 0.0 for a, b in dy])))
                outcomes.extend(
                    int(bool(b and b["success"])) - int(bool(a and a["success"])) for a, b in dy
                )
            means = np.random.default_rng(131218).choice(sign, (10000, len(sign))).mean(1)
            pairs[arm] = dict(
                common=delta(bins),
                gained=outcomes.count(1),
                lost=outcomes.count(-1),
                unconditional_delta=float(np.mean(sign)),
                parent_ci95=np.quantile(means, [0.025, 0.975]).tolist(),
                sign=[
                    sum(x > 1e-9 for x in sign),
                    sum(x < -1e-9 for x in sign),
                    sum(abs(x) <= 1e-9 for x in sign),
                ],
                matched_prefix_diagnostic=delta(prefix) if arm == "blocked_return" else None,
            )
        results[domain] = dict(
            success=counts,
            registered=len(sub),
            effect=met,
            comparisons=pairs,
            changed_cards=sum(z.get("clocks", {}).get("changes", 0) > 0 for z in sub),
            clocks=frozen[domain]["parallel"]["per_card_medians_ms"],
        )
    print(
        json.dumps(
            dict(
                closed=done["at"],
                registered=384,
                issued=sum(bool(x["parallel"]) * 4 for x in rows),
                results=results,
                exceptions=stops,
                files=files,
                cards=rows,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
