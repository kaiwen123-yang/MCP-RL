"""Retrospective clock reconstruction from completed P10 DEV jobs, without executing control."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from p09.wbc import available, available_tick, winner

from .mpc_sparse import check


def events(raw, summary):
    check(hashlib.sha256(raw).hexdigest() == summary["sha256"], "feedback digest")
    rows = [json.loads(s) for s in raw.splitlines()]
    check(
        len(rows) == summary["eligible"] and summary["variant"] == "two_delayed",
        "wrong branch",
    )
    count = Counter()
    clock = []
    history = []
    for e in rows:
        k = e["tick"]
        signal = e.get("outgoing")
        if signal:
            check(
                signal["tick"] == k
                and signal["available_tick"] == available_tick(k, e["sense_to_port_ns"])
                and signal["lift"] == e["lift"]
                and signal["pair"] == e["pair"]
                and signal["delta_N"] == e["initial"]["feedback"]["delta_N"],
                "outgoing clock or source",
            )
            if signal["available_tick"] - k > 20:
                count["late_from_sensor"] += 1
            elif any(
                signal["available_tick"] <= q["tick"] <= k + 20
                and q["pair"] == e["pair"]
                and q["lift"] == e["lift"]
                and q["initial"]["ok"]
                for q in rows
            ):
                count["in_time_with_matching_request"] += 1
            else:
                count["in_time_no_matching_request"] += 1
        received = (
            available(history, k, e["pair"], e["lift"]) if e["initial"]["ok"] else None
        )
        check(e["received"] == received, "causal return")
        if signal:
            history.append(signal)
        elapsed = e["elapsed_ns"]
        over = elapsed > 20_000_000
        correction = e.get("correction") or {}
        best = winner(e["initial"], correction)
        check(
            e["selected"] == (0 if over else best)
            and over == (e["reason"] == "increment_over_20ms"),
            "decision",
        )
        if received is None:
            continue
        clock.append(elapsed / 1e6)
        count["received"] += 1
        count["applied_correction"] += int(e["selected"] == 2 and e["applied"])
        count["retained_original"] += int(e["selected"] == 0)
        count["retained_preview"] += int(e["selected"] == 1)
        count["late_increment"] += int(over)
        if correction.get("ok"):
            count["valid_preview"] += 1
            count["lower_cost"] += int(best == 2)
            count["lower_cost_but_expired"] += int(best == 2 and over)
    check(
        count["applied_correction"] == summary["corrected"]
        and count["received"] == summary["return_available"],
        "receipt",
    )
    span = {"n": len(clock), "min": min(clock), "max": max(clock)} if clock else None
    return {**count, "increment_when_received_ms": span}


def audit(fetch):
    result = json.loads(fetch("result.json"))
    raw = fetch("control.json")
    check(
        result["status"] == "complete"
        and hashlib.sha256(raw).hexdigest() == result["control_sha256"],
        "control digest",
    )
    table = json.loads(raw)
    check(
        table["phase"] == "dev" and len(table["rows"]) == 14 and not table["errors"],
        "complete DEV case required",
    )
    keys = [
        f"{card}-{mode}"
        for card in ("short_brake", "hidden_hold")
        for mode in ("two_delayed", "fast_delayed")
    ]
    return {
        key: events(fetch(key + "/p9-feedback.jsonl"), table["rows"][key]["feedback"])
        for key in keys
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(
        json.dumps(
            audit(lambda name: (root / name).read_bytes()), indent=2, allow_nan=False
        )
    )
