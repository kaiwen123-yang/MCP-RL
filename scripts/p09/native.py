"""One P09 native simulation parent under one W61 lease. No GPU or launcher."""

from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

from p04.native_review import check, sha

from .native_measure import learning, pair_branch, read_branch
from .native_plan import CARDS, CHOICES, REF, config


def run(out: Path, parent: int, phase: str) -> dict:
    """Run a frozen set of branches. The central runner owns result.json."""
    from p02x.resident import ROOT, head, put
    from p04 import xdr_world as x
    from p04.closed_audit import native

    spec = config(parent, phase)
    rev = head()
    check(
        out == ROOT / "work/p04" / spec["job"]
        and out.is_dir()
        and out.resolve() == out
        and ROOT.name == "MCP-RL-p04-" + rev[:12]
        and os.environ.get("W61_SLOTS")
        and os.getenv("CUDA_VISIBLE_DEVICES") == ""
        and os.getenv("CODEX_HOOK") == "0"
        and (out.parent / (out.name + ".issued")).read_text().strip() == rev,
        "CPU-only frozen W61 identity",
    )
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    put(out / "assignment.json", spec)
    panel = {
        "parent": parent,
        "phase": phase,
        "planned": spec["planned"],
        "rows": {},
        "pairs": {},
        "errors": {},
        "exposure": dict(spec["domain"], profile=spec["profile"]),
    }
    rows = panel["rows"]
    learn_path = out / "learning.json"
    doc = {"status": "technical_error"}
    blocked = True

    def plain(v):
        return json.loads(json.dumps(v, allow_nan=False, default=native))

    try:
        x.load_modules()
        x.torch.set_num_threads(1)
        check(not x.torch.cuda.is_available(), "GPU must stay invisible to native jobs")
        from p04.closed_policy import load_actor
        from p06j.strict import REJECT

        from .native_control import Native
        from .native_policy import configure

        # For post hoc B0 replay only. No COW child mutates this network.
        actor = load_actor()

        def verify(status, folder, arm, card, row):
            key = card + "-" + arm
            if row["stop"] and row["stop"] not in x.KNOWN | {REJECT}:
                return "unknown_stop"
            if row.get("hold_violation") or row.get("unbound_lift_ticks"):
                return "authorization_error"
            if row["completed"] and not (row["hard_verified"] and row["port_verified"]):
                return "command_error"
            if card == "hidden_hold":
                common = x.same_estimator(folder, arm)
                status["checks"][arm] = common
                if common["matched"] is False:
                    return "early_release_leak"
            try:
                rows[key] = plain(read_branch(folder / key, row, actor))
                if arm != REF:
                    panel["pairs"][key] = plain(pair_branch(folder, card, REF, arm, rows))
                if arm in CHOICES and CHOICES[arm]["wait_ms"] and arm != "fresh_base":
                    # Also verify the physical histories up to the matured hold.
                    ref = "fresh_" + arm.split("_")[1] if CHOICES[arm]["stale"] else "fresh_base"
                    panel["pairs"][key + "-maturity"] = plain(
                        pair_branch(folder, card, ref, arm, rows, True)
                    )
                if arm == "joint_wbc":
                    panel["pairs"][key + "-vs-joint"] = plain(
                        pair_branch(folder, card, "joint", arm, rows)
                    )
            except Exception:  # noqa: BLE001 - retain the raw branch and its failed audit
                # Keep later registered siblings and record the error block.
                panel["errors"][key] = traceback.format_exc()
                print(panel["errors"][key], flush=True)
            put(folder / "native.json", panel)

        doc = x.p.execute(
            spec,
            out,
            control=Native,
            setup=x.dr.build,
            select=x.select,
            configure=configure,
            verify=verify,
        )
        no_entry = doc["status"] in ("no_source", "no_decision") and doc.get("reason") in x.KNOWN | {
            "no registered entry"
        }
        complete = (
            doc["status"] == "complete"
            and len(rows) == spec["planned"]
            and len(doc["rows"]) == spec["planned"]
            and not panel["errors"]
        )
        if doc["status"] == "complete" and not complete:
            doc["status"] = "scoring_error"
        if no_entry or complete:
            put(learn_path, plain(learning(parent, phase, rows)))
            blocked = False
    except Exception:  # noqa: BLE001 - seal a blocked technical receipt on worker failure
        error = traceback.format_exc()
        print(error, flush=True)
        doc.update(status="technical_error", error=error)

    actual = [
        c + "-" + a
        for c in CARDS
        for a in spec["arms"]
        if (out / (c + "-" + a) / "result.json").is_file()
    ]
    replicas = sum(key.endswith("-twin") for key in actual)
    panel.update(
        status=doc["status"],
        reason=doc.get("reason"),
        error=doc.get("error"),
        blocked=blocked,
        physical=len(actual),
        replicas=replicas,
    )
    put(out / "native.json", plain(panel))
    return plain(
        {
            "status": doc["status"],
            "blocked": blocked,
            "reason": doc.get("reason"),
            "error": doc.get("error"),
            "parent": parent,
            "phase": phase,
            "positions": spec["planned"],
            "physical": len(actual),
            "replicas": replicas,
            "unissued": spec["planned"] - len(actual),
            "scientific_positions": spec["planned"] - 2,
            "scientific_pass": sum(bool(rows[k]["success"]) for k in rows if not k.endswith("-twin")),
            "branch_steps": doc.get("branch_steps"),
            "common_plant_steps": doc.get("common_plant_steps"),
            "score_errors": list(panel["errors"]),
            "cpu": sorted(os.sched_getaffinity(0)),
            "gpu": 0,
            "learning_sha256": sha(learn_path) if learn_path.is_file() else None,
            "native_sha256": sha(out / "native.json"),
            "assignment_sha256": sha(out / "assignment.json"),
        }
    )
