"""Freeze observed curve returns, terminal-value calibration and mode authority before raw retirement."""
import json

import numpy as np
from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import SPEC


def record_curve(worker,compact,raw,receipt):
    from w62.learning.curve_references import input_record
    input_record(worker,raw)
    r=json.loads(compact.read_text());run=json.loads((raw/"result.json").read_text())
    path=worker.dest/"curve-metrics"/compact.parent.name/compact.name
    rows=[json.loads(s) for s in (raw/"events.jsonl").read_text().splitlines()] if (raw/"events.jsonl").exists() else []
    swings=json.loads((raw/"swing.json").read_text()) if (raw/"swing.json").is_file() else []
    terminal=bool(rows and rows[-1]["terminated"])
    calibration=dict(natural_terminal_observed=terminal,observed_events=len(rows),terminal_return_target_count=0)
    if terminal:
        g=0.;targets=[]
        for row in reversed(rows):
            g=row["reward"]+SPEC["discount_per_0_5s"]**(row["dt_s"]/.5)*g
            targets.append(g)
        y=np.array(targets[::-1]);prediction=np.array([row["value"] for row in rows])
        calibration.update(terminal_return_target_count=len(y),realized_start_return=float(y[0]),
            critic_at_start=float(prediction[0]),critic_bias=float(np.mean(prediction-y)),
            critic_rmse=float(np.sqrt(np.mean((prediction-y)**2))),constant_zero_rmse=float(np.sqrt(np.mean(y**2))),
            terminal_kind=rows[-1]["end_kind"],unit="Discounted remaining original event reward at measured physical event times, nested within this single complete trajectory.")
    atomic_json(path,dict(id=compact.stem,method=r["method"],seed=r["seed"],case=r["case"],version=r["version"],used_training_events=0,
        deterministic_trajectory_s=run["physical_s"],physical_steps=run["physical_steps"],task_progress=run["progress"],
        task_success=run["complete"],terminal_kind=run["terminal_kind"],observed_events=len(rows),
        original_event_return=sum(row["reward"] for row in rows) if rows else None,critic_calibration=calibration,
        issued_modes=[sum(event["mode"]==m for event in rows) for m in (0,1,2)],
        actual_swings=len(swings),actual_guided_swings=sum(bool(item["guided"]) for item in swings),
        absolute_mechanical_work_J=run["absolute_mechanical_work_J"],checkpoint_sha256=r["actor_sha256"],release_receipt_sha256=file_digest(receipt)))
    return path

