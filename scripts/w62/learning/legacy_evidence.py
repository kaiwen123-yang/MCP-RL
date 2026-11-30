"""Record the actual policy and controller target at the first observed historical event in each case."""
import hashlib
import json
from pathlib import Path

import numpy as np
from s1_w59_model_fields import NS
from s1_w59_learner_critic import atomic_json


def read(path):
    return json.loads(path.read_text())


def exposure(worker):
    config=worker.dest/"legacy-public-goal-registration.json"
    if not config.is_file():return
    registration=read(config)
    output=worker.dest/"legacy-public-goal-exposure.json"
    current=read(output) if output.is_file() else dict(evaluator=registration["evaluator"],observed={},scope="Actual first closed event. A target reading measures controller/task wiring; final twelve-target scoring remains independent.")
    changed=False
    for case in ("a","b"):
        for condition,cell in registration["goal_keys"].items():
            key=f"{case.upper()}/{condition}"
            if key in current["observed"]:continue
            files=[]
            for kind in ("short","recovered"):
                files.extend((worker.raw/"final-originals").glob(f"*-{case}-{kind}-{condition.lower()}/events.jsonl"))
            for file in sorted(files):
                with file.open("rb") as stream:
                    line=stream.readline()
                if not line.endswith(b"\n"):continue
                r=json.loads(line)
                expected=(.02*(np.asarray(cell)+.5)).astype(np.float32)
                actual=np.asarray(r["obs"][NS:NS+3],np.float32)
                ctl=r["response_context"]["target"]
                linked=read(worker.ledger/"final-evaluation"/file.parent.name.split("-v")[0].removeprefix("w62-e-final-")/(file.parent.name+"-resolved.json"))
                config_r=linked["r12_configuration"]
                scoring=config_r["w57"]["mechanism"]["world_key"]
                requested=config_r["w54_f"]["w62"]["target_world_key"]
                current["observed"][key]=dict(case=case.upper(),condition=condition,physical_attempt=file.parent.name,
                     closed_event=r["event_id"],start_s=r["start_s"],end_s=r["end_s"],observed_mode=r["mode"],
                     scored_key=scoring,configured_B0_world_key=requested,policy_target_and_valid=actual.tolist(),
                     controller_target_xy_m=ctl,declared_public_xy_m=(.02*(np.asarray(cell)+.5)).tolist(),
                     declared_goal_matches_complete_chain=bool(scoring==list(cell) and requested==list(cell) and actual[2]==1 and
                        np.array_equal(actual[:2],expected) and np.array_equal(np.asarray(ctl,np.float32),expected)),
                     exact_ledger_record_sha256=hashlib.sha256(line.rstrip(b"\n")).hexdigest())
                changed=True;break
    if changed:atomic_json(output,current)

