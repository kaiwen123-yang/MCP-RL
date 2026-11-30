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



def matched_windows(worker):
    """Compare achieved target IDs only within the exact same old route, entry, material and initial robot."""
    out=worker.dest/"legacy-matched-windows.json"
    results=read(out) if out.is_file() else dict(
        registered_learned_windows=120,registered_additional_untrained_windows=16,
        physical_unit="one complete 168 or 288 second run per head and specified case/entry; 12 target traversals are nested within it",
        pairing="Match exactly resolved model XML, simulation clock, initial qpos/qvel/control, material parameters, external entry and goal and speed checkpoint/normalizer.",
        contrasts="Candidate minus reference at fixed case, historical gap and entry. No training events or extra physical queries are added here.",
        conditions={})
    changed=False
    for path in sorted(worker.ledger.glob("final-evaluation/*/*-physical.json")):
        attempt=path.name.removesuffix("-physical.json")
        if not any("-"+gap+"-u" in attempt for gap in ("short","recovered")):continue
        r=read(path)
        if r.get("stage") not in ("short","recovered"):continue
        key="/".join([r["case"],r["stage"],r["condition"]])
        group=results["conditions"].setdefault(key,dict(observed={},contrasts={}))
        head=r["head"]
        if head in group["observed"]:continue
        whole=path.with_name(attempt+".json");config=path.with_name(attempt+"-resolved.json")
        m=r.get("mechanism") or {}
        elapsed=r.get("physical_s") or 0.
        full=elapsed>=(168. if r["stage"]=="short" else 288.)-.00021 and r["stage_status"]!="technical_interruption"
        record=dict(attempt=attempt,head=head,stage_status=r['stage_status'],clock_s=elapsed,physical_steps=r.get("physical_samples"),
            full=full,body_traversals=m.get("body_traversals"),home_stable=m.get("home_stable"),targets_requested=m.get("requested"),
            targets_achieved=m.get("achieved"),public_world_key=r.get("public_target_world_key"),matched_source_target_ids=[],
            score_by_id={},prefix_fingerprint=None,receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if whole.is_file() and config.is_file():
            native,issued=read(whole),read(config);identity=native['case_identity']
            start=issued['startup']
            selectors={k:identity[k] for k in ("initial_material","material_source_parameters","seed","initial_state","checkpoint_sha256","normalizer_sha256")}
            selectors.update(initial_robot={k:start[k] for k in ("initial_qpos","initial_qvel","home_ctrl","state_time_s") if k in start},
                model_xml=issued['model']['xml_sha256'],physics_dt_s=issued['physics_dt_s'],
                issued_scenario=issued['r12_configuration']['w59']['w62_final']['condition'])
            record['prefix_fingerprint']=hashlib.sha256(json.dumps(selectors,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            record["raw_native_summary_sha256"]=hashlib.sha256(whole.read_bytes()).hexdigest()
        for t in m.get("targets",[]):
            cls="achieved" if t["achieved"] else "pair_without_match" if t["source_target_pairs"] else "source_only" if t["source_loads"] else "no_source"
            record["score_by_id"][t["id"]]=cls
            if t["achieved"]:record["matched_source_target_ids"].append(t["id"])
        group["observed"][head]=record;changed=True
    if not changed:return
    for g in results["conditions"].values():
        obs=g["observed"]
        for reference in ("zero-actor-s6201","fixed-b0-s6201"):
            baseline=obs.get(reference)
            if baseline is None:continue
            for head,r in obs.items():
                if head==reference or (head=="zero-actor-s6201" and reference=="fixed-b0-s6201"):continue
                match=(baseline["prefix_fingerprint"] is not None and baseline["prefix_fingerprint"]==r["prefix_fingerprint"] and
                       baseline["full"] and r["full"] and baseline["targets_requested"]==r["targets_requested"]==12 and
                       r["score_by_id"].keys()==baseline["score_by_id"].keys())
                cost=dict(reference=reference,comparison=head,exact_initial_condition_and_full_window=bool(match))
                if match:
                    left=set(baseline["matched_source_target_ids"]);right=set(r["matched_source_target_ids"])
                    cost.update(reference_achieved=len(left),comparison_achieved=len(right),absolute_change=len(right)-len(left),
                        achieved_in_both=sorted(left & right),gained=sorted(right-left),lost=sorted(left-right),
                        in_neither=sorted(r["score_by_id"].keys()-left-right))
                g['contrasts'][head+' minus '+reference]=cost
    atomic_json(out,results)
