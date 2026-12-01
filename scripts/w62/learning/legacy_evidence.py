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
    if not changed and "completed_untrained_controls_by_interval" in results:return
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
    completed={}
    for gap in ("short","recovered"):
        rows=[]
        for case in ("A","B"):
            for entry in ("U1","U2"):
                key=f"{case}/{gap}/{entry}";g=results["conditions"].get(key,{})
                contrast=g.get("contrasts",{}).get("fixed-b0-s6201 minus zero-actor-s6201",{})
                if not contrast.get("exact_initial_condition_and_full_window"):continue
                ref=g["observed"]["zero-actor-s6201"];fixed=g["observed"]["fixed-b0-s6201"]
                rows.append(dict(case=case,entry=entry,zero_achieved=ref["targets_achieved"],fixed_achieved=fixed["targets_achieved"],
                    completed_routes=sum(int(bool(o["home_stable"]) and o["body_traversals"]==23) for o in (ref,fixed)),
                    completed_tasks=sum(o["stage_status"]=="passed" for o in (ref,fixed)),physical_steps=ref["physical_steps"]+fixed["physical_steps"]))
        if len(rows)==4:
            completed[gap]=dict(matched_case_entries=rows,full_windows=8,registered_targets_per_control=48,
                zero_achieved=sum(r["zero_achieved"] for r in rows),fixed_achieved=sum(r["fixed_achieved"] for r in rows),
                fixed_achieved_more_target_ids_in_case_entries=sum(r["fixed_achieved"]>r["zero_achieved"] for r in rows),
                completed_routes=sum(r["completed_routes"] for r in rows),all_twelve_and_route=sum(r["completed_tasks"] for r in rows),
                reused_physical_substeps=sum(r["physical_steps"] for r in rows),formal_training_used=0)
    results["completed_untrained_controls_by_interval"]=completed
    atomic_json(out,results)


def staged_controls(worker):
    """Compare outcomes on the newly earned native stage to the corresponding original single-mission record."""
    out=worker.dest/"original-staged-controls.json"
    report=read(out) if out.is_file() else dict(identity="w62-e-r12-original-continuous-v2",cases={},
        scope="Each row is one previously completed or newly completed control case. The original single-mission data stay under their own identity. E30 and E60 can be compared at the same physical task; E300 intentionally changes from one requested trip to the native five-trip mission.")
    changed=False
    def actual(path,small,issued):
        d=read(path);resolved=read(issued);start=resolved["startup"]
        v={key:d.get(key) for key in ("attempt","case_key","source_commit","mission","stage_status","reason","simulation_s","physical_samples",
             "completed_round_trips","first_completion_s","max_x_m","max_abs_torque_Nm")}
        q=read(small);legal=d["stage_progress"].get("legal_material_roundtrips") or {}
        v.update(actor_checkpoint=q["actor_sha256"],legal_roundtrips=legal.get("observed"),required_roundtrips=legal.get("required"),
                 material_passage=d["stage_progress"].get("material_traversal"),far_arrival_s=d["stage_progress"].get("far_arrival_s"),
                 final_stable_s=(d.get("hold") or {}).get("final_stable_s"),original_actor_credit=d["w62_frozen_actor"]["original_task_credit"],
                 summary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),resolved_sha256=hashlib.sha256(issued.read_bytes()).hexdigest(),
                 initial_qpos=start["initial_qpos"],initial_qvel=start["initial_qvel"],final_qpos=d["final_qpos"],final_qvel=d["final_qvel"])
        return v
    for small in sorted(worker.ledger.glob("final-evaluation/*-continuous-v2/*-physical.json")):
        name=small.name.removesuffix("-physical.json");r=read(small)
        if not r.get("physical_samples"):
            incomplete=report.setdefault("incomplete_prerequisites",{})
            if name not in incomplete:
                incomplete[name]=dict(status=r["stage_status"],return_code=r.get("rc"),reported_physical_samples=r.get("physical_samples"),
                                      receipt_sha256=hashlib.sha256(small.read_bytes()).hexdigest())
                changed=True
            continue
        key="/".join([r["head"],r["case"],r["stage"]])
        if key in report["cases"]:continue
        primary=small.with_name(name+".json");issued=small.with_name(name+"-resolved.json")
        if not primary.is_file() or not issued.is_file():continue
        new=actual(primary,small,issued)
        old_name=name.replace("-continuous-v2","");prior=small.parent.with_name(r["head"])
        old_file=prior/(old_name+".json")
        old=actual(old_file,prior/(old_name+"-physical.json"),prior/(old_name+"-resolved.json")) if old_file.is_file() else None
        pair=dict(corrected=new,previous=old)
        if old is not None:
            pair["matched_initial"]=(old["actor_checkpoint"]==new["actor_checkpoint"] and old["initial_qpos"]==new["initial_qpos"] and old["initial_qvel"]==new["initial_qvel"])
            if old["mission"]==new["mission"] and pair["matched_initial"]:
                pair["same_issued_mission"]=dict(max_absolute_final_qpos_difference=float(np.max(np.abs(np.asarray(new["final_qpos"])-old["final_qpos"]))),
                    max_absolute_final_qvel_difference=float(np.max(np.abs(np.asarray(new["final_qvel"])-old["final_qvel"]))),
                    identical_scored_material_passage=old["material_passage"]==new["material_passage"],
                    identical_far_arrival_s=old["far_arrival_s"]==new["far_arrival_s"],identical_actor_credit=old["original_actor_credit"]==new["original_actor_credit"])
        report["cases"][key]=pair;changed=True
    if changed:atomic_json(out,report)
