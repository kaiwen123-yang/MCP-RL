"""Compare deterministic learned curves to the cold controls only within the same observed task start."""
import hashlib
import json
from pathlib import Path

import numpy as np
from s1_w59_learner_critic import atomic_json
from w62.learning.policy import SPEC


def initial_signature(identity,first):
    q={k:identity[k] for k in ("case","baseline_contract_sha","plant_xml_sha","w44_sha","normalizer","physical_dt","feedback_dt")}
    q.update(curve_initial_yaw_and_velocity=SPEC["curve_evaluation"][identity["case"]],
             observed_policy_input_sha256=hashlib.sha256(np.asarray(first["obs"],np.float32).tobytes()).hexdigest(),
             first_issue_s=first["start_s"])
    return dict(exogenous_and_initial_observed=q,matching_sha256=hashlib.sha256(json.dumps(q,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        actually_selected_mode=first["mode"],first_SI_action=first["issued_action"],actor_sha256=first["actor_sha"])


def input_record(worker,run):
    target=worker.dest/"curve-beginnings"/(run.name+".json")
    if target.is_file():return
    origin=run/"identity.json";events=run/"events.jsonl"
    if not origin.is_file() or not events.is_file():return
    with events.open("rb") as stream:first=stream.readline()
    if not first.endswith(b"\n"):return
    r=initial_signature(json.loads(origin.read_bytes()),json.loads(first))
    r.update(first_event_record_sha256=hashlib.sha256(first.rstrip(b"\n")).hexdigest(),source_access="D57 native event stream")
    atomic_json(target,r)


def compare(worker):
    if not (worker.dest/"curve-untrained-reference-registration.json").is_file():return
    for run in (worker.raw/"curve-originals").glob("w62-e-curve-*"):
        if run.is_dir():input_record(worker,run)
    dest=worker.dest/"curve-matched-controls.json"
    current=json.loads(dest.read_bytes()) if dest.is_file() else dict(
        scope="One deterministic physical window per head, checkpoint and case. Pair by the same plant, frozen lower speed policy and normalizer, curve entry and first 217-component observed decision state. Per-case return and completion retain their single physical trial denominator. Total mechanical work is descriptive and is not a common-distance or common-time energetic benefit estimate.",
        comparisons={})
    metrics=worker.dest/"curve-metrics"
    for p in metrics.glob("*/*.json"):
        measured=json.loads(p.read_bytes())
        if measured["version"]==0:continue
        first=worker.dest/"curve-beginnings"/(p.stem+".json")
        if not first.is_file():continue
        case=measured["case"];key=p.stem;obs=json.loads(first.read_bytes())
        pairs=current["comparisons"].get(key,dict(head=p.parent.name,case=case,used=measured["version"]*256,vs={}))
        for ref in ("zero-actor-s6201","fixed-b0-s6201"):
            if ref in pairs["vs"]:continue
            label=f"w62-e-curve-{ref}-v000-{case}";path=metrics/ref/(label+".json")
            initial=worker.dest/"curve-beginnings"/(label+".json")
            if not initial.is_file() or not path.is_file():continue
            same=obs["matching_sha256"]==json.loads(initial.read_bytes())["matching_sha256"]
            base=json.loads(path.read_bytes())
            fields=("terminal_kind","task_success","deterministic_trajectory_s","original_event_return","issued_modes","actual_guided_swings",
                    "actual_swings","absolute_mechanical_work_J","physical_steps")
            out=dict(matched_task_and_observation=bool(same),learned_signature=obs["matching_sha256"],
                     reference_signature=json.loads(initial.read_bytes())["matching_sha256"],
                     learned={k:measured[k] for k in fields},reference={k:base[k] for k in fields},
                     learned_evidence=str(p.relative_to(worker.dest)),reference_evidence=str(path.relative_to(worker.dest)))
            if same and all(m["original_event_return"] is not None for m in (measured,base)):
                out["learned_minus_reference_original_event_return"]=measured["original_event_return"]-base["original_event_return"]
                out["learned_minus_reference_completed_route"]=int(bool(measured["task_success"]))-int(bool(base["task_success"]))
                if measured["task_success"] and base["task_success"]:
                    out["learned_minus_reference_time_to_complete_s"]=measured["deterministic_trajectory_s"]-base["deterministic_trajectory_s"]
            pairs["vs"][ref]=out
        if pairs["vs"]:current["comparisons"][key]=pairs
    if current["comparisons"] and (not dest.is_file() or json.loads(dest.read_bytes())!=current):atomic_json(dest,current)



def restore_initial(verified_receipt,destination):
    """Read only the original small event and identity ZIP members from a verified retired D57 curve."""
    import zipfile
    from w62.learning.restore_legacy_video_events import release_file
    delivery=json.loads(verified_receipt.read_bytes());needed={"episode/events.jsonl","episode/identity.json"};found={};parts=[]
    for asset in delivery["assets"]:
        if not asset["name"].endswith(".zip"):continue
        remote=release_file(asset)
        with zipfile.ZipFile(remote) as archive:
            for n in needed.intersection(archive.namelist()):
                found[n]=archive.read(n)
        parts.append(dict(id=asset["asset_id"],name=asset["name"],size=asset["size"],digest=asset["digest"],
                          url=asset["url"],bytes_read=remote.retrieved))
        if found.keys()==needed:break
    if found.keys()!=needed:raise ValueError("Native curve Release is missing its identity or event ledger")
    first=found["episode/events.jsonl"].splitlines()[0]
    summary=initial_signature(json.loads(found["episode/identity.json"]),json.loads(first))
    summary.update(first_event_record_sha256=hashlib.sha256(first).hexdigest(),source_access="D57 verified selected GitHub ZIP members",
        source_files={k:hashlib.sha256(v).hexdigest() for k,v in found.items()},release_ranges=parts)
    atomic_json(destination,summary)
    return summary
