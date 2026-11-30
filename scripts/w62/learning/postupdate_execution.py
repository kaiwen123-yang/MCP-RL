"""Read out the first independently collected physical rollouts after the matched E-nominal / E-exec updates."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,SPEC,STUDY


def record(raw,ledger,head,case):
    folder=raw/head/("train-001-"+case)
    attempt=next(p.parent for p in folder.glob("*-ep000/result.json"))
    files={k:attempt/k for k in ("identity.json","result.json","events.jsonl","exchange.npz","trajectory.npz","swing.json")}
    identity=json.loads(files["identity.json"].read_bytes())
    episode=json.loads(files["result.json"].read_bytes())
    events=[json.loads(line) for line in files["events.jsonl"].read_bytes().splitlines()]
    with np.load(files["exchange.npz"]) as stream:
        exchange=stream["data"]
    with np.load(files["trajectory.npz"]) as stream:
        control=stream["control"]
    update=ledger/head/"train-000.json"
    return dict(head=head,clock=exchange[:,0],exchange=exchange,control=control,events=events,
                provenance=dict(attempt=attempt.name,physics_s=episode["physical_s"],native_steps=episode["physical_steps"],
                    first_batch_update_sha256=file_digest(update),checkpoint_sha256=file_digest(raw/head/"policy-001.pt"),
                    actor_sha256=episode["actor_sha"],episode_end=episode["terminal_kind"],paths={k:dict(path=str(v),sha256=file_digest(v)) for k,v in files.items()}),
                exogenous={k:identity[k] for k in ("baseline_contract_sha","plant_xml_sha","w44_sha","normalizer","case","physical_dt","feedback_dt")})


def matched(left,right):
    a,b=left["events"][0],right["events"][0]
    start=a["start_s"]
    ex,ey=left["exchange"],right["exchange"]
    cx,cy=left["control"],right["control"]
    ix=int(np.argmin(np.abs(ex[:,0].astype(float)-start)));iy=int(np.argmin(np.abs(ey[:,0].astype(float)-b["start_s"])))
    jx=int(np.argmin(np.abs(cx[:,0].astype(float)-start)));jy=int(np.argmin(np.abs(cy[:,0].astype(float)-b["start_s"])))
    obsa=np.asarray(a["obs"],np.float32);obsb=np.asarray(b["obs"],np.float32)
    row=dict(reference=left["provenance"],comparison=right["provenance"],
        equal_external_identity=left["exogenous"]==right["exogenous"],byte_identical_observation=np.array_equal(obsa,obsb),
        observation_sha256=hashlib.sha256(obsa.tobytes()).hexdigest(),same_closed_event_start=abs(start-b["start_s"])<1e-9,
        same_exploration_rng_bytes=a["rng_state_sha256"]==b["rng_state_sha256"],rng_state_sha256=a["rng_state_sha256"],
        identical_preissue_control_trace=np.array_equal(cx[:jx],cy[:jy]),identical_preissue_exchange_trace=np.array_equal(ex[:ix],ey[:iy]),
        first_issue_s=start,first_event_ids=[a["event_id"],b["event_id"]],next_decision_s=[a["end_s"],b["end_s"]],
        first_modes=[a["mode"],b["mode"]],first_probabilities=[np.exp(q["oldlog"]).tolist() for q in (a,b)],
        first_issued_native_units=[a["issued_action"],b["issued_action"]],
        issued_action_difference_exec_minus_nominal=(np.asarray(b["issued_action"])-a["issued_action"]).tolist(),
        native_action_units=["m","m","m","s"],response_at_s=[],earliest_executed_difference={})
    row["comparable_first_policy_issue"]=all(row[key] for key in ("equal_external_identity","byte_identical_observation","same_closed_event_start",
        "same_exploration_rng_bytes","identical_preissue_control_trace","identical_preissue_exchange_trace"))
    if not row["comparable_first_policy_issue"]:return row
    n=min(len(ex),len(ey))
    if not np.array_equal(ex[:n,0],ey[:n,0]):raise ValueError("Fine control clocks differ in matched observations")
    fields={"planned_force_N":slice(6,18),"constrained_allocation_N":slice(18,30),"solved_WBC_force_N":slice(30,42),
            "mapped_motor_position_rad":slice(42,54),"measured_contact_force_N":slice(54,66)}
    for name,slice_ in fields.items():
        delta=np.linalg.norm(ex[:n,slice_]-ey[:n,slice_],axis=1)
        idx=np.flatnonzero(delta[ix:]>0)+ix
        i=int(idx[0]) if len(idx) else None
        row["earliest_executed_difference"][name]=dict(elapsed_s=float(ex[i,0]-start),norm=float(delta[i])) if i is not None else None
    for offset in SPEC["geometry"]["sample_offsets_s"]:
        i=int(np.argmin(abs(ex[:n,0]-start-offset)))
        row["response_at_s"].append(dict(requested_offset_s=offset,actual_control_time_s=float(ex[i,0]),
            before_either_next_issue=bool(ex[i,0]<min(a["end_s"],b["end_s"])-1e-9),
            difference_norms={label:float(np.linalg.norm(ex[i,s]-ey[i,s])) for label,s in fields.items()}))
    return row


def main(revision):
    r=Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning")/STUDY
    snapshot=ROOT/"work/w62/snapshots"/revision;led=snapshot/r;raw=snapshot/"work/w62/learning"/STUDY
    output=ROOT/r/"runs"/revision/"post-first-update-execution.json"
    pairs={};episode_steps=0;stored_events=0
    for seed in SPEC["learning_seeds"]:
        for case in SPEC["scenarios"]:
            a,b=[record(raw,led,m+"-s"+str(seed),case) for m in ("e-nominal","e-exec")]
            item=matched(a,b);pairs[f"{seed}/{case}"]=item
            stored_events+=len(a["events"])+len(b["events"])
            episode_steps+=a["provenance"]["native_steps"]+b["provenance"]["native_steps"]
    comparable=[r for r in pairs.values() if r["comparable_first_policy_issue"]]
    transfer=[r for r in comparable if r["first_modes"][0]==r["first_modes"][1] and r["first_modes"][0] in (0,2)]
    seen100=[v for r in transfer for v in r["response_at_s"] if v["requested_offset_s"]==.1 and v["before_either_next_issue"]]
    def span(items):return [min(items),max(items)] if items else None
    summary=dict(matched_physical_prefixes=len(comparable),equal_sampled_first_modes=sum(r['first_modes'][0]==r['first_modes'][1] for r in comparable),
        changed_first_SI_action=sum(any(v!=0 for v in r['issued_action_difference_exec_minus_nominal']) for r in comparable),
        comparable_transfer_first_actions=len(transfer),within_sole_first_transfer_at_100ms=len(seen100),
        sole_first_transfer_100ms_WBC_force_delta_range_N=span([r['difference_norms']['solved_WBC_force_N'] for r in seen100]),
        sole_first_transfer_100ms_measured_force_delta_range_N=span([r['difference_norms']['measured_contact_force_N'] for r in seen100]),
        sole_first_transfer_100ms_motor_position_delta_range_rad=span([r['difference_norms']['mapped_motor_position_rad'] for r in seen100]),
        all_350ms_includes_later_decisions=all(not r['response_at_s'][-1]['before_either_next_issue'] for r in comparable))
    payload=dict(methods=["E-nominal","E-exec"],freeze_version=1,used_before_rollout_per_head=256,summary=summary,
      scope="First existing on-policy rollout after the first matched update, all 3 registered random seeds x both original training cases. Compare the first issue after an identical physical prefix. Later controls are the actual rollouts; offsets after another new action include its effects. These are training conditions. Physical norms are Euclidean over the 12 channels; measured contact forces are taken before applying the command at that tick.",
      extra_training_used=0,new_physics=0,already_acquired_physical_steps=episode_steps,
      already_closed_events_in_source_trajectories=stored_events,pairs=pairs)
    atomic_json(output,payload)
    return payload


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("revision")
    out=main(parser.parse_args().revision)
    for key,r in out["pairs"].items():
        print(key,r["comparable_first_policy_issue"],r["first_modes"],r["issued_action_difference_exec_minus_nominal"],r["response_at_s"][-1] if r["response_at_s"] else None)



def publish_prefixes(worker):
    """Freeze and publish the exact common prefixes, observed actions and 5 kHz responses used in the six comparisons."""
    analysis=worker.dest/"post-first-update-execution.json"
    evidence=worker.dest/"delivery"/f"w62-E-{worker.revision}-post-first-update-execution.json"
    if not analysis.is_file() or (evidence.is_file() and json.loads(evidence.read_bytes())["status"]=="verified"):return
    table=json.loads(analysis.read_bytes());bundle=worker.raw/"post-first-update-native-clips"
    for key,row in table["pairs"].items():
        if not row["comparable_first_policy_issue"]:continue
        target=bundle/key;target.mkdir(parents=True,exist_ok=True)
        t0=row["first_issue_s"];stop=t0+max(SPEC["geometry"]["sample_offsets_s"])
        for method,origin in (("nominal",row["reference"]),("execution",row["comparison"])):
            metadata=target/(method+"-source.json")
            if metadata.is_file():continue
            clean={}
            for label,name,member in (("exchange","exchange.npz","data"),("control","trajectory.npz","control")):
                source=origin["paths"][name];p=Path(source["path"])
                if file_digest(p)!=source["sha256"]:raise ValueError("The matched source trajectory changed")
                with np.load(p) as f:
                    a=f[member];fields=f["fields"]
                    start=int(np.argmin(abs(a[:,0].astype(float)-t0)))
                    end=int(np.argmin(abs(a[:,0].astype(float)-stop)))+1
                    clean[label]=a[start:end].copy()
                    clean[label+"_fields"]=fields
                    if method=="nominal":
                        np.savez_compressed(target/("both-before-first-issue-"+label+".npz"),data=a[:start],fields=fields)
            ep=Path(origin["paths"]["events.jsonl"]["path"])
            with ep.open("rb") as stream:
                first=stream.readline()
            (target/(method+"-first-event.json")).write_bytes(first)
            physics=[];chunks=[]
            for path in sorted((ep.parent/"substeps").glob("*.npz")):
                with np.load(path) as f:
                    a=f["data"];begin=float(a[0,0]);end=float(a[-1,1])
                    if end<t0:continue
                    if begin>stop:break
                    selection=(a[:,0].astype(float)>=t0-.00005)&(a[:,1].astype(float)<=stop+.00005)
                    if not np.any(selection):continue
                    physics.append(a[selection]);chunks.append(dict(path=str(path),sha256=file_digest(path),kept_steps=int(selection.sum())))
                    clean["physics_fields"]=f["fields"]
            clean["physics_5kHz"]=np.concatenate(physics)
            clip=target/(method+"-after-first-issue.npz")
            np.savez_compressed(clip,**clean)
            atomic_json(metadata,dict(source=origin,parent_5kHz_chunks=chunks,first_event_sha256=hashlib.sha256(first).hexdigest(),
                clip=str(clip.name),clip_sha256=file_digest(clip),observed_native_5kHz_steps=len(clean["physics_5kHz"]),
                first_requested_s=t0,last_requested_s=stop))
    worker.publish("post-first-update-execution",[("analysis.json",analysis),("native_clips",bundle),
        ("frozen_initial_updates.json",worker.dest/"first-real-update-matrix.json")])
