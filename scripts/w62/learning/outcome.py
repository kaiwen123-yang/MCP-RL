"""Close the registered E denominators from actual trained heads, physical evaluations and verified artifacts."""
from collections import Counter
from pathlib import Path
import json

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import SPEC
from w62.learning.sealed_rollouts import archive_label


def read(path):
    return json.loads(path.read_text())


def native_name(head,version,case,stage,condition):
    return f"w62-e-final-{head}-v{version:03d}-{case.lower()}-{stage.lower()}-{condition.lower()}"


def target_funnel(record):
    m=record.get("mechanism") or {}
    counts=Counter()
    for t in m.get("targets",[]):
        if t.get("achieved"):key="achieved"
        elif t.get("source_target_pairs",0):key="pair_without_match"
        elif t.get("source_loads",0):key="source_without_pair"
        else:key="no_source"
        counts[key]+=1
    return dict(counts)


def study_outcome(worker):
    lifecycle=worker.ledger/"training-lifecycle.json"
    if not lifecycle.is_file():return False
    pending=[];releases=set()
    def evidence(label):
        releases.add(label)
    def native(head,version,case,stage,condition):
        name=native_name(head,version,case,stage,condition)
        path=worker.ledger/"final-evaluation"/head/(name+"-physical.json")
        if not path.exists():
            pending.append("physics/"+name);return None
        rec=read(path)
        if rec.get("raw") and (rec.get("physical_samples") or Path(rec["raw"]).is_dir()):
            evidence(name)
        return rec
    def original(head,v,previous=False):
        identity=head
        if not previous and head in ("zero-actor-s6201","fixed-b0-s6201"):
            identity+= "-continuous-v2"
        result={}
        for case in ("A","B"):
            levels=[];allowed=True
            for stage in ("E30","E60","E300","E600"):
                if not allowed:
                    levels.append(dict(stage=stage,status="preceding_stage_unavailable"));continue
                motion=native(identity,v,case,stage,"nominal")
                if motion is None:
                    levels.append(dict(stage=stage,status="pending"));allowed=False;continue
                state=motion["stage_status"]
                levels.append(dict(stage=stage,status=state,physical_s=motion.get("physical_s"),reason=motion.get("reason"),
                                   case_key=motion.get("case_key"),evaluator=motion.get("evaluator_identity"),
                                   mission=motion.get("issued_mission"),required_roundtrips=motion.get("required_roundtrips"),
                                   completed_roundtrips=motion.get("completed_roundtrips"),legal_material_route=motion.get("legal_roundtrips"),
                                   first_completion_s=motion.get("first_completion_s"),final_hold_s=motion.get("final_hold_s")))
                allowed=state=="passed"
            result[case]=levels
        return result
    def new_protocol(head):
        info={}
        for case in ("A","B"):
            found=list(worker.ledger.glob(f"reachable-evaluation/*/{head}/{case}.json"))
            if not found:
                pending.append("reachable/"+head+"/"+case);continue
            for path in found:
                r=read(path);namespace=path.parents[1].name
                label=f"history-{namespace}-{head}-{case}"
                if (Path(r["raw"])/"support").is_dir() or r.get("support_physical_steps",0):
                    evidence(label+"-support")
                for arm,val in r.get("arms",{}).items():
                    if (Path(r["raw"])/arm).is_dir() or val.get("query_steps",0):
                        evidence(label+"-"+arm)
                info[case]=dict(protocol=r.get("protocol_id"),status=r.get("status",r.get("reason")),specimen=r.get("specimen"),
                        arms={a:{k:v.get(k) for k in ("reason","success","query_steps","progress_m","home_error_m","route_returned",
                                  "absolute_work_J","slip_m","max_vertical_force_N","force_tracking_MAE_N","same_state_action_changes")}
                              for a,v in r.get("arms",{}).items()})
                for arm,val in r.get("arms",{}).items():
                    h=val.get("history") or {}
                    info[case]["arms"][arm]["target_funnel"]={k:h.get(k) for k in ("source_opportunities","released_pairs","matches")}
        return info
    states={r["head"]:r for r in read(lifecycle)["heads"]}
    refs=[(m+"-s6201",0) for m in ("zero-actor","fixed-b0")]
    controls={name:dict(original=original(name,v),previous_single_mission_source=original(name,v,previous=True),
                        reachable=new_protocol(name)) for name,v in refs}
    for name,v in refs:
        if (worker.dest/"curve-untrained-reference-registration.json").is_file():
            reference={}
            for case in ("A","B"):
                label=f"w62-e-curve-{name}-v000-{case}"
                compact=worker.ledger/name/(label+".json")
                if not compact.exists():
                    pending.append("untrained-curve/"+label);continue
                source=read(compact);path=worker.dest/"curve-metrics"/name/(label+".json")
                if source.get("physical_steps") or Path(source["raw"]).is_dir():evidence(label)
                reference[case]=read(path) if path.exists() else source
            controls[name]["deterministic_curve_reference"]=reference
        extra={}
        for case in ("A","B"):
            for gap in ("short","recovered"):
                for phase in ("U1","U2"):
                    r=native(name,v,case,gap,phase)
                    if r is not None:
                        extra[f"{case}/{gap}/{phase}"]=dict(stage_status=r["stage_status"],physical_s=r.get("physical_s"),
                            public_world_key=r.get("public_target_world_key"),observed_actor_target=r.get("actual_public_goal_observed"),
                            targets_achieved=(r.get("mechanism") or {}).get("achieved"),funnel=target_funnel(r))
        controls[name]["additional_legacy"]=extra
    heads={};legacy_totals=Counter(registered=120);totals=Counter()
    for method in SPEC["training_methods"]:
        for seed in SPEC["learning_seeds"]:
            head=method.lower()+"-s"+str(seed)
            terminal=states[head]
            receipts=[read(p) for p in sorted((worker.ledger/head).glob("train-*.json"))]
            used=max((r["cumulative_used"] for r in receipts),default=0)
            out=dict(method=method,seed=seed,used=used,terminal=terminal,curve={},legacy={},reachable={})
            totals["used"]+=used
            for r in receipts:
                totals["actual_training_steps"]+=r["new_physical_steps"]
                totals["extra_execution_steps"]+=r["new_response_physical_steps"]
                totals["accepted_actor"]+=r.get("algorithm",{}).get("accepted_actor_steps",0)
                totals["critic_updates"]+=r.get("algorithm",{}).get("critic_updates",0)
                archived=archive_label(head,r,SPEC["curve_nodes"],(worker.dest/"raw-publication-cadence.json").is_file())
                if archived:evidence(archived)
            if terminal["status"]!="frozen" and not any(r["status"]!="updated" for r in receipts):
                # A child can terminate before writing a normal scientific update receipt.
                # Capture its actual inputs, partial physical branches and stderr once.
                v=terminal.get("version",len(receipts))
                label=f"{head}-v{v:03d}-terminal-before-update-receipt"
                head_raw=worker.raw/head
                artifacts=[("training-lifecycle.json",lifecycle)]
                for entry in (f"policy-{v:03d}.pt",f"collection-{v:03d}.json",f"geometry-{v:03d}",f"train-{v:03d}-A",f"train-{v:03d}-B"):
                    if (head_raw/entry).exists():artifacts.append((entry,head_raw/entry))
                for purpose in ("streams","response"):
                    key=f"w62-e-{purpose}-{head}-v{v:03d}-{worker.revision}"
                    log=worker.raw/"leases"/(key+".log")
                    lease=Path("/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs")/(key+".json")
                    if log.exists():artifacts.append(("diagnostics/"+log.name,log))
                    if lease.exists():artifacts.append(("diagnostics/"+lease.name,lease))
                worker.publish(label,artifacts)
                evidence(label)
            for node in SPEC["curve_nodes"]:
                if used<node:
                    out["curve"][str(node)]=dict(status="blocked_before_checkpoint");continue
                v=node//256
                for case in ("A","B"):
                    name=f"w62-e-curve-{head}-v{v:03d}-{case}"
                    p=worker.ledger/head/(name+".json")
                    if not p.exists():
                        pending.append("curve/"+name);continue
                    r=read(p)
                    if r.get("physical_steps") or Path(r["raw"]).is_dir():evidence(name)
                    detail=worker.dest/"curve-metrics"/head/(name+".json")
                    out["curve"].setdefault(str(node),{})[case]=read(detail) if detail.exists() else r
            if used!=8192:
                out["original"]=dict(status="blocked_before_8192");out["legacy"]=dict(status="blocked_before_8192",unrun=8)
                out["reachable"]=dict(status="blocked_before_8192",unrun=6);legacy_totals["blocked_before_checkpoint"]+=8
            else:
                out["original"]=original(head,32);out["reachable"]=new_protocol(head)
                for kind,seconds in (("short",168.),("recovered",288.)):
                    for case in ("A","B"):
                        for phase in ("U1","U2"):
                            key=f"{case}/{kind}/{phase}"
                            r=native(head,32,case,kind,phase)
                            if r is None:continue
                            legacy_totals["attempts"]+=1
                            m=r.get("mechanism") or {}
                            full=r.get("physical_s") is not None and r["physical_s"]>=seconds-.00021 and r["stage_status"]!="technical_interruption"
                            row=dict(stage_status=r["stage_status"],complete_window=full,physical_s=r.get("physical_s"),reason=r.get("reason"),
                                route_traversals=m.get("body_traversals"),home_stable=m.get("home_stable"),targets=m.get("requested"),
                                targets_achieved=m.get("achieved"),funnel=target_funnel(r),
                                public_world_key=r.get("public_target_world_key"),observed_actor_target=r.get("actual_public_goal_observed"))
                            out["legacy"][key]=row
                            if full:
                                legacy_totals["complete_windows"]+=1
                                legacy_totals.update(row["funnel"])
                            else:legacy_totals["partial_or_technical_attempts"]+=1
            heads[head]=out
    if pending:return False
    missing=[]
    for label in sorted(releases):
        receipt=worker.dest/"delivery"/f"w62-E-{worker.revision}-{label}.json"
        if not receipt.exists() or read(receipt)["status"]!="verified":missing.append(label)
    if missing:return False
    comparisons=[]
    for seed in SPEC["learning_seeds"]:
        reference=heads[f"e-nominal-s{seed}"]
        measured=heads[f"e-exec-s{seed}"]
        for case in ("A","B"):
            cells={}
            for name,h in (("E-nominal",reference),("E-exec",measured)):
                reached=h["reachable"].get(case,{}).get("arms",{})
                cells[name]={arm:dict(success=r.get("success"),route=r.get("route_returned"),
                                      matches=r.get("target_funnel",{}).get("matches"),
                                      work_J=r.get("absolute_work_J")) for arm,r in reached.items()}
            comparisons.append(dict(seed=seed,case=case,matched_arms=cells))
    from w62.learning.counts import counts
    measured=counts(worker.revision)
    payload=dict(status="settled" if all(h["used"]==8192 for h in heads.values()) else "settled_with_training_blockers",
        frozen_physics_runtime=worker.revision,training_lifecycle_sha256=file_digest(lifecycle),heads=heads,controls=controls,
        actual_acquisition_and_optimization=measured["formal"],cumulative_update_receipts=dict(totals),
        native_physics=measured["native"],curve_physics=measured.get("curves",[]),reachable_physics=measured["reachable"],
        legacy=dict(legacy_totals),per_seed_reachable_comparison=comparisons,
        verified_delivery_receipts=len(releases),planned_used=SPEC["planned_distinct_training_events"],planned_legacy_windows=120,
        assessment="Original route qualification, all twelve-target windows and the new protocol are separate. Full-window funnel counts preserve all goals. Compare completion/route before effort; three seeds are individual research replications.")
    out=worker.dest/"outcome.json"
    if not out.exists() or read(out)!=payload:atomic_json(out,payload)
    worker.commit("settled E matrix, blocked denominators and verified physical outcomes")
    return True

