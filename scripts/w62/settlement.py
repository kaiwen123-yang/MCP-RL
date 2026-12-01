"""Read natural W62 program and publication outcomes without altering admission or any scientific budget."""
from pathlib import Path
import json


def read(path):
    return json.loads(path.read_text())


def verified(path):
    return path.is_file() and read(path).get("status")=="verified"


def summarize(compact,base,control,motion,episodes,registered_F,eligibility,pool,archive,prior_H_final):
    # Each original case uses its own first failure or the last registered stage, never another identity's pass.
    original={}
    for role,rev in (("reduced","53a65aa07d"),("c0","d80f11c159")):
        for case in ("a","b"):
            stages=[]
            for level in ("e30","e60","e300","e600"):
                ident=f"w62-{role}-{rev}-{case}-{level}"
                r=episodes.get(ident)
                if r is None:
                    stages.append(dict(stage=level,state="awaiting_current_stage"));break
                stages.append(dict(stage=level,state=r["stage"],physical_s=r["s"]))
                if r["stage"]!="passed":break
            original[role+"/"+case]=stages
    x_closed=all(s[-1]["state"]!="awaiting_current_stage" for s in original.values())
    d_states=[]
    for f in control.glob("work/w62/runtime-*/work/w62-results/d-matrix/state.json"):
        d=read(f)
        terminal=d["X"]=="blocked" or (d["X"]=="ready" and not d["ready"] and not d["active_lease_jobs"])
        d_states.append(dict(source=str(f),planned=d["planned"],ended=len(d["completed"]),unstarted_or_blocked=d["unstarted_or_blocked"],
                             ready=d["ready"],live=len(d["active_lease_jobs"]),terminal=terminal))
    motion_queues=[]
    for f in sorted(motion.glob("matrix-*/queue.json")):
        d=read(f)
        motion_queues.append(dict(source=str(f),planned=d["planned"],ended=d["retired"],gate=d["gate"],
                terminal=d["gate"]=="blocked_common_E60" or d["retired"]==d["planned"]))
    original_bd=[]
    for f in control.glob("work/w62/runtime-*/work/w62-results/bd-original-queue/queue.json"):
        d=read(f);original_bd.append(dict(source=str(f),ready=d["ready"],remaining=len(d["remaining"]),workers=len(d["workers"]),
                terminal=d["ready"]=="blocked_common_E60" or not(d["remaining"] or d["workers"])))
    material=compact/"material"
    short=material/"short-response.json"
    material_science=bool((material/"robot-force-comparison.json").exists() and short.exists() and read(short)["heldout_status"]=="completed"
        and (material/"value-role.json").exists() and (material/"value-role-fork-v4.json").exists()
        and (material/"registered-revisit.json").is_file() and read(material/"registered-revisit.json")["status"]=="completed"
        and (material/"delivery/w62-A1-heldout-world-response-v1.json").is_file()
        and read(material/"delivery/w62-A1-heldout-world-response-v1.json").get("status")=="verified")
    e_runs=sorted(p.parent for p in (compact/"learning").glob("*/runs/*/formal-freeze.json"))
    e_outcomes={d.name:(read(d/"outcome.json")["status"] if (d/"outcome.json").exists() else "training_or_earned_evaluations_open") for d in e_runs}
    newest=max(registered_F,key=lambda n:int(n.rsplit("-v",1)[1])) if registered_F else None
    f_run=base/"work/w62"/newest if newest else None
    f_gate=eligibility.get(newest+"/eligibility.json",{}) if newest else {}
    f_final=bool(f_run and (f_run/"dispatch-complete.json").exists())
    f_blocked=f_gate.get("state")=="blocked"
    lanes=dict(X=x_closed,A=material_science,B_C=bool(motion_queues and all(x["terminal"] for x in motion_queues)
        and original_bd and all(x["terminal"] for x in original_bd)),D=bool(d_states and all(x["terminal"] for x in d_states)),
        E=bool(e_runs and all(v.startswith("settled") for v in e_outcomes.values())),F=f_blocked or f_final)
    receipts=[]
    # A closed control episode or B/C trace retains its numerical evidence and verified archive after H retirement.
    for ident in episodes:
        p=compact/"control/delivery"/(ident+".json")
        if not verified(p):receipts.append(str(p.relative_to(compact)))
    for p in (compact/"motion/observations").glob("*.json"):
        delivery=compact/"motion/delivery"/(p.stem+".json")
        if not verified(delivery):receipts.append(str(delivery.relative_to(compact)))
    for p in (base/"work/w62").glob("w62-f16-world-response-v*/*/*/*/outcome.json"):
        r=read(p);v=p.parents[3].name.rsplit("-",1)[1]
        name=f"w62-f16-{v}-{r['phase']}-{r['arm']}-{r['seed']}-{r['index']:02d}"
        receipt=compact/"joint/delivery"/(name+".json")
        if not verified(receipt):receipts.append(str(receipt.relative_to(compact)))
    waiting=sum(j.startswith("w62-") for j in pool["waiting"])
    active=sum(j.startswith("w62-") for j in pool["slots"].values())
    scientific=all(lanes.values()) and waiting==active==0
    e_closed=all(v=="settled" for v in e_outcomes.values())
    f_head_blocks=([r for r in read(f_run/"dispatch-complete.json") if "blocked_at_round" in r] if f_final else [])
    status="executing"
    if scientific:
        if receipts:status="physics_settled_delivery_pending"
        elif f_blocked or f_head_blocks or not e_closed:status="settled_with_reported_blockers"
        else:status="settled"
    # An independently authorized H process can continue while science is already settled.
    eligible_total=sum(len(read(d/"retirement-candidates.json")["candidates"]) for d in e_runs if (d/"retirement-candidates.json").is_file())
    h=compact/"control/storage/e-closed-raw.json"
    confirmed=read(h).get("included_directories",0) if h.exists() else 0
    h_idle=archive.get("state")=="waiting-for-verified-closed-products" and not archive.get("current")
    h_closed=bool(prior_H_final and h_idle and confirmed>=eligible_total)
    d_path=compact/'control/d-scientific-outcome.json'
    d_science=read(d_path) if d_path.is_file() else {}
    d_published=(d_science.get('status')=='all_eligible_science_settled')
    from w62.dedicated_evidence import delivery_state
    dedicated=delivery_state(compact,base,status.startswith('settled'),f_run)
    return dict(science_status=status,terminal_lanes=lanes,own_original_stages=original,dedicated_GPU_delivery=dedicated,
        D_native_postprocessing=dict(status=d_science.get('status','pending'),source='control/d-scientific-outcome.json',
                                    covered=d_science.get('actual',{}).get('measured_full_case_count',0)),
        D_registered_matrices=d_states,BC_matrices=motion_queues,BD_original=original_bd,E_outcomes=e_outcomes,
        F_latest_runtime=newest,F_latest_gate=f_gate.get("state"),F_head_blockers=f_head_blocks,
        actual_W62_active_slots=active,actual_W62_waiting_tickets=waiting,unverified_closed_originals=receipts,
        supplemental_H=dict(E_exact_eligible_directories=eligible_total,E_H_verified_directories=confirmed,current_selection_idle=h_idle,prior_W61_closed=bool(prior_H_final)),
        can_finish_project_publisher=status.startswith("settled") and h_closed and d_published and dedicated["settled"])

