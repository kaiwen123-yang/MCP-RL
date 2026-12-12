"""Frozen F07 clocks and the first prospective allocator change. Zero dynamics."""
import json
import os
from pathlib import Path
import numpy as np
from p03.paired_action_settle import RUN
from p03.paired_action_review import load,store
from p03.f_clock import require,sha
from w62_common import allocate

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"work/p03/P03-dev-IROS-audit"
PINS=("437ca7652584328cb07abfd5071aff94b8c9065895da69d39c599db6b67bdea7",
      "83da5590dcedf5d163551e4cb00ba4d490d55e8b54a282091bfd2d6b0e1ceb82",
      "4885ddac78e60057e297a4ac9d0eed41644f1279f7b8d503b9b6f30064005eed",
      "18208893de87a5bdaf440591a910eb767ca7f2e4f9f6d20da0cc4cf61b9304cd")


def audit(path,row):
    require(row["external_schedule"]=="external500" and
            row["trace_sha256"]==sha(path/"external-clock.npz") and
            row["clock_sha256"]==sha(path/"clock.npz"),"wrong trace")
    with np.load(path/"external-clock.npz") as packet:
        tr=packet["samples"]
    with np.load(path/"clock.npz") as packet:
        gate=packet["gate"]
    fields=("time","event_mode","confirmed_contact","observed_contact","measured_grf",
        "active_wbc_contact","transfer_fraction","plan_call","w62_transfer_weights","w62_caps_N",
        "w62_allocation_G","preload_normal_lower","required_wrench","redistributed_force_target",
        "w59_reference_offset","mpc_force","mapped_u","force")
    rows=[]
    for f in sorted((path/"w55-f").glob("control-*.npz")):
        with np.load(f) as z:
            rows.append([z[k] for k in fields])
    c=dict(zip(fields,map(np.concatenate,zip(*rows))))
    n=len(c["time"])
    require(n>=376 and np.array_equal(tr[:n,0],np.rint(c["time"]*500)) and
            np.array_equal(tr[:n,0],np.rint(gate[:n,0]*500)),"alignment")
    t=np.arange(n)
    require(np.array_equal(tr[:n,1].astype(bool),(t>=125)&(t<375)),"pause")
    cfg=load(path/"w55-f/manifest.json")["config"]
    mg=load(path/"w55-f/manifest.json")["model_mass_kg"]*9.81
    ramp=cfg["contact_events"]["load_transfer_ramp_s"]
    begin=375-round(ramp/.002)
    require(begin==350 and not tr[begin:375,10].any(),"active commitment")
    eligible=np.all((c["event_mode"][:-1]=="stance")&c["confirmed_contact"][:-1]&
                    c["observed_contact"][1:],axis=1)
    eligible=np.r_[False,eligible] & ~tr[:n,10].astype(bool)
    def first(mask):
        x=np.flatnonzero(mask)
        return int(x[0]) if len(x) else None
    change=first((t>=begin)&(c["transfer_fraction"]>1.e-10))
    require(change==351,"clock differs")
    def reconstruct(weights):
        i=change
        active=c["active_wbc_contact"][i]
        solution,info=allocate(c["mpc_force"][i],c["required_wrench"][i],
            c["w62_allocation_G"][i],weights,c["preload_normal_lower"][i],
            np.where(active,c["w62_caps_N"][i],0.),cfg["force_pyramid_slope"],
            mg,c["w59_reference_offset"][i],cfg["qp"])
        return solution,info["iterations"]
    old,nold=reconstruct(c["w62_transfer_weights"][change])
    proposal,nnew=reconstruct(c["active_wbc_contact"][change].astype(float))
    error=float(np.max(abs(old-c["redistributed_force_target"][change])))
    require(error<1.e-8,"archived allocation not reproduced")
    post=first((t>=375)&eligible)
    q=row["clock_audit"]
    cmd=next((x-int(tr[0,0]) for x in q["choice_abs_ticks"] if x>=q["end_abs_tick"]),None)
    require(post==cmd,"B0 request clock")
    k=first((t>=begin)&(~c["confirmed_contact"].all(1)))
    keep=(t>=375)&(t<(cmd if cmd is not None else n))
    passed=gate[:n,6:15].all(1)&~gate[:n,15].astype(bool)
    refresh=first((t>=begin)&np.r_[False,np.diff(c["plan_call"])>0])
    return dict(valid=row["valid"],stop=row["stop"],common_control_frames=n,
        late_unmatched_gate_samples=len(gate)-n,late_unmatched_trace_samples=len(tr)-n,
        first_uncommitted_clock_edit_ms=2*begin,first_recorded_ramp_ms=2*change,
        first_plan_refresh_ms=None if refresh is None else 2*refresh,
        original_allocator_error_N=error,original_allocator_iterations=nold,
        candidate_allocator_iterations=nnew,weight_only_target_delta_N=proposal-old,
        max_target_delta_N=np.max(abs(proposal-old)),old_target_N=old,
        old_measured_fz_N=c["measured_grf"][change,:,2],old_command_rad=c["mapped_u"][change],
        first_missing_confirmation_ms=None if k is None else 2*k,ready_except_due_at_end=bool(passed[375]),
        first_B0_command_after_pause_ms=None if post is None else 2*(post-375),
        precommand_samples=int(keep.sum()),ready_except_due_samples=int(passed[keep].sum()),
        terminal_label=q["violations"])


def run():
    result={}
    for i,h in enumerate(PINS):
        root=RUN/f"work/p03/F07/parent-{i}"
        require(sha(root/"result.json")==h,"F07 receipt changed")
        for key,row in load(root/"result.json")["branches"].items():
            if key.startswith("plant-external500-"):
                result[f"{i}-{row['move']}"]=audit(root/key,row)
    require(len(result)==12,"F07 denominator")
    return dict(id="P03-dev-IROS-audit",source_pins=PINS,records=result,physical_steps=0,
        archived_valid=sum(x["valid"] for x in result.values()),
        nonzero_allocation_differences=sum(x["max_target_delta_N"]>1.e-8 for x in result.values()),
        precommand_samples=sum(x["precommand_samples"] for x in result.values()),
        ready_except_due=sum(x["ready_except_due_samples"] for x in result.values()),
        scope="Fixed archived allocator inputs at first nonzero load ramp. No clock, force or actuator replay "
              "past that point. Prediction of a different target is not an executed command or a safety result.",
        design_ok=all(x["ready_except_due_at_end"] and x["first_recorded_ramp_ms"]==702
                      and x["max_target_delta_N"]>1.e-8 for x in result.values()))


if __name__=="__main__":
    require(os.environ["CODEX_HOOK"]=="0" and os.environ.get("W61_SLOTS"),"W61")
    OUT.mkdir(parents=True,exist_ok=False)
    doc=run()
    store(OUT/"summary.json",doc)
    print(json.dumps({k:v for k,v in doc.items() if k!="records"},default=lambda x:x.tolist()))
