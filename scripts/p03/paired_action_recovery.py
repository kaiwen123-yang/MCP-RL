"""Read the F07 post-pause B0 eligibility, native handover and physical clocks.

No dynamics replay. A gate that was ready except for timing is evidence about
the recorded trajectory only, not a claim an earlier lift would have succeeded.
"""
import itertools
import json
import os
import sys
from pathlib import Path
import numpy as np
from p03.paired_action_settle import REV,RUN,wait,ticket
from p03.paired_action import MOVES,RULES,REVIEW_PIN
from p03.paired_action_review import load,store
from p03.f_clock import require,sha

OUT=Path(__file__).resolve().parents[2]/"work/p03/P03-dev-F07-recovery"
GATES=("stance","support_confirmed","support_bearing","measured","solved","released",
       "body","angular","ramp","due")
FIELDS=("time","event_mode","confirmed_contact","observed_contact","measured_grf",
        "load_bearing_contact","active_wbc_contact")


def first(t,mask):
    k=np.flatnonzero(mask)
    return int(t[k[0]]) if len(k) else None


def last_streak(mask):
    indices=np.flatnonzero(~mask)
    return int(len(mask) if not len(indices) else len(mask)-1-indices[-1])


def audit(path,row,parent_digest,origin):
    require(load(path/"adjudicated.json")==row and row["parent_sha256"]==parent_digest and
            load(path/"identity.json")["code"]==REV and sha(path/"clock.npz")==row["clock_sha256"] and
            sha(path/"external-clock.npz")==row["trace_sha256"],"input drift")
    cond=row["external_schedule"]
    a,b=origin+125,origin+375
    meta=row["clock_audit"]
    require(meta["start_abs_tick"]==a and meta["end_abs_tick"]==b,"absolute schedule")
    with np.load(path/"clock.npz") as z:
        gate=z["gate"]
        require(str(z["gate_fields"]).split()[-10:]==
                "stance confirmed bearing measured_ok solved_ok released_ok body angular ramp due".split(),
                "gate order")
    with np.load(path/"external-clock.npz") as z:
        tr=z["samples"]
    issued=np.array(meta["choice_abs_ticks"],int)
    lift=np.array(meta["lift_abs_ticks"],int)
    out=dict(rule=cond,move=row["move"],valid=row["valid"],stop=row.get("stop"),
        violations=meta["violations"],steps=row["physics_steps"],hard=row.get("hard"),
        simulation_end_ms_after_pause=round(row["physics_steps"]*.2-750,2),
        sidecar_sha256=sha(path/"adjudicated.json"),t0=origin,pause_end_abs_tick=b)
    if not gate.size:
        return dict(out,coverage="no_gate")
    packets=[]
    for f in sorted((path/"w55-f").glob("control-*.npz")):
        with np.load(f) as z:
            packets.append([z[k] for k in FIELDS])
    c=dict(zip(FIELDS,map(np.concatenate,zip(*packets))))
    t=np.rint(c["time"]*500).astype(int)
    require(np.array_equal(t,np.arange(origin,origin+len(t))) and
            np.array_equal(t,np.rint(gate[:,0]*500)) and np.array_equal(t,tr[:,0]),"clock mismatch")
    paused=(t>=a)&(t<b)&(cond=="external500")
    require(np.array_equal(paused,tr[:,1].astype(bool)),"pause mask")
    if len(t)<=375:
        return dict(out,coverage="stopped_before_end_of_pause")
    # The parent passes through one walking phase. B0 checks the PRIOR mode and
    # confirmation latches but the CURRENT observed-contact mask, before
    # native _update_schedule updates the latches and evaluates its own gate.
    prev_stance=np.vstack([np.zeros(4,bool),c["event_mode"][:-1]=="stance"])
    prev_confirm=np.vstack([np.zeros(4,bool),c["confirmed_contact"][:-1]])
    observed=c["observed_contact"].astype(bool)
    all_down=(prev_stance & prev_confirm & observed).all(1)
    option_live=tr[:,10].astype(bool)
    require(all(x["option"]!=2 for x in row["events"] if x["event"]=="support_commit"),
            "W62 hold needs a separate due check")
    eligible=all_down & ~option_live & ~paused
    start=t>=b
    opportunity=first(t,start & eligible)
    command=first(issued,issued>=b)
    post_lift=first(lift,lift>=b)
    after_rule=first(lift,lift>=command) if command is not None else None
    terminal=int(t[-1])+1
    pre=start & (t<(command if command is not None else terminal))
    post=(t>=(command if command is not None else terminal)) & (t<(after_rule if after_rule is not None else terminal))
    truth=gate[:,6:].astype(bool)
    mechanical=truth[:,:8].all(1)
    ready=truth[:,:9].all(1)
    scheduled=truth[:,9]
    due_only=ready & ~scheduled
    ms=lambda k:None if k is None else (int(k)-b)*2
    def phase(sub):
        return dict(ticks=sub.sum(),mechanical=mechanical[sub].sum(),including_ramp=ready[sub].sum(),
               due_only_false=due_only[sub].sum(),due_true=scheduled[sub].sum(),
               consecutive_due_only_false_at_end=last_streak(due_only[sub]),
               command_live=option_live[sub].sum(),all_down=all_down[sub].sum(),eligible=eligible[sub].sum(),
               prior_not_stance=(~prev_stance[sub]).sum(0),prior_not_confirmed=(~prev_confirm[sub]).sum(0),
               currently_not_observed=(~observed[sub]).sum(0),
               failed_gate_counts=dict(zip(GATES,(~truth[sub]).sum(0))))
    ii=375
    out.update(coverage="full_to_record_end",ending_tick=int(t[-1]),paused_ticks=paused.sum(),
         termination=row.get("stop") or "horizon", control_ms_available_after_command=(
             None if command is None else 2*(terminal-command)),
         first_70ms_transfer_possible_before_horizon=(
             None if command is None else command+35<origin+1200),
         opportunity_abs_tick=opportunity,command_abs_tick=command,release_abs_tick=post_lift,
         opportunity_ms=ms(opportunity),command_ms=ms(command),release_ms=ms(post_lift),
         release_after_command_ms=None if after_rule is None else 2*(after_rule-command),
         command_at_first_opportunity=command==opportunity if opportunity is not None else None,
         first_mechanical_ms=ms(first(t,start&mechanical)),first_ready_ms=ms(first(t,start&ready)),
         first_ready_and_due_ms=ms(first(t,start&ready&scheduled)),
         in_window_lifts=int(((lift>=a)&(lift<b)).sum()),in_window_choices=int(((issued>=a)&(issued<b)).sum()),
         at_end=dict(support_legs=gate[ii,1:3].astype(int),support_N=gate[ii,3],previous_solved_N=gate[ii,4],
             previous_released_N=gate[ii,5],flags=dict(zip(GATES,truth[ii])),previous_confirmed=prev_confirm[ii],
             observed=observed[ii],fz_N=c["measured_grf"][ii,:,2],filtered_reference_xy_m_s=tr[ii,4:6],
             actual_xy_m_s=tr[ii,6:8],active_option=option_live[ii]),
         first_nonzero_post_reference_ms=ms(first(t,start&(np.linalg.norm(tr[:,4:6],axis=1)>1.e-8))),
         pre_command=phase(pre),post_command_before_lift=phase(post),
         end_to_first_command_travel_mm=1000*np.linalg.norm(tr[min(len(t)-1,(command or terminal)-origin),8:10]-tr[ii,8:10]),
         disposition=("no_new_command" if command is None else "new_command_no_matching_lift" if after_rule is None
                      else "resumed"))
    return out


def summarize(items):
    rows=[x for x in items if x["rule"]=="external500" and x.get("coverage")=="full_to_record_end"]
    return dict(id="P03-dev-F07-recovery",source_commit=REV,planned=24,planned_pause=12,
        all_coverage=[dict(parent=x["parent"],rule=x["rule"],move=x["move"],coverage=x["coverage"]) for x in items],
        full_pause_records=len(rows),eligible_pause_records=sum(bool(x["valid"]) for x in rows),
        first_opportunity_observed=sum(x["opportunity_ms"] is not None for x in rows),
        issued_at_first_opportunity=sum(bool(x["command_at_first_opportunity"]) for x in rows),
        no_command=sum(x["command_ms"] is None for x in rows),
        command_without_lift=sum(x["disposition"]=="new_command_no_matching_lift" for x in rows),
        command_too_late_for_70ms=sum(x["first_70ms_transfer_possible_before_horizon"] is False for x in rows),
        native_physical_stops=sum(x["stop"]=="physical_fall/nonfoot" for x in rows),
        all_nontiming_ready_at_end=sum(x["first_ready_ms"]==0 for x in rows),
        paused_samples=sum(int(x["paused_ticks"]) for x in rows),
        ready_except_due_before_command=sum(int(x["pre_command"]["due_only_false"]) for x in rows),
        ticks_before_command=sum(int(x["pre_command"]["ticks"]) for x in rows),
        pause_rows=[{k:x[k] for k in ("parent","move","valid","stop","opportunity_ms","command_ms","release_ms",
            "release_after_command_ms","first_ready_ms","first_nonzero_post_reference_ms",
            "disposition","violations")} for x in rows],
        leg_order=["FL","FR","RL","RR"],new_physics_steps=0,
        scope="F07 resumes the XY reference at the declared end. Its new-choice latch prevents uncommanded "
              "liftoff by advancing the due time one tick whenever no option is active, until B0 observes "
              "all four feet and accepts a command. Distinguish this from native pair readiness. Gate misses "
              "may overlap. Free runs use the matched absolute end time only. No counterfactual safety inference.")


def main():
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    require(sha(RUN/"scripts/p03/paired_action.py")==
            "353b32cc3341a7bde3cb6e7c1d1e12edac92ee37f2411eb378800a44f342f4e3","implementation")
    OUT.mkdir(parents=True,exist_ok=False)
    allrows=[]
    for i in range(4):
        r,p=ticket(i)
        require(r["state"]=="ended","unfinished parent")
        path=RUN/f"work/p03/F07/parent-{i}"
        f=path/"result.json" if (path/"result.json").exists() else path/"status.json"
        parent=load(f) if f.exists() else {}
        if parent:
            require(parent["review_sha256"]==REVIEW_PIN,"review drift")
        items=[]
        for rule,move in itertools.product(RULES,MOVES):
            k=f"plant-{rule}-{move}"
            row=parent.get("branches",{}).get(k)
            reason="no_receipt" if row is None else "technical_error"
            record=dict(coverage=reason,rule=rule,move=move,valid=False)
            if row and not row.get("technical_error"):
                try:
                    record=audit(path/k,row,sha(path/"parent.json"),parent["announcement_tick"])
                except (OSError,ValueError,KeyError,IndexError) as exc:
                    record.update(coverage="unverified",error=repr(exc))
            items.append(dict(record,parent=i))
        store(OUT/f"parent-{i}.json",dict(lease_sha256=sha(p),results=items))
        allrows+=items
    output=summarize(allrows)
    store(OUT/"summary.json",output)
    print(json.dumps(output,default=lambda x:x.tolist(),allow_nan=False))


if __name__=="__main__":
    wait() if sys.argv[1:]==["--wait"] else main()
