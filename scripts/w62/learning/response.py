"""Measured one-state chart secants with explicit prefix and rollout physics cost."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from s1_w59_learner_critic import atomic_json, file_digest
from w62.learning.policy import SPEC
from w62.learning.actions import active_fields, nominal_response

G = SPEC["geometry"]
OFFSETS = G["sample_offsets_s"]


def read(p):
    return json.loads(p.read_text())


def execution_vector(out, weight):
    rec=read(out/"result.json")
    if rec["reason"]!="response_window" or rec["branch_start_s"] is None:
        raise ValueError(f"Incomplete response branch: {rec['reason']} at {rec['physical_s']}")
    with np.load(out/"trajectory.npz") as a:
        trace=a["control"].astype(float)
    selected_t=rec["branch_start_s"]+np.asarray(OFFSETS)
    i=np.abs(trace[:,0,None]-selected_t[None,:]).argmin(0)
    error=np.abs(trace[i,0]-selected_t)
    if np.max(error)>SPEC["control_s"]/2+1.e-6:
        raise ValueError("Post-QP samples miss a registered physical clock")
    # Control start clock is column 0. Column 1 is the end of the held command.
    y=np.c_[trace[i,39:51]/.10,trace[i,87:99]/(weight/4)]/np.sqrt(12*len(i))
    diag=dict(control_time_s=trace[i,0].tolist(),delta_t_s=error.tolist(),
              mapped_position_rad=trace[i,39:51].tolist(),actuator_torque_Nm=trace[i,51:63].tolist(),
              measured_grf_N=trace[i,75:87].tolist(),solved_WBC_force_N=trace[i,87:99].tolist(),
              feet_xyz_m=trace[i,63:75].tolist(),contact=trace[i,99:103].tolist())
    return y.ravel(),diag


def assemble(folder, method, seed, version, case, first_trajectory, ck, cpus):
    modes=np.asarray(active_fields(),bool)
    rows=[json.loads(s) for s in (first_trajectory/"events.jsonl").read_text().splitlines()]
    start=G["selection_times_s_by_two_batch_blocks"][(version//2)%len(G["selection_times_s_by_two_batch_blocks"])]
    index=next((i for i,r in enumerate(rows) if start<=r["start_s"]<=G["maximum_selection_time_s"]),None)
    folder.mkdir(parents=True,exist_ok=True)
    report=dict(kind=method,case=case,requested_time_s=start,geometry_training_used=0,
                prefix_physics_substeps=0,response_physics_substeps=0,total_extra_physics_steps=0,
                max_declared_worst_case_substeps=2*len(modes)*round((G["maximum_selection_time_s"]+max(OFFSETS)+SPEC["control_s"])/SPEC["physics_s"]),
                modes=[],branches=[])
    path=folder/"measurement.json"
    if index is None:
        report.update(status="missing_geometry_state")
        atomic_json(path,report)
        return report
    row=rows[index]
    report.update(obs=row["obs"],event_id=row["event_id"],selected_start_s=row["start_s"])
    prefix=[{k:r[k] for k in ("start_s","mode","raw")} for r in rows[:index]]
    h=G["symmetric_step_in_raw_policy_coordinates"]
    number=len(modes)
    for mode,active in enumerate(modes):
        if row["obs"][-number+mode]<.5:
            continue
        center=np.asarray(row["oldmean"][mode],float)*active
        coord=np.flatnonzero(active)
        unit=np.zeros(len(active))
        unit[coord[version%len(coord)]]=1.
        values=[]
        for sign,name in [(-1,"minus"),(1,"plus")]:
            raw=center+sign*h*unit
            if method=="E-nominal":
                values.append(nominal_response(row["response_context"],mode,raw,OFFSETS))
                continue
            branch_spec=folder/f"mode-{mode}-{name}.json"
            atomic_json(branch_spec,dict(prefix=prefix,selected={k:row[k] for k in ("start_s","obs")},
                                           mode=mode,raw=raw.tolist(),checkpoint_sha256=file_digest(ck)))
            out=folder/f"mode-{mode}-{name}"
            if not (out/"result.json").is_file():
                cmd=["taskset","-c",",".join(map(str,cpus)),sys.executable,"-m","w62.learning.collect",
                     "--case",case,"--method",method,"--seed",str(seed),"--role","response","--version",str(version),
                     "--episode","0","--branch",str(branch_spec),"--weights",str(ck),"--quota","9999",
                     "--duration",str(G["maximum_selection_time_s"]+max(OFFSETS)+.006),"--out",str(out)]
                with (folder/(out.name+".log")).open("a") as log:
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False)
            result=read(out/"result.json") if (out/"result.json").is_file() else {}
            steps=result.get("physical_steps",0)
            prefix_steps=round(result["branch_start_s"]/SPEC["physics_s"]) if result.get("branch_start_s") is not None else steps
            report["prefix_physics_substeps"]+=min(prefix_steps,steps)
            report["response_physics_substeps"]+=max(0,steps-prefix_steps)
            report["total_extra_physics_steps"]+=steps
            item=dict(mode=mode,sign=sign,raw=str(out),physical_steps=steps,
                      reason=result.get("terminal_kind","technical_interruption"),error=result.get("error"))
            report["branches"].append(item)
            if result.get("reason")!="response_window":
                report.update(status="incomplete_response")
                atomic_json(path,report)
                return report
            vals,metrics=execution_vector(out,row["response_context"]["weight"])
            values.append(vals)
            item["physical_record"]=metrics
        minus,plus=values
        report["modes"].append(dict(mode=mode,raw_center=center.tolist(),direction=unit.tolist(),
                                    response_midpoint=((plus+minus)/2).tolist(),response_slope=((plus-minus)/(2*h)).tolist(),
                                    response_difference_l2=float(np.linalg.norm(plus-minus))))
    report.update(status="complete",distinct_selected_states=1)
    atomic_json(path,report)
    return report

