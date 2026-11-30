"""Measure future-phase branch separation in the four already recorded W61 forced trajectories."""
from pathlib import Path
import json

import numpy as np

from s1_w59_learner_critic import atomic_json, file_digest
from w62.learning.policy import SPEC, RESULT

ORIGINAL = Path("/root/autodl-tmp/MCP-RL-w61-learning/work/w61/learning/W61-E-M1-hybrid-v1/development/v1")
FIELDS = {"mapped_position_command_rad":slice(39,51),"applied_actuator_torque_Nm":slice(51,63),
          "measured_GRF_N":slice(75,87),"solved_WBC_force_N":slice(87,99)}


def read(variant):
    d = ORIGINAL / ("w61-e-dev-v1-"+variant)
    first = json.loads((d/"events.jsonl").open().readline())
    with np.load(d/"trajectory.npz") as f:
        trajectory = f["control"].astype(float)
    return first, trajectory, {"raw":str(d),"trajectory_sha256":file_digest(d/"trajectory.npz"),
                              "event_ledger_sha256":file_digest(d/"events.jsonl")}


def main():
    comparisons = {}
    for mode in ("transfer","hold"):
        a, ta, ra = read(mode+"-minus")
        b, tb, rb = read(mode+"-plus")
        if a["start_s"] != b["start_s"] or a["obs"] != b["obs"]:
            raise ValueError("First action is not a matched physical-state pair")
        curves = []
        for offset in [0.,*SPEC["geometry"]["sample_offsets_s"]]:
            when = a["start_s"]+offset
            ia, ib = [np.abs(trace[:,0]-when).argmin() for trace in (ta,tb)]
            nums = {name:float(np.linalg.norm(ta[ia,s]-tb[ib,s])) for name,s in FIELDS.items()}
            curves.append(dict(offset_s=offset,control_times_s=[ta[ia,0],tb[ib,0]],l2=nums))
        comparisons[mode] = dict(start_s=a["start_s"],first_action=[a["issued_action"],b["issued_action"]],
           first_event_end_s=[a["end_s"],b["end_s"]],sources=[ra,rb],time_series=curves)
    answer=dict(id="w62-e-future-phase-on-w61-development",scope="Saved W61 common-first-decision forced controls. Later instants beyond first event also include subsequent forced commands. W62 B0 and post-QP geometry need their own matched-branch measurements.",
                held_for_comparison="Actual initial history and state before first command; published event observations exactly equal",comparisons=comparisons,
                units="Euclidean norm of a twelve-component difference; command radians, torque Nm, force N",
                new_W62_training_used=0,new_physical_steps=0)
    atomic_json(RESULT/"saved-response-separation.json",answer)
    for mode,row in comparisons.items():
        print(mode,row['start_s'],[(p['offset_s'], *(round(p['l2'][f],5) for f in FIELDS)) for p in row['time_series']])


if __name__=="__main__":
    main()

