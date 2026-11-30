"""Attribute initial target-mode exposure from the published forecast to the committed real swing."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,RESULT,STUDY
from w62.motion.b0 import RADIUS,CELL,HALF_SOLE,resolved_offset,action_map


def margin(R,landing,target):
    unit=R[:2,0]/np.linalg.norm(R[:2,0])
    frame=np.column_stack((unit,[-unit[1],unit[0]]))
    error=frame.T@(target-np.asarray(landing[:2]))
    reach=RADIUS[:2]+(HALF_SOLE+CELL/2)*np.abs(frame).sum(0)
    return dict(error_fore_lateral_mm=(1000*error).tolist(),reachable_halfwidth_mm=(1000*reach).tolist(),
                margin_mm=(1000*(reach-np.abs(error))).tolist())


def analyze(rev):
    s=ROOT/"work/w62/snapshots"/rev/"work/w62/learning"/STUDY
    exposures=[]; underlying=0; total_guided=0; total_policy_events=0
    for f in sorted(s.glob("e-exec-s*/train-000-*/*/events.jsonl")):
        rows=[json.loads(x) for x in f.read_text().splitlines()]
        total_policy_events+=len(rows)
        swings=json.loads((f.parent/"swing.json").read_text())
        total_guided+=sum(bool(x["guided"]) for x in swings)
        underlying+=len(swings)
        for r in rows:
            c=r["response_context"];R=np.asarray(c["rotation"]);target=np.asarray(c["target"])
            eligible=[i for i in c["pair"] if c["nominal_landing"][i] is not None and
                         resolved_offset(i,np.asarray(c["nominal_landing"][i]),R,2,action_map(2,np.zeros(4)),target)[2]]
            if not eligible:continue
            e=dict(seed=r["seed"],case=r["case"],event_id=r["event_id"],mode=r["mode"],start_s=r["start_s"],end_s=r["end_s"],
                   forecast={str(i):margin(R,c["nominal_landing"][i],target) for i in eligible})
            if r["mode"]==2:
                tr=np.load(f.parent/"trajectory.npz")["control"]
                e["committed_swings"]=[]
                for x in swings:
                    if x["leg"] not in eligible or not r["start_s"]<=x["time_s"]<=r["end_s"]:continue
                    t=float(x["time_s"])
                    j=int(np.argmin(abs(tr[:,1]-t)))
                    rotation=Rotation.from_quat(tr[j,2:21][[4,5,6,3]]).as_matrix()
                    e["committed_swings"].append(dict(t=t,leg=x["leg"],guided=bool(x["guided"]),landing=x["nominal"],
                         orientation_clock_error_s=float(tr[j,1])-t,**margin(rotation,x["nominal"],target)))
                e["events_sha256"]=file_digest(f)
                e["swings_sha256"]=file_digest(f.parent/"swing.json")
                e["physical_trajectory_sha256"]=file_digest(f.parent/"trajectory.npz")
            exposures.append(e)
    atomic_json(RESULT/"runs"/rev/"initial-target-mode-exposure.json",dict(n=total_policy_events,
        arms="Three E-exec seeds, each independent A and B physical collection at version 0, before formal updates",
        forecast_opportunities=len(exposures),selected_target_at_forecast_opportunity=sum(r["mode"]==2 for r in exposures),
        actual_target_guided_swings=total_guided,actual_swings=underlying,events=exposures,
        scope="Margins are signed geometric admissibility at a published nominal touchdown and the actual event-committed nominal touchdown. Negative is outside. The yaw-frame projection uses the measured predecessor post-step quaternion at liftoff; original decisions use full precision. The registered footprint and bounds stay fixed."))


if __name__=="__main__":
    import sys
    analyze(sys.argv[1])

