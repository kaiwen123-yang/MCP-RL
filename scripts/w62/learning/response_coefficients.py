"""Resolve the measured local metric into chart, horizon and executed physical channel."""
import argparse
import json
from pathlib import Path

import numpy as np

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT,RESULT,SPEC


def analyze(revision):
    sr=ROOT/"work/w62/snapshots"/revision
    source=sr/"work/w62/learning"/SPEC["id"]/"paired-response-development"
    output=RESULT/"runs"/revision/"measured-metric-coefficients.json"
    rows={}
    for method in ("E-nominal","E-exec"):
        rr=source/method/"measurement.json"
        data=json.loads(rr.read_text())
        actor_source=next((sr/"work/w62/learning"/SPEC["id"]/"development").glob("*/events.jsonl"))
        event=json.loads(actor_source.open().readline())
        prob=np.exp(event["oldlog"])
        modes=[]
        for m in data["modes"]:
            slope=np.asarray(m["response_slope"])
            chart=m["mode"]
            entry=dict(mode=chart,mass=float(prob[chart]),direction=m["direction"],
                      local_diagonal_curvature=float(prob[chart]*(slope@slope)))
            if method=="E-exec":
                y=slope.reshape(len(SPEC["geometry"]["sample_offsets_s"]),24)
                entry["per_time_command_and_force_energy"]=np.stack((np.sum(y[:,:12]**2,axis=1),np.sum(y[:,12:]**2,axis=1)),axis=1).tolist()
            modes.append(entry)
        rows[method]=dict(measurement_sha256=file_digest(rr),modes=modes,
                 hold_to_nominal_transfer_curvature_ratio=modes[1]["local_diagonal_curvature"]/modes[0]["local_diagonal_curvature"])
    atomic_json(output,dict(source_event=data["event_id"],mode_number_order=["transfer","hold","targeted transfer"],
        normalization=SPEC["geometry"]["features"],sample_times_s=SPEC["geometry"]["sample_offsets_s"],
        definition="Fisher/score kept separate. At fixed categorical mass p and fixed selected chart the Hessian of the centered response deviation along the sampled raw-action unit direction is p times the squared response slope. Ratios are within the same declared feature metric.",
        interpretation="One matched early rigid-support state and one direction per mode. This measures how the trust metric weights directions, before observing formal update efficiency or return.",
        sources=rows,physical_steps_new=0,formal_used_new=0))
    print(json.dumps({m:r["hold_to_nominal_transfer_curvature_ratio"] for m,r in rows.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("revision")
    analyze(p.parse_args().revision)

