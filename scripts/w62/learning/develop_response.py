"""Measure both chart metrics at the same first physical W62 B0 event, using a dedicated development actor."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from w62.learning.actions import active_fields,mode_prior
from w62.learning.policy import ROOT,RUN,RESULT,heads,rng
from w62.learning.campaign import leased
from w62.learning.response import assemble
from s1_w59_learner_critic import atomic_json,atomic_weights,file_digest


def main():
    raw=RUN/"paired-response-development"
    raw.mkdir(exist_ok=True)
    dev=RESULT/"b0-e-development.json"
    ep=next(v for v in json.loads(dev.read_text())["episodes"] if v["mode"]==0 and v["sign"]<0)
    actor,critic=heads(6201,active_fields(),mode_prior())
    ck=raw/"initial-diagnostic.pt"
    atomic_weights(ck,dict(method="E-exec",seed=6201,version=0,actor=actor.state_dict(),critic=critic.state_dict(),
        rng={"explore-A":rng(6201,"explore-A").get_state()}))
    g=json.loads(os.environ["W61_PAIR_CPUS"])
    if len(g)!=1:
        raise ValueError("Sequential matched branches use one physical stream")
    data={}
    for method in ("E-nominal","E-exec"):
        measurement=raw/method
        data[method]=assemble(measurement,method,6201,0,"A",Path(ep["path"]),ck,g[0])
    summary={}
    for m,r in data.items():
        row=dict(status=r["status"],prefix_steps=r["prefix_physics_substeps"],response_steps=r["response_physics_substeps"],
                 total_new_steps=r["total_extra_physics_steps"],mode_direction_norms={})
        for entry in r["modes"]:
            row["mode_direction_norms"][str(entry["mode"])]=dict(unit=entry["direction"],
                    norm=float(np.linalg.norm(entry["response_slope"])),difference=entry["response_difference_l2"])
        row["raw"]=str(raw/m/"measurement.json")
        row["source_digest"]=file_digest(raw/m/"measurement.json")
        summary[m]=row
    atomic_json(RESULT/"development-measured-secants.json",dict(scope="Dedicated untrained actor, equal first state, future mapped commands and solved WBC; prefix counted, zero formal samples. The two methods use different declared response units and have no common scale for comparing their raw norms.",
        source_event=data["E-exec"].get("event_id"),selected_s=data["E-exec"].get("selected_start_s"),
        checkpoint_sha256=file_digest(ck),estimates=summary,formal_new_used=0))
    return data["E-exec"]["status"]=="complete"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--admit",action="store_true")
    a=p.parse_args()
    if a.admit:
        cmd=[sys.executable,str(Path(__file__).resolve())]
        raise SystemExit(leased("w62-e-development-post-qp",1,cmd,3.,1.))
    raise SystemExit(0 if main() else 3)

