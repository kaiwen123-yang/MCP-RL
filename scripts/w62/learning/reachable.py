"""Frozen W62 E actors on a B0 route with three causal history interventions at identical support state."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from s1_w59_learner_critic import atomic_json,file_digest
from s1_w59_model_cells import CausalCellMap
from s1_w59_planning import controller_state
from w62.motion.world import make_world,run_query,run_support
from w62.learning.actions import action_map,active_fields,mode_prior
from w62.learning.policy import heads

ARMS=("shared","private","reset")


class MeasuredCells:
    """Change only policy-visible cell queries; every arm retains the common causal force-domain provider."""
    def __init__(self):
        self.shared=CausalCellMap()
        self.private=[CausalCellMap() for _ in range(4)]
        self.arm="shared"

    def observe(self,t,feet,force):
        self.shared.observe(t,feet,force)
        for leg,cell in enumerate(self.private):
            measured=np.zeros((4,3))
            measured[leg]=force[leg]
            cell.observe(t,feet,measured)

    def query(self,t,feet,targets,valid):
        base,mask=self.shared.query(t,feet,targets,valid)
        if self.arm=="reset":
            base[:,1:]=0.
        elif self.arm=="private":
            for leg,cell in enumerate(self.private):
                feat,own_valid=cell.query(t,feet,targets,valid)
                idx=[leg,4+leg]
                base[idx],mask[idx]=feat[idx],own_valid[idx]
        return base,mask


class FrozenDecision:
    def __init__(self,world,ck,arm):
        self.frozen,self._=heads(ck["seed"],active_fields(),mode_prior())
        self.frozen.load_state_dict(ck["actor"])
        self.frozen.eval()
        self.last=world.ctl.w62_decisions[-1]["time_s"] if world.ctl.w62_decisions else None
        self.arm=arm
        self.method=ck["method"]
        self.rows=[]

    @torch.no_grad()
    def decide(self,ctl,t,mission,mq,grf,mask):
        alternatives={}
        target=ctl.w62_target_xy
        task=np.r_[target,1.] if target is not None else np.zeros(3)
        prev=np.zeros(self.frozen.modes)
        if ctl.w62_previous_mode>=0:
            prev[ctl.w62_previous_mode]=1.
        elapsed=0. if self.last is None else t-self.last
        for name in ARMS:
            ctl.causal_cells.arm=name
            core=controller_state(ctl,t,mission,mq,grf)
            obs=torch.as_tensor(np.r_[core,task,prev,elapsed,mask],dtype=torch.float32)
            lp,mu=self.frozen(obs[None])
            if self.method=="Fixed-B0":
                m=2
                physical=action_map(m,np.zeros(self.frozen.dims))
            else:
                m=int(lp[0].argmax())
                physical=action_map(m,(mu[0,m]*self.frozen.active[m]).numpy())
            alternatives[name]=dict(mode=m,physical=physical.tolist(),mode_probability=lp.exp()[0].tolist())
        a=alternatives[self.arm]
        ctl.causal_cells.arm=self.arm
        self.last=t
        self.rows.append(dict(t=t,chosen=self.arm,alternatives=alternatives))
        return a["mode"],np.asarray(a["physical"])


def main(args):
    protocol=json.loads(args.protocol.read_text())
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if checkpoint["used"]!=8192 and not (checkpoint["used"]==0 and checkpoint["method"] in ("Zero-actor","Fixed-B0")):
        raise ValueError("Reachable E comparison requires this head at 8192 distinct real transitions")
    args.out.mkdir(parents=True,exist_ok=False)
    world=make_world(args.out/"support",args.case,specimen=args.specimen,protocol=protocol)
    world.ctl.causal_cells=MeasuredCells()
    run_support(world)
    summary=dict(checkpoint_sha256=file_digest(args.checkpoint),method=checkpoint["method"],learning_seed=checkpoint["seed"],
        protocol_id=protocol["id"],protocol_sha256=file_digest(args.protocol),case=args.case,specimen=args.specimen,
        target=protocol["world_key"],arms={},support_physical_steps=world.joint.physics_steps,
        new_training_used=0,query_updates=0,force_domain="shared frozen common provider across all arms; interventions restricted to the actor input")
    if world.stop:
        summary.update(status="support_terminal",reason=world.stop)
    else:
        for arm in ARMS:
            out=args.out/arm
            pid=os.fork()
            if pid==0:
                try:
                    decision=FrozenDecision(world,checkpoint,arm)
                    result=run_query(world,out,decision.decide,args.gap)
                    atomic_json(out/"policy-history.json",dict(arm=arm,decisions=decision.rows,
                        alternate_gap_readout=world.footprints.score(result["query_start_s"],result["query_end_s"],
                            "recovered" if args.gap=="short" else "short",world.protocol)))
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            _,status=os.waitpid(pid,0)
            receipt=out/"result.json"
            if status or not receipt.is_file():
                summary["arms"][arm]=dict(reason="technical_interruption",status=status)
                continue
            r=json.loads(receipt.read_text())
            ledger=json.loads((out/"policy-history.json").read_text())
            changes=sum(any(v["mode"]!=row["alternatives"]["shared"]["mode"] or
                not np.array_equal(v["physical"],row["alternatives"]["shared"]["physical"])
                for v in row["alternatives"].values()) for row in ledger["decisions"])
            summary["arms"][arm]={k:r[k] for k in ("reason","success","history","query_steps","progress_m","home_error_m","route_returned",
                "absolute_work_J","slip_m","max_vertical_force_N","force_tracking_MAE_N","query_decisions","query_start_s","query_end_s")}
            summary["arms"][arm].update(same_state_action_changes=changes)
        summary.update(status="evaluations_closed")
    atomic_json(args.out/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--case",choices=["A","B"],required=True)
    p.add_argument("--specimen",required=True,type=int)
    p.add_argument("--gap",choices=["short","recovered"],required=True)
    p.add_argument("--protocol",type=Path,required=True)
    main(p.parse_args())

