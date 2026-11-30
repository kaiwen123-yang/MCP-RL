"""Record actual W62 contact events; branch measurements never enter training."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from w61.learning.hybrid import weight_digest
from w61.learning.collect import EventSession as OriginalSettlement, append
from s1_w59_planning import controller_state
from w62.learning.policy import SIGMA, heads, rng
from w62.learning.actions import active_fields, mode_prior, action_map, admissible, nominal_context


class EventSession(OriginalSettlement):
    def __init__(self, args, out):
        self.args, self.out = args,Path(out)
        self.actor,self.critic = heads(args.seed,active_fields(),mode_prior())
        ck = None
        if args.weights:
            ck = torch.load(args.weights,map_location="cpu",weights_only=True)
            if (ck["method"],ck["seed"],ck["version"])!=(args.method,args.seed,args.version):
                raise ValueError("Checkpoint method, seed or on-policy version mismatch")
            self.actor.load_state_dict(ck["actor"])
            self.critic.load_state_dict(ck["critic"])
        self.actor.eval()
        self.critic.eval()
        source_rng = None if ck is None else ck["rng"]["explore-"+args.case]
        previous = getattr(args,"rng_start",None)
        if previous is not None:
            source_rng = torch.load(previous,map_location="cpu",weights_only=True)
        self.rng = rng(args.seed,"explore-"+args.case,source_rng)
        self.actor_sha = weight_digest(self.actor)
        self.pending,self.last_start,self.obs_prior = None,None,None
        self.requests,self.cut,self.last_mode = 0,0,-1
        self.rows = []
        self.finished = False
        self.branch = json.loads(args.branch.read_text()) if getattr(args,"branch",None) else None
        self.branch_started_s = None

    def state(self, ctl,t,mission,mq,grf):
        core=controller_state(ctl,t,mission,mq,grf)
        prev = np.zeros(self.actor.modes)
        if self.last_mode>=0:
            prev[self.last_mode] = 1.
        elapsed = 0. if self.last_start is None else t-self.last_start
        xy=ctl.w62_target_xy
        target=np.r_[np.asarray(xy),1.] if xy is not None else np.zeros(3)
        return torch.tensor(np.r_[core,target,prev,elapsed,admissible(ctl,self.last_mode)],dtype=torch.float32)

    @torch.no_grad()
    def decide(self,ctl,t,mission,mq,grf):
        obs = self.state(ctl,t,mission,mq,grf)
        now = ctl.w59_joint.snapshot(t,mission)
        self.settle(now,obs,"ongoing")
        if len(self.rows)>=self.args.quota:
            self.finished=True
            return None,None
        self.obs_prior=obs
        lp,mu=self.actor(obs[None])
        number=self.requests
        rng_hash=hashlib.sha256(self.rng.get_state().numpy().tobytes()).hexdigest()
        if self.branch is not None:
            actions=self.branch["prefix"]
            if number<len(actions):
                prefix=actions[number]
                if abs(t-prefix["start_s"])>1.e-9:
                    raise ValueError("Replayed prefix has a different event time")
                mode,raw=prefix["mode"],torch.tensor(prefix["raw"])
            elif number==len(actions):
                target=self.branch["selected"]
                observed_sha=hashlib.sha256(obs.numpy().tobytes()).hexdigest()
                expected_sha=hashlib.sha256(np.asarray(target["obs"],np.float32).tobytes()).hexdigest()
                if abs(t-target["start_s"])>1.e-9 or observed_sha!=expected_sha:
                    raise ValueError(f"Paired response starts from a different state at {t}")
                mode,raw=self.branch["mode"],torch.tensor(self.branch["raw"],dtype=mu.dtype)
                self.branch_started_s=t
            else:
                mode,raw=0,torch.zeros(self.actor.dims)
        elif self.args.role=="train":
            mode=int(torch.multinomial(lp[0].exp(),1,generator=self.rng))
            raw=mu[0,mode]+SIGMA*torch.randn(self.actor.dims,generator=self.rng)
        elif self.args.role=="development":
            target=self.args.variant.split(":")
            chosen=int(target[0])
            mode=chosen if obs[-self.actor.modes+chosen]>.5 else 0
            raw=torch.full((self.actor.dims,),float(target[1]) if len(target)>1 else 0.)
        elif self.args.variant=="fixed":
            mode,raw=2,torch.zeros(self.actor.dims)
        else:
            mode=int(lp[0].argmax())
            raw=mu[0,mode]
        if obs[-self.actor.modes+mode]<.5:
            raise ValueError("Requested mode outside the common executable mask")
        raw=raw*self.actor.active[mode]
        command=action_map(mode,raw.numpy())
        row=dict(event_id=f"{self.out.name}/{number:05d}",attempt=self.out.name,position=self.args.offset+len(self.rows),
            method=self.args.method,role=self.args.role,seed=self.args.seed,version=self.args.version,case=self.args.case,
            episode=self.args.episode,start_s=float(t),mode=mode,raw=raw.tolist(),issued_action=np.asarray(command).tolist(),
            obs=obs.tolist(),oldlog=lp[0].tolist(),oldmean=mu[0].tolist(),
            logp=float(self.actor.logp(lp,mu,torch.tensor([mode]),raw[None])[0]),value=float(self.critic(obs)),
            actor_sha=self.actor_sha,rng_state_sha256=rng_hash,response_context=nominal_context(ctl,mq))
        self.pending=row,now.copy()
        self.requests+=1
        append(self.out/"requests.jsonl",{k:row[k] for k in ("event_id","start_s","mode","raw","issued_action","rng_state_sha256")})
        self.last_start,self.last_mode=t,mode
        return mode,command

