"""Consume held-out predicted response operators in the exact frozen native score/trust update."""
import time
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector
from w62.learning.actions import active_fields,mode_prior
from w62.learning.policy import heads
from w62.learning.update import LocalResponse,policy_step
from w62.learning.gpu_response.paths import RAW,read,digest


def evaluate(d,indices,anchors,predicted):
    out={}
    for a in anchors:
        name=a["head"];v=a["v"];key=name+f"/v{v:03d}";native=a["measurement"]
        file=RAW/name/f"policy-{v:03d}.pt";nextfile=RAW/name/f"policy-{v+1:03d}.pt"
        before=torch.load(file,map_location="cpu",weights_only=True);after=torch.load(nextfile,map_location="cpu",weights_only=True)
        seed=int(name[-4:]);low,high=indices[name,v];s=slice(low,high)
        obs,adv,lp,mu,logp,mode,raw=(torch.tensor(d[n][s]) for n in ("obs","advantage","oldlp","oldmu","oldlogp","mode","raw"))
        adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        base,_=heads(seed,active_fields(),mode_prior());base.load_state_dict(before["actor"])
        origin=parameters_to_vector(base.parameters()).detach().clone()
        measured=LocalResponse(base,native)
        actual,_=heads(seed,active_fields(),mode_prior());actual.load_state_dict(after["actor"])
        realized=parameters_to_vector(actual.parameters()).detach()-origin
        with torch.no_grad():
            lp0,mu0=base(obs);frozen_log=base.logp(lp0,mu0,mode,raw)
        if not torch.allclose(frozen_log,logp,rtol=1e-5,atol=2e-5):raise ValueError("Original physical score does not match the frozen actor")
        rows={}
        for kind in ("archived_update","measured_refit","Fisher","nominal","held","state","action"):
            actor,_=heads(seed,active_fields(),mode_prior())
            started=time.perf_counter()
            if kind=="archived_update":
                actor.load_state_dict(after["actor"]);accepted=None;predicted_metric=None
            else:
                actor.load_state_dict(before["actor"])
                response=native if kind=="measured_refit" else None if kind=="Fisher" else dict(
                    kind="W62-E-GPU/"+kind,obs=native["obs"],modes=predicted[key][kind],event_id=native["event_id"])
                step=policy_step(actor,None,obs,adv,(lp,mu,logp),mode,raw,
                    "E-Fisher" if kind=="Fisher" else "E-exec",None,response)
                accepted=step["accepted_actor_steps"];predicted_metric=step.get("local_response_change")
            with torch.no_grad():
                end=parameters_to_vector(actor.parameters()).detach()-origin
                l,m=actor(obs);kl=float(actor.kl(lp,mu,l,m))
                obj=float(((actor.logp(l,m,mode,raw)-logp).exp()*adv).mean())
                diff=float(measured.deviation(actor))
                norm=float(end.norm());actual_norm=float(realized.norm())
                cosine=float(torch.dot(end,realized)/(end.norm()*realized.norm())) if norm>0 and actual_norm>0 else None
            rows[kind]=dict(accepted=accepted,parameter_step_norm=norm,norm_difference_from_archived_step=float((end-realized).norm()),
                direction_cosine_to_archived=cosine,estimated_local_response=predicted_metric,
                measured_local_response_deviation=diff,within_original_response_budget=bool(diff<=.5),
                measured_finite_KL=kl,on_policy_surrogate=obj,elapsed_cpu_wall_s=time.perf_counter()-started)
        out[key]=dict(seed=seed,version=v,case=native["case"],source_event=native["event_id"],genuine_training_batch_events=len(obs),
            checkpoint_before_sha256=digest(file),checkpoint_after_sha256=digest(nextfile),claims="Development optimizer replay; zero policy steps committed to formal training.",updates=rows)
    return out

