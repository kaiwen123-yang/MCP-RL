"""Five matched optimizers on closed event-time transitions and a measured local response."""
from copy import deepcopy
import math
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from w62.learning.policy import SPEC

OPT = SPEC["optimizer"]


def advantages(streams):
    adv, returns = [], []
    for rows in streams:
        vals = np.zeros(len(rows),np.float64)
        carry = 0.
        for i in range(len(rows)-1,-1,-1):
            row = rows[i]
            dt = row["dt_s"]/.5
            gamma = SPEC["discount_per_0_5s"]**dt
            lam = SPEC["gae_lambda_per_0_5s"]**dt
            linked = (i+1<len(rows) and rows[i+1]["attempt"]==row["attempt"]
                      and not row["truncated"] and not row["terminated"])
            delta = row["reward"] - row["value"] + gamma * row["next_value"] * (not row["terminated"])
            carry = delta + (gamma*lam*carry if linked else 0.)
            vals[i] = carry
        adv.extend(vals)
        returns.extend(vals + [r["value"] for r in rows])
    return torch.tensor(adv,dtype=torch.float32),torch.tensor(returns,dtype=torch.float32)


class LocalResponse:
    """One physical state, all eligible mixture modes, a measured within-mode direction per mode."""
    def __init__(self, actor, sample):
        self.obs = torch.tensor(sample["obs"],dtype=torch.float32)[None]
        self.ids = torch.tensor([r["mode"] for r in sample["modes"]],dtype=torch.long)
        self.base = torch.tensor([r["response_midpoint"] for r in sample["modes"]],dtype=torch.float32)
        self.slope = torch.tensor([r["response_slope"] for r in sample["modes"]],dtype=torch.float32)
        self.direction = torch.tensor([r["direction"] for r in sample["modes"]],dtype=torch.float32)
        with torch.no_grad():
            logits, mu = actor(self.obs)
            self.center = mu[0,self.ids]
            masses = logits[0,self.ids].exp()
            self.mean = (masses[:,None]*self.base).sum(0)
            self.start = self.embed(logits,self.base)

    def embed(self, logits, values):
        rootp = (.5*logits[0,self.ids]).exp()[:,None]
        return torch.cat([rootp,(values-self.mean)*rootp],dim=1)

    def deviation(self, actor):
        lp, mu = actor(self.obs)
        ds = ((mu[0,self.ids]-self.center)*self.direction).sum(-1)
        return .5*(self.embed(lp,self.base+ds[:,None]*self.slope)-self.start).square().sum()


def flatgrad(loss, params, graph=False):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,create_graph=graph,retain_graph=True)])


def policy_step(actor, actopt, obs, adv, old, mode, raw, method, permutation_rng, response):
    oldlp, oldmu, chosen = old

    def law():
        lp, mu = actor(obs)
        ratio = (actor.logp(lp,mu,mode,raw)-chosen).exp()
        return (ratio*adv).mean(),actor.kl(oldlp,oldmu,lp,mu)

    accepted,proposed,info = 0,0,{}
    if method in ("PPO","SPO"):
        for epoch in range(OPT["epochs"]):
            for ids in torch.randperm(len(obs),generator=permutation_rng).split(OPT["minibatch"]):
                lp, mu = actor(obs[ids])
                ratio = (actor.logp(lp,mu,mode[ids],raw[ids])-chosen[ids]).exp()
                eps = OPT["epsilon"]
                if method=="PPO":
                    score = torch.minimum(ratio*adv[ids],ratio.clamp(1-eps,1+eps)*adv[ids])
                else:
                    score = ratio*adv[ids] - (ratio-1.).square()*adv[ids].abs()/(2*eps)
                saved, state = deepcopy(actor.state_dict()),deepcopy(actopt.state_dict())
                actopt.zero_grad()
                (-score.mean()).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),OPT["max_grad_norm"],error_if_nonfinite=True)
                actopt.step()
                proposed += 1
                with torch.no_grad():
                    _, kl = law()
                if not torch.isfinite(kl) or kl>OPT["kl_max"]:
                    actor.load_state_dict(saved)
                    actopt.load_state_dict(state)
                    break
                accepted += 1
            else:
                continue
            break
    else:
        from w61.learning.update import conjugate
        geometry = LocalResponse(actor,response) if method in ("E-nominal","E-exec") else None
        params = list(actor.parameters())
        start = parameters_to_vector(params).detach().clone()
        obj, kl = law()
        g = flatgrad(obj,params).detach()
        fisher = flatgrad(kl,params,True)
        geom = flatgrad(geometry.deviation(actor),params,True) if geometry else None

        def f(v):
            return flatgrad(fisher.dot(v),params).detach()

        def c(v):
            return flatgrad(geom.dot(v),params).detach() if geometry else torch.zeros_like(v)

        info["natural_directions"] = []
        best_gain = -math.inf
        for multiplier in OPT["multipliers"] if geometry else [0.]:
            weight = 1.+multiplier if geometry else 0.
            v, it, residual = conjugate(lambda d:f(d)+weight*c(d)+OPT["damping"]*d, g)
            qf, qc = max(float(v@f(v)),1.e-20),max(float(v@c(v)),1.e-20)
            scale = math.sqrt(2*OPT["kl_max"]/qf)
            if geometry:
                scale = min(scale,math.sqrt(2*OPT["response_budget"]/qc))
            gain = float(g@(scale*v))
            info["natural_directions"].append(dict(weight=weight,gain=gain,iterations=it,residual=residual,
                                                 fisher_quadratic=qf,response_quadratic=qc))
            if gain>best_gain:
                best_gain, delta = gain,scale*v
        for backtrack in range(OPT["backtracks"]):
            proposed += 1
            vector_to_parameters(start+(0.5**backtrack)*delta,params)
            with torch.no_grad():
                now,testkl = law()
                change = float(geometry.deviation(actor)) if geometry else 0.
            if torch.isfinite(now) and float(now)>float(obj.detach()) and testkl<=OPT["kl_max"] and change<=OPT["response_budget"]:
                accepted=1
                info.update(scale=0.5**backtrack,local_response_change=change)
                break
        if not accepted:
            vector_to_parameters(start,params)
        if geometry:
            info["response_event"]=response["event_id"]
            info["direction_norms"]=[float(x.norm()) for x in geometry.slope]
            info["response_source"]=response["kind"]
    with torch.no_grad():
        objective, kl = law()
    return dict(proposed_actor_steps=proposed,accepted_actor_steps=accepted,kl=float(kl),
                surrogate=float(objective),**info)


def update(actor, critic, actopt, critopt, streams, method, actor_rng, critic_rng, response=None):
    started = time.perf_counter()
    rows = [r for stream in streams for r in stream]
    if len({r["event_id"] for r in rows})!=len(rows):
        raise ValueError("A closed transition occurs twice")
    def tensor(field):
        return torch.tensor([r[field] for r in rows],dtype=torch.float32)
    obs, raw = tensor("obs"),tensor("raw")
    mode = torch.tensor([r["mode"] for r in rows])
    old = tensor("oldlog"),tensor("oldmean"),tensor("logp")
    with torch.no_grad():
        lp,mu = actor(obs)
        if not torch.allclose(actor.logp(lp,mu,mode,raw),old[2],rtol=1e-5,atol=2e-5):
            raise ValueError("Collector actions do not reproduce the frozen actor law")
    adv, ret = advantages(streams)
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1.e-8)
    if method in ("E-exec","E-nominal") and (not response or response["status"]!="complete"):
        raise ValueError("Incomplete registered response for geometry update")
    info = policy_step(actor,actopt,obs,adv,old,mode,raw,method,actor_rng,response)
    losses = []
    for epoch in range(OPT["epochs"]):
        for ids in torch.randperm(len(rows),generator=critic_rng).split(OPT["minibatch"]):
            loss = (critic(obs[ids])-ret[ids]).square().mean()
            critopt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(),OPT["max_grad_norm"],error_if_nonfinite=True)
            critopt.step()
            losses.append(float(loss.detach()))
    return dict(**info,distinct_real_used=len(rows),critic_updates=len(losses),
                critic_mse=float(np.mean(losses)),imagined=0,
                original_reward_mean=float(np.mean([r["reward"] for r in rows])),
                optimizer_wall_s=time.perf_counter()-started)

