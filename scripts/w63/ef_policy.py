"""Four legal contact options, masked mixed policy, real variable-duration transitions."""
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from w62.learning.policy import MixedPolicy, Critic, SIGMA, network
from w63.ef_cost import CONFIG, settle
from w63.ef_generation import validate_checkpoint

ACTIVE=np.array([[0,1,1],[0,1,1],[1,0,0],[0,1,1]],np.float32)
NS=4*3+4+4*3+2+3+4+3+4+4
PRIOR=[.32,.24,.12,.32]

class Actor(MixedPolicy):
    def __init__(self):
        nn.Module.__init__(self)
        self.register_buffer('active',torch.tensor(ACTIVE))
        self.modes,self.dims=ACTIVE.shape
        self.inputs=NS
        self.net=network(NS,4*(1+3))
        with torch.no_grad(): self.net[-1].bias[:4].copy_(torch.tensor(PRIOR).log())

def heads(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed); return Actor(),Critic(NS)

def action(mode,raw):
    z=np.tanh(np.asarray(raw))
    return int(mode),float(.05+5.975*(1+z[0])) if mode==2 else 0.,(np.zeros(2) if mode==2 else z[1:]*[.022,.015]).tolist()

def obs(ctx):
    feet=np.asarray(ctx['feet']);body=np.asarray(ctx['body_xy']);target=ctx['target'];now=ctx['t']
    age=0. if target is None else now-target['t_reg']
    release=None if target is None else target['release_s']
    tg=[0,0,0,0] if target is None else [*(np.asarray(target['xy'])-body),age/12,1.]
    env=[float(ctx['progress_m'])/.7,float(ctx['elapsed_s'])/24,0. if release is None else (now-release)/12]
    pair=np.zeros(4); pair[np.asarray(ctx['pending_pair'],dtype=int)]=1.
    return torch.tensor(np.r_[(feet-np.r_[body,0]).ravel(),np.asarray(ctx['fz'])/40,
                               np.asarray(ctx['velocity']).ravel(),body,np.asarray(ctx['v_ref']),
                               tg,env,pair,ctx['mask']],dtype=torch.float32)

class SamplingPolicy:
    def __init__(self,actor,critic,rng,attempt,greedy=False,entropy=True):
        self.actor,self.critic,self.rng=actor,critic,rng
        self.attempt,self.greedy,self.entropy=attempt,greedy,entropy
        self.rows=[]; self.pending=None; self.latest=None
        self.sink=self.recovery=self.route=0.;self.last_obs=None;self.last_t=None;self.home=None
        self.first_override=None

    def bind(self,w):
        self.world=w
        self.home=np.asarray(w.mission.home).copy() if w.mission.home is not None else w.data.qpos[:2].copy()
        self.last_t=None;self.last_obs=None

    def observe(self,c):
        now=float(c['t'])
        t=self.last_t;prev=self.last_obs
        if t is not None and now<t: raise ValueError('Physical time reversed')
        if t is not None:
            dt=now-t
            self.sink+=dt*max(0.,float(prev['sinkage_m']))
            # Only differences across adjacent, identifiably observed free-surface heights.
            if prev['recovery_m'] is not None and c['recovery_m'] is not None:
                self.recovery+=float(c['recovery_m']-prev['recovery_m'])
            self.route+=(c['body_xy'][0]-prev['body_xy'][0])*(-1 if prev['phase']=='return' else 1)
        self.last_obs=copy.deepcopy(c);self.last_t=now
        home_error=np.linalg.norm(np.asarray(c['body_xy'])-self.home)
        potential=-home_error/.7 if c['phase']=='return' else -.5*max(0.,.7-c['progress_m'])/.7
        self.latest=dict(t=now,work=float(c['abs_work_J']),slip=float(c['slip_m']),route=self.route,
                         sink=self.sink,recovery=self.recovery,potential=float(potential))

    def close(self,terminal,success,sv):
        if self.pending is None:return
        row,old=self.pending
        if self.latest['t']<=old['t']:return
        terms=settle(old,self.latest,terminal,success)
        dt=self.latest['t']-old['t']
        bonus=(-CONFIG['entropy_coefficient']*row['oldlog'][row['mode']]*dt/.5 if self.entropy else 0.)
        row.update(reward=sum(terms.values())+bonus,physical_reward_terms=terms,entropy_return=bonus,
                   dt_s=dt,end_s=self.latest['t'],next_value=0. if terminal else sv,
                   terminated=terminal,truncated=False)
        self.rows.append(row);self.pending=None

    @torch.no_grad()
    def __call__(self,c):
        self.observe(c)
        z=obs(c);v=float(self.critic(z));self.close(False,False,v)
        lp,mu=self.actor(z[None])
        mode=int(lp[0].argmax()) if self.greedy else int(torch.multinomial(lp[0].exp(),1,generator=self.rng))
        raw=mu[0,mode] if self.greedy else mu[0,mode]+SIGMA*torch.randn(3,generator=self.rng)
        raw=raw*self.actor.active[mode]
        if self.first_override is not None and not self.rows and self.pending is None:
            mode,vals=self.first_override
            raw=torch.tensor(vals,dtype=torch.float32)
        req=action(mode,raw.numpy())
        row=dict(attempt=self.attempt,event_id=f'{self.attempt}/{len(self.rows):05d}',mode=mode,raw=raw.tolist(),
                 obs=z.tolist(),oldlog=lp[0].tolist(),oldmean=mu[0].tolist(),
                 logp=float(self.actor.logp(lp,mu,torch.tensor([mode]),raw[None])[0]),
                 value=v,start_s=self.latest['t'],issued=req,legal=np.asarray(c['mask']).tolist(),
                 public_target=c['target'],position=len(self.rows))
        self.pending=(row,self.latest.copy())
        return req

    def finish(self,r):
        if self.pending is None:return
        # Finish at measured endpoint even if a fall landed between two 2 ms feedback ticks.
        self.latest=dict(self.latest,t=float(r['query_end_s']),work=float(r['absolute_work_J']),slip=float(r['slip_m']))
        if self.latest['t']<=self.pending[1]['t']: self.pending=None;return
        self.close(True,r['success'],0.)

def checkpoint(seed,method,folder=None):
    actor,critic=heads(seed)
    oa=torch.optim.Adam(actor.parameters(),lr=3e-4);oc=torch.optim.Adam(critic.parameters(),lr=3e-4)
    if folder is not None:
        ck=torch.load(Path(folder)/'checkpoint.pt',map_location='cpu',weights_only=True)
        validate_checkpoint(ck)
        if (ck['method'],ck['seed'])!=(method,seed): raise ValueError('Head identity mismatch')
        actor.load_state_dict(ck['actor']);critic.load_state_dict(ck['critic'])
        oa.load_state_dict(ck['actor_optimizer']);oc.load_state_dict(ck['critic_optimizer'])
    return actor,critic,oa,oc
