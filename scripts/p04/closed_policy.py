"""Frozen W62 B0 actors for a single P04 child after the native COW fork.

install(w) after configure has set c.engine and before the first step.
result["hybrid_rl"] = finish(w) in the evaluator, before result.json is written.
No movement, training, file output or monkey patch on import. The installation
only replaces the proposal hook in one existing runner instance. No timeouts.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from s1_w59_model_fields import STATE, NS, PHASES
from s1_w59_planning import controller_state
from w62.learning.policy import heads
from w62.motion.b0 import SPEC, action_map

STUDY = 'w62-e-b0-execution-v1'
REVISION = '93c793039076b7e2b8bb379ece89cb38377a0b08'
SOURCE = Path('/root/autodl-tmp/MCP-RL-w62-learning/work/w62/snapshots') / REVISION[:12]
WEIGHTS = SOURCE/'work/w62/learning'/STUDY
FREEZE = SOURCE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning'/STUDY
METHODS = {n.lower():n for n in ('PPO','SPO','E-Fisher','E-nominal','E-exec')}
PRIOR = [.64,.20,.16]

def _check(ok, msg):
    if not ok:
        raise ValueError('W62 policy: '+msg)

def _sha(data):
    return hashlib.sha256(data).hexdigest()

def _canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()

def _digest(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

def load_actor(seed=6201,method='ppo'):
    tag=str(method).lower().replace('_','-')
    _check(tag in METHODS and seed in (6201,6202,6203),'unknown training head')
    name=f'{tag}-s{seed}'
    path=WEIGHTS/name/'policy-032.pt'
    pin=FREEZE/name/'freeze-08192.json'
    receipt=json.loads(pin.read_bytes())
    identity=(METHODS[tag],int(seed),8192)
    _check((receipt['method'],receipt['seed'],receipt['cumulative_used'])==identity,'freeze identity')
    _check(Path(receipt['checkpoint']).resolve()==path.resolve(),'freeze path')
    raw=path.read_bytes()
    _check(_sha(raw)==receipt['new_checkpoint_sha256'],'checkpoint digest')
    import io
    ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    _check(ck['study']==STUDY and ck['version']==32 and
           (ck['method'],ck['seed'],ck['used'])==identity,'training metadata')
    _check(NS==207 and STATE['measured_force']==slice(61,73),'state layout')
    _check(SPEC==json.loads((SOURCE/'experiments/terrain_memory/w62/motion/b0.json').read_bytes()),'action map changed')
    actor,critic=heads(seed,SPEC['active'],PRIOR)
    actor.load_state_dict(ck['actor'],strict=True)
    critic.load_state_dict(ck['critic'],strict=True)
    _check(actor.inputs==217 and actor.modes==3 and actor.dims==4,'network layout')
    _check(torch.equal(actor.active,torch.tensor(SPEC['active'],dtype=torch.float32)),'action mask')
    _check(_digest(actor)==ck['actor_sha'] and _digest(critic)==ck['critic_sha'],'weights')
    _check(all(torch.isfinite(x).all().item() for x in actor.parameters()),'non-finite weights')
    return actor.eval().requires_grad_(False),dict(study=STUDY,source_revision=REVISION,
        method=ck['method'],seed=ck['seed'],version=ck['version'],used=ck['used'],
        checkpoint=str(path),checkpoint_sha256=_sha(raw),actor_sha256=ck['actor_sha'],
        receipt_sha256=_sha(pin.read_bytes()),b0_sha256=_sha(_canonical(SPEC)),
        trained_in_current_task=False,updates=0,actor_inputs=217,
        fields=SPEC['fields'],modes=SPEC['modes'],inference='CPU float32, deterministic masked argmax and mean')

@torch.no_grad()
def decode(actor,obs):
    _check(obs.shape==(217,) and np.isfinite(obs).all(),'observation')
    lp,mu=actor(torch.as_tensor(obs[None,:],dtype=torch.float32))
    mode=int(lp[0].argmax())
    _check(obs[-3+mode]>.5,'masked action')
    raw=(mu[0,mode]*actor.active[mode]).numpy().copy()
    command=action_map(mode,raw)
    _check(np.isfinite(command).all() and abs(command[0])<=.022 and abs(command[1])<=.015
           and abs(command[2])<=.004 and .05-1e-12<=command[3]<=(.100 if mode==1 else .090)+1e-12,'command bounds')
    _check(mode!=1 or (command[:3]==0).all(),'hold displacement')
    return mode,command,raw,lp[0].exp().tolist()

class FrozenEventPolicy:
    def __init__(self,w,seed,method,force_mode):
        _check(force_mode in ('native','median_z'),'force mode')
        c=w.ctl
        self.w=w
        self.runner=c.w63_runner
        _check(self.runner.w is w and c.w59_joint is w.joint and c.w59_data is w.data,'state binding')
        _check(c.w62_target_xy is None,'P04 must not inherit W62 destination')
        _check(getattr(w.joint,'legal_route',None) is not None,'missing W38 legal_route')
        _check(not self.runner.pending,'inherited queued proposal: wait for original owner')
        _check(force_mode!='median_z' or c.engine is not None,'median_z requires an active force reader')
        self.actor,self.meta=load_actor(seed,method)
        self.force_mode=force_mode
        self.offset=len(c.w62_decisions)
        self.old_events=len(self.runner.events)
        self.events=[]
        self.meta.update(force_mode=force_mode,initial_b0_count=self.offset,
             previous_source='last accepted B0 event from the same live prefix',
             target='P04 no address; mode 2 receives no geometric guidance',
             changed_channels=[] if force_mode=='native' else [63,66,69,72],
             true_force_retained='native gate, loads, contact memory and state; actor uses full native GRF' if force_mode=='native'
             else 'actor still uses XY native GRF; native force also drives contact memory, contact flags and original control',
             command_authority='W62 B0 support choices only; no route-speed, joint-command, ramp or solver override')

    def transfer(self,t,mission,mq,grf,mask):
        w=self.w
        c=w.ctl
        r=self.runner
        _check(not c.r2_blocked and not r.pending,'blocked or already pending')
        _check(c.w62_mode is None or (c.w62_mode==1 and t+1e-10>=c.w62_next_decision),'unconsumed commitment')
        _check(c.w62_target_xy is None and mission.phase in PHASES,'target or phase')
        _check(len(c.w62_decisions)==self.offset+len(self.events),'B0 count changed')
        _check(c.next_liftoff is not None,'missing published timing')
        prior=c.w62_decisions[-1] if c.w62_decisions else None
        last=int(c.w62_previous_mode)
        _check(last==(-1 if prior is None else int(prior['mode'])),'prior mode')
        elapsed=0. if prior is None else float(t-prior['time_s'])
        _check(elapsed>=0.,'prior time')
        expected=np.array([True,last!=1,True])
        _check(np.array_equal(np.asarray(mask,dtype=bool),expected),'B0 mask changed')
        force=np.array(grf,dtype=float,copy=True)
        _check(force.shape==(4,3),'GRF shape')
        if self.force_mode=='median_z':
            j=c.start_tick-c.origin
            _check(c.ready and 0<=j<len(c.ready_mask) and c.ready_mask[j] and round(t*500)==c.start_tick,
                   'missing or stale estimated vertical forces; no fallback to truth')
            force[:,2]=c.outputs['median'][j]
        core=controller_state(c,t,mission,mq,force)
        prev=np.zeros(3)
        if last>=0:prev[last]=1.
        obs=np.r_[core,np.zeros(3),prev,elapsed,expected].astype(np.float32)
        mode,command,raw,prob=decode(self.actor,obs)
        pair=np.asarray(c.next_pair,dtype=int).tolist()
        # W63 event bookkeeping distinguishes WAIT (2) from QUICK (0).
        # The actual B0 mode 1=hold is never interpreted as a foot transfer.
        option=2 if mode==1 else 0
        hold=float(command[3]) if mode==1 else .05
        bias=command[:2].copy()
        t=float(t)
        r.issued=(option,hold,bias)
        r.exposure_count+=int(mode!=0 or np.any(bias))
        r.events.extend([dict(t=t,event='option_issued',option=option,wait_s=hold,
            bias_m=bias.tolist(),mask=[True,False,bool(expected[1]),False],pending_pair=pair,
            target_registered=False,route_speed_m_s=float(mission.route_speed),route_lateral_m=float(mission.lateral),
            origin='frozen_w62_b0',b0_mask=expected.tolist()),
            dict(t=t,event='support_commit',option=option,b0_mode=mode,action=command.tolist(),
            pair=pair,actual_force_N=np.asarray(grf)[:,2].tolist(),origin='frozen_w62_b0')])
        self.events.append(dict(t=t,tick=int(round(t*500)),commit_id=len(c.w62_decisions)+1,
            pair=pair,mode=mode,probability=prob,raw=raw.tolist(),action=command.tolist(),
            delta_vs_quick=[float(v) for v in command-np.asarray(SPEC['transfer_center'])],
            previous=last,elapsed_s=elapsed,actor_force_z_N=force[:,2].tolist(),mask=expected.tolist(),
            obs_sha256=_sha(obs.tobytes()),obs=obs.tolist()))
        return mode,command

def install(w,seed=6201,method='ppo',force_mode='native'):
    """Install only inside a P04 child after the branch has been forked."""
    _check(not hasattr(w,'closed_policy'),'already installed')
    policy=FrozenEventPolicy(w,seed,method,force_mode)
    policy.runner.transfer=policy.transfer
    w.closed_policy=policy
    return policy

def finish(w):
    """Called by the owning experiment during evaluation. Persist one signed log."""
    policy=w.closed_policy
    decisions=w.ctl.w62_decisions[policy.offset:]
    commits=[x for x in policy.runner.events[policy.old_events:] if x['event']=='support_commit']
    _check(len(decisions)==len(policy.events)==len(commits),'decision count')
    for x,d,e in zip(policy.events,decisions,commits):
        _check(x['pair']==d['pair']==e['pair'] and x['mode']==d['mode']==e['b0_mode']
               and x['action']==d['action']==e['action'] and x['t']==d['time_s']==e['t'],'commit mismatch')
    payload=dict(**policy.meta,n=len(decisions),mode_counts=[sum(x['mode']==k for x in policy.events) for k in range(3)],
        events_sha256=_sha(_canonical(policy.events)),n_changed_from_quick=sum(any(abs(v)>1e-9 for v in x['delta_vs_quick'])
            or x['mode']==1 for x in policy.events),adapter_sha256=_sha(Path(__file__).read_bytes()))
    data=_canonical(dict(**payload,events=policy.events))+b'\n'
    with (Path(w.out)/'policy.json').open('xb') as f:f.write(data)
    return dict(**payload,log='policy.json',log_sha256=_sha(data))

