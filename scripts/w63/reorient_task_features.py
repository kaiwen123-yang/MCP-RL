"""Material-aware E observation and fixed F policy readout on native development decisions (zero updates)."""
from pathlib import Path
import copy
import sys
import numpy as np
import torch
from torch import nn

from w62.learning.policy import MixedPolicy,Critic,network
from w62.motion.world import read,save
from w62.material.revisit_data import soft_mask
from w63.ef_policy import NS,ACTIVE,PRIOR,action
from w63.ab_material import CausalMaterialBelief
from w63.ab_native import blocks
from w63.fr_epoch_evidence import replay
from w63.reorient_task import FEATURES,FEATURE_SCALES,MaterialPolicy,MaterialWeights,DirectedRoute,material_options,material_observation,fixed_decision

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'work/w63/jobs';ID='reorient-EF-causal-observations-v1'
VISIBLE=('shared','private_per_foot','reset','age_only')
DIM=NS+4*len(FEATURES)+3


def route_channels(c,home):
    route=DirectedRoute(home)
    returning=c['phase']=='return'
    return np.array([route.remaining(c['body_xy'],returning,c['progress_m'])/route.length,
                     np.linalg.norm(c['body_xy']-route.home)/route.length,float(returning)],np.float32)


class Actor(MixedPolicy):
    def __init__(self):
        nn.Module.__init__(self)
        self.register_buffer('active',torch.tensor(ACTIVE));self.modes,self.dims=ACTIVE.shape
        self.inputs=DIM;self.net=network(DIM,4*(1+3))
        with torch.no_grad():self.net[-1].bias[:4].copy_(torch.tensor(PRIOR).log())


def new_heads(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Actor(),Critic(DIM)


def actor_input(port_features,context,home):
    # MixedPolicy reads the last four channels as the authoritative legal mask.
    return np.r_[port_features[:-4],route_channels(context,home),port_features[-4:]].astype(np.float32)


class CausalActorPolicy(MaterialPolicy):
    """Development inference entry. This class never initializes an optimizer."""
    def __init__(self,actor,visibility,scope):
        super().__init__(visibility,scope)
        self.actor=actor

    def __call__(self,c):
        self.observe(c)
        vector,views=material_observation(self.bank,c)
        z=actor_input(vector,c,self.w.mission.home)
        with torch.inference_mode():
            logp,mu=self.actor(torch.from_numpy(z)[None])
            m=int(torch.argmax(logp[0]))
        self.log.append(dict(t=c['t'],features=z.tolist(),probes=views,mode=m,probability=logp.exp()[0].tolist(),
                             material_version=self.bank.version,provider_version=self.provider.version))
        return action(m,mu[0,m].numpy())


def replay_inputs(src,arm,actor):
    q=src/arm;reg=read(src/'support/registration.json');r=read(q/'result.json');clock=replay(q,r,reg)
    if not clock.get('native_samples'):
        return dict(source=str(src),case=r['case'],eligible=False,reason=clock.get('reason','missing_native_source'),formal_used=0)
    release=clock['flight_confirmation_available_s'];target=reg['observed_footprint'];start=r['query_start_s']
    home=np.asarray(read(src/'support/support-result.json')['home'])[:2]
    with np.load(src/'support/support.npz') as z:
        raw={k:z[k] for k in z};support=[{k:v[i] for k,v in raw.items()} for i in range(len(raw['time']))]
    banks={v:CausalMaterialBelief.from_support(support,visibility=v,target=dict(target)) for v in VISIBLE}
    policy_rows=src/'closed-development-events.json'
    actrows=read(policy_rows) if policy_rows.is_file() else []
    events=[e for e in r['events'] if e['event']=='option_issued']
    # P2 contributes native option geometry at four already-issued decisions; E contributes its
    # recorded complete public features at every closed development decision.
    if actrows:
        by_tick={round(e['start_s']/.0002):e for e in actrows}
    else:
        by_tick={}
        for threshold in (start,release,None if release is None else release+.5,start+11.):
            if threshold is None:continue
            event=next((e for e in events if e['t']>=threshold-1.e-8),None)
            if event:by_tick[round(event['t']/.0002)]=event
    if not by_tick:return dict(source=str(src),case=r['case'],eligible=False,reason='no_issued_decision')
    with np.load(q/'trajectory.npz') as z:state=z['control']
    rows=[];last=float(banks['shared'].time);final_tick=max(by_tick)
    def evaluate(tick,xyz,fz):
        t=tick*.0002;row=by_tick[tick]
        # Only publish a flight determination at or after its causal confirmation.
        pub=dict(target,release_s=release if release is not None and release<=t+1e-9 else None)
        if actrows:
            original=np.asarray(row['obs'],np.float32).copy()
            original[-9]=0. if pub['release_s'] is None else (t-pub['release_s'])/12.
            body=original[28:30];feet=original[:12].reshape(4,3)+np.r_[body,0.]
            pending=np.flatnonzero(original[-8:-4]);mask=original[-4:].astype(bool)
            progress=original[37]*.70
        else:
            ix=int(np.argmin(abs(state[:,0].astype(float)-t)))
            body=state[ix,1:3];feet=xyz
            pending=np.asarray(row['pending_pair']);mask=np.asarray(row['mask'])
            progress=float(state[:ix+1,1].max()-home[0])
        c=dict(t=t,target=pub,feet=feet,pending_pair=pending,mask=mask,
               body_xy=body,progress_m=float(progress),phase='return' if t>=start+11.-1e-8 else 'outbound')
        feature={};values={}
        for v,bank in banks.items():
            bank.target=pub
            options=material_options(bank,c)
            choice,scores=fixed_decision(options,MaterialWeights(),True)
            view=dict(options=options,physical_choice=choice,score_m=scores,asof_s=bank.time)
            if actrows:
                ext=np.asarray([[0. if a[k] is None else float(a[k]) for k in FEATURES] for a in options])
                vec=np.r_[original[:-4],(ext/FEATURE_SCALES).ravel(),original[-4:]].astype(np.float32)
                inp=actor_input(vec,c,home)
                with torch.inference_mode():lp,_=actor(torch.from_numpy(inp)[None])
                view.update(actor_input=inp.tolist(),untrained_actor_probability=lp.exp()[0].tolist())
            values[v]=view
        for scope in ('planner_only','whole_belief_and_provider'):
            feature[scope]={v:dict(planner_version=banks[v].version,provider_version=banks['shared' if scope=='planner_only' else v].version,
                  planner_options_source=v,provider_probe_source='shared' if scope=='planner_only' else v) for v in VISIBLE}
        rows.append(dict(t=t,release_available_s=pub['release_s'],public_mask=mask,views=values,scopes=feature))
    if round(start/.0002) in by_tick:
        with np.load(src/'support/support.npz') as z:
            feet=np.column_stack([z['xy'][-1],z['bottom'][-1]]);fz=z['fz'][-1]
        # Use the acquisition's final completed physical frame for F's initial position.
        mp=sorted((src/'support').glob('material-*.npz'))[-1]
        ap=sorted((src/'support').glob('actuation-*.npz'))[-1]
        with np.load(mp) as z:feet=z['foot'][-1,6:18].reshape(4,3)
        with np.load(ap) as z:fz=z['signal'][-1,27:37:3]
        evaluate(round(start/.0002),feet,fz)
    for ticks,xyz,force in blocks(q):
        for i in np.flatnonzero((ticks%10==0)&(ticks<=final_tick)):
            tick=int(ticks[i]);t=tick*.0002
            if t<=last+1e-8:continue
            observation=dict(time=last,dt=t-last,xy=xyz[i,:,:2],bottom=xyz[i,:,2],soft=soft_mask(xyz[i,:,:2]),fz=force[i])
            for bank in banks.values():bank.observe(observation)
            last=t
            if tick in by_tick:evaluate(tick,xyz[i],force[i])
        if len(ticks) and ticks[-1]>=final_tick:break
    if len(rows)!=len(by_tick):raise ValueError(f'Missing native decision boundaries in {q}: {len(rows)}/{len(by_tick)}')
    return dict(source=str(src),case=r['case'],eligible=True,source_prefix=r['source_prefix_sha256'],actual_query_reason=r['reason'],
                decisions=rows,actor_readouts=bool(actrows),banks={v:dict(fit=x.meta,band_N=x.bands,cache_sizes=[len(k.cells) for k in x.banks])
                for v,x in banks.items()},untrained_actor_only=True,new_robot_steps=0,formal_used=0)


def jobs(root):
    return [dict(id=ID,lane='EF',slots=1,deps=[],scratch_gib=.03,ram_gib=3.,
                 argv=[sys.executable,'-u','-m','w63.reorient_task_features'])]

def main():
    actor,_=new_heads(6301)
    out=STORE/ID;out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for case in 'AB':
        for name,arm in [(f'E-reward-development-{case}','query'),(f'p2-ac-m630801-s63091-{case}','A0C0')]:
            rows.append(replay_inputs(STORE/name,arm,actor))
            save(out/'progress.json',dict(completed=len(rows),source=name))
    summary=[]
    for item in rows:
        if not item.get('eligible'):continue
        decisions=item['decisions'];diffs=[];changed=0
        for d in decisions:
            a=d['views']['shared'];b=d['views']['reset']
            diffs.append(abs(a['options'][0]['depth_at_100N_m']-b['options'][0]['depth_at_100N_m']))
            changed+=int(a['physical_choice']!=b['physical_choice'])
        summary.append(dict(source=item['source'],readouts=len(decisions),shared_reset_greedy_difference=changed,
                            largest_abs_100N_depth_difference_m=max(diffs,default=None),actual_physics_actions_from_replay=0))
    save(out/'receipt.json',dict(id=ID,status='measured_development_replay',sources=rows,summary=summary,
        E_dimension=DIM,public_channels=NS,material_probes_per_option=list(FEATURES),route_channels=['remaining/L','home_error/L','return_phase'],
        fixed_F_parameters=MaterialWeights().__dict__,uncertainty='95th percentile absolute within-support force discrepancy if identified. Missing band carries an explicit indicator; independent coverage unestablished.',
        domain='native force-inverse queries on published causal normal spectra; old E-A registration remains ineligible',
        new_physics_steps=0,new_training_samples=0,new_policy_updates=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
if __name__=='__main__':main()
