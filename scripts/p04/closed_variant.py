"""Matched CL-00 variants. Reuse the native trace and temporal9 shadow, never replay a baseline."""
import hashlib
import os
import sys
import types
from pathlib import Path
import numpy as np
import torch
from p04 import closed_joint as joint,closed_native as cl,native_p1 as p
from p02x.resident import POOL
from p03.f_clock import require,sha
from w62.motion.world import read,save

CARD=cl.CARD
SHADOW='shadow'
PREP='learned_transfer'
PPO='ppo_prep'
CHANNELS=('median','lo','hi','contact_prob','sustained_prob','ready')


def verified_training(method,seed):
    require(method in ('temporal9','teacher','distill') and seed==7651,'registered variant')
    tag='FT' if method=='temporal9' else 'MF'
    key=f'P04-dev-{tag}-{method}-{seed}'
    lease=read(POOL/'jobs'/(key+'.json'))
    require(lease['job']==key and lease['state']=='ended' and lease['exit_code']==0,'training incomplete')
    d=Path(lease['runtime'])/'work/p04'/key
    rec=read(d/'receipt.json')
    require(rec['id']==key and rec['ok'] and rec['training_complete'] and rec['evaluation_complete']
            and rec['roundtrip'] and rec['method']==method and rec['seed']==seed
            and rec['checkpoint']==sha(d/'weights.pt') and rec['scores_sha256']==sha(d/'scores.json')
            and rec['optimizer_steps']==(3072 if tag=='FT' else 4096),'training identity')
    return dict(id=key,weight_sha=rec['checkpoint'],receipt_sha=sha(d/'receipt.json'),source=rec['source'])


def design(method,seed):
    trained=verified_training(method,seed)
    reference,prior=cl.source('P04-dev-CLshadowR-00')
    native=reference/(CARD+'-native')
    base=prior['rows'][native.name]
    require(base['completed'] and base['clock_sha256']==sha(native/'signals.npz')
            and base['feedback_sha256']==sha(native/'feedback.npz'),'native baseline')
    old_shadow=None
    if method=='temporal9':
        source,info=cl.source('P04-dev-CLshadowR-T9-00')
        old_shadow=source/(CARD+'-shadow')
        saved=info['rows'][old_shadow.name]
        require(read(source/'parent.json')['stamp']==read(reference/'parent.json')['stamp'] and
                saved['completed'] and saved['model']['binding']['weight_sha']==trained['weight_sha']
                and saved['feedback_sha256']==sha(old_shadow/'feedback.npz')
                and saved['clock_sha256']==sha(old_shadow/'signals.npz') and
                cl.compare(native,old_shadow,saved['ticks'])['passed'],'existing shadow not equivalent')
    arms=(PREP,PPO) if old_shadow else (SHADOW,PREP,PPO)
    spec=p.design(0)
    spec.update(specimen=807100,seed=807200,group='CLvariant',protocol=f'P04-dev-CLvariant-{method}-{seed}',
         cards={CARD:250},arms=arms,require_moving_prior=True,policy_seed=6201,model_seed=seed,
         method=method,training=trained,reference=str(reference),matched_shadow=str(old_shadow) if old_shadow else None,
         reference_sha=sha(reference/'result.json'),native_sha=sha(native/'result.json'),
         action='WBC differential force preparation while blocked and uncommitted. PPO arm also replaces '
                'actor vertical-force columns only. Retain true native gates, no extra veto.',
         arm_contracts={SHADOW:('fixed','native',method,False,False),
                        PREP:('fixed','native',method,True,False),
                        PPO:('ppo','median_z',method,True,False)})
    return spec


class Variant(joint.Joint):
    def begin_tick(self,w):
        if self.engine is not None:
            # Capture the actual values presented to the estimator before staging this tick.
            self.input_frames.append(self.engine.window.copy())
            self.input_pd.append(self.engine.pd.copy())
        super().begin_tick(w)


def configure(w,spec,card,arm,tr,a,b):
    # Keep the published CLjoint PPO path and controls unchanged. No global changes to another module.
    namespace=dict(vars(joint),ARMS=spec['arm_contracts'])
    evaluate=types.FunctionType(joint.evaluate.__code__,namespace)
    namespace['evaluate']=evaluate
    attach=types.FunctionType(joint.configure.__code__,namespace)
    original=attach(w,spec,card,arm,tr,a,b)
    require(original is evaluate and w.ctl.engine.binding['weight_sha']==spec['training']['weight_sha'],
            'model or branch mismatch')
    w.ctl.input_frames=[]
    w.ctl.input_pd=[]

    def finish(world,spec,doc,raw,tr,omega,ctrl,soft,hard):
        result=original(world,spec,doc,raw,tr,omega,ctrl,soft,hard)
        result['feedback_input']=check_inputs(world,doc,ctrl)
        return result
    return finish


def check_inputs(w,doc,ctrl):
    from force_data import sensor_history
    c=w.ctl
    with np.load(w.out/'trajectory.npz',allow_pickle=False) as samples:
        plant=samples['control']
    n=len(plant)
    if not n:
        return dict(verified=0,attempted=len(c.input_frames))
    require(len(c.input_frames)>=n and len(ctrl)>=n and np.array_equal(
            np.rint(plant[:,0]*500),doc['window'][0]+np.arange(n)),'control observation rows')
    actual=np.vstack((w.closed_history[:,:50],plant[:,:50]))
    x,pd,_=sensor_history(actual[:,8:20],actual[:,26:38],actual[:,38:50],actual[:,23:26])
    first=len(w.closed_history)
    obs=np.asarray(c.input_frames[:n])
    prior=np.asarray(c.input_pd[:n])
    history=c.engine.length
    ticks=first+np.arange(n)
    require(np.array_equal(obs,x[ticks[:,None]+np.arange(-history,0)])
            and np.array_equal(plant[:,38:50],ctrl[:n].astype('f'))
            and c.ready_mask[:n].all(),'live causal observation or command mismatch')
    expected=pd[ticks] if history==65 else np.zeros_like(prior)
    require(np.allclose(prior,expected,atol=1.e-5,rtol=1.e-6),'online PD disagreement')
    return dict(verified=n,attempted=len(c.input_frames),history=history,initial=first,
                newest_observation_offset=-1,newest_command_offset=-2,
                input_sha=hashlib.sha256(obs.tobytes()).hexdigest(),
                pd_sha=hashlib.sha256(prior.tobytes()).hexdigest(),
                pd_max_error_N=float(abs(prior-expected).max()))


def divergence(left,right):
    n=min(len(left),len(right))
    if not n:
        return dict(n=0,first=None)
    delta=abs(left[:n].astype(float)-right[:n].astype(float)).reshape(n,-1).max(1)
    ids=np.flatnonzero(delta>0.)
    return dict(n=n,first=int(ids[0]) if len(ids) else None,
                first_max=float(delta[ids[0]]) if len(ids) else 0.,max_abs=float(delta.max()))


def activation(folder,shadow,row):
    """Separate the first WBC rewrite from the first estimate changed by the new control."""
    with np.load(folder/'feedback.npz') as fx,np.load(shadow/'feedback.npz') as fy:
        med=fx['median'];reference=fy['median']
    with np.load(folder/'signals.npz') as x,np.load(shadow/'signals.npz') as y:
        d={k:divergence(x[k],y[k]) for k in ('applied_ctrl','measured','raw_fz')}
    with np.load(folder/'trajectory.npz') as x,np.load(shadow/'trajectory.npz') as y:
        for k,s in [('joint',slice(8,20)),('rate',slice(26,38)),('gyro',slice(23,26))]:
            d[k]=divergence(x['control'][:,s],y['control'][:,s])
    d['median']=divergence(med,reference)
    require(sha(folder/'transfer.npz')==row['transfer']['artifact_sha'],'transfer digest')
    with np.load(folder/'transfer.npz') as z:
        rows=z['rows']
        require(z['applied_mask'].all() and len(rows)==row['transfer']['mapped_verified'],'transfer writes')
    if not len(rows):
        return dict(differences=d,active=False)
    idx=rows[:,0].astype(int)-row['window'][0]
    pair=rows[:,1:3].astype(int)
    pred=med[idx[:,None],pair]
    old=reference[idx[:,None],pair]
    require(np.array_equal(pred,rows[:,3:5]),'wrong forecast consumed')
    fixed=.25*((rows[:,5]-rows[:,6])-(old[:,0]-old[:,1]))
    fixed=np.clip(fixed,rows[:,8],rows[:,9])
    # Compare only live, applied nonzero edits. Abstentions may arise from an original bound.
    active=abs(rows[:,10])>1.e-12
    change=rows[:,10]-fixed
    first=np.flatnonzero(active&(abs(change)>1.e-12))
    first_u=d['applied_ctrl']['first']
    first_est=d['median']['first']
    if first_u is not None and first_est is not None:
        require(first_est>=first_u+2,'estimator changed before its available inputs')
    return dict(differences=d,active=bool(active.any() and first_u is not None),
          first_u_tick=None if first_u is None else row['window'][0]+first_u,
          first_median_tick=None if first_est is None else row['window'][0]+first_est,
          returned_ticks=len(first),first_return_tick=int(rows[first[0],0]) if len(first) else None,
          first_return_delta_N=float(change[first[0]]) if len(first) else None,
          scope='Keep the current branch pre-edit request and constraints fixed, substitute shadow estimates '
                'in the differential correction only. Actual traces remain unchanged. raw_fz uses 0.2 ms endpoints.')


def verify(status,path,arm,card,row):
    spec=status['spec']
    folder=path/(card+'-'+arm)
    base=Path(spec['reference'])/(card+'-native')
    shadow=Path(spec['matched_shadow']) if spec['matched_shadow'] else path/(card+'-shadow')
    check=status['checks']
    if not row.get('completed'):
        return 'incomplete_trajectory'
    if not row.get('hard') or row['hard']['bad_ticks'] or row.get('input_margin_rad',-1.)<0:
        return 'constraint_failure'
    if row.get('hold_violation') or row.get('vetoed') or row.get('unbound_lift_ticks'):
        return 'permission_mismatch'
    require(row['feedback_input']['verified']==row['ticks']==2250 and row['steps']==22500
            and row['model']['binding']['weight_sha']==spec['training']['weight_sha']
            and row['clock_sha256']==sha(folder/'signals.npz')
            and row['feedback_sha256']==sha(folder/'feedback.npz')
            and row['consumption_sha256']==sha(folder/'consumption.json'),'live trace or predictor drift')
    if arm==SHADOW:
        check[folder.name]=cl.compare(base,folder,row['ticks'])
        if not check[folder.name]['passed']:
            return 'shadow_divergence'
        return
    prior=read(shadow/'result.json')
    require(prior['model']['binding']['weight_sha']==spec['training']['weight_sha']
            and sha(shadow/'feedback.npz')==prior['feedback_sha256'],'wrong shadow')
    changed=row['transfer']['first_nonzero']
    ucut=row['ticks'] if changed is None else changed-row['window'][0]
    require(0<=ucut<=row['ticks'],'reference change time')
    target=shadow
    cut=ucut
    if arm==PPO:
        if not row['b0_count'] or row['policy_force_verified']!=row['b0_count']:
            return 'policy_not_consumed'
        target=path/(card+'-'+PREP)
        cut=row['first_policy_tick']-row['window'][0]
        require(cut>=spec['cards'][card] and cut<row['ticks'],'policy issued during hold')
        require(sha(folder/'policy.json')==row['hybrid_rl']['log_sha256'],'policy log')
        with np.load(target/'transfer.npz') as a,np.load(folder/'transfer.npz') as b:
            require(all(np.array_equal(a[k],b[k]) for k in ('rows','mapped','applied_mask')),
                    'pre-policy reference divergence')
    match=cl.compare(target,folder,cut)
    with np.load(target/'feedback.npz') as a,np.load(folder/'feedback.npz') as b:
        same=all(np.array_equal(a[k][:cut+1],b[k][:cut+1]) for k in CHANNELS)
    match.update(comparator=target.name,controller_inputs_same_through_intervention=same)
    check[folder.name]=match
    if not match['passed'] or not same:
        return 'common_prefix_failure'
    status.setdefault('activation',{})[arm]=activation(folder,shadow,row)
    if arm==PPO:
        with np.load(target/'signals.npz') as a,np.load(folder/'signals.npz') as b:
            status['activation'][arm]['vs_fixed_prep']=divergence(a['applied_ctrl'],b['applied_ctrl'])
    # A null intervention is an observed result. Do not drop its matched PPO comparison.
    save(path/'status.json',status)


def run(method,seed):
    require(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'W61 lease')
    torch.set_num_threads(1)
    spec=design(method,seed)
    out=p.OUT/spec['protocol']
    require((out.with_suffix('.issued')).is_file(),'unissued identity')
    out.mkdir(parents=True,exist_ok=False)
    result=p.execute(spec,out,control=Variant,configure=configure,select=cl.select,verify=verify)
    result.update(id=out.name,unissued=result['planned']-len(result['rows']),driver_sha=sha(Path(__file__)),
                  joint_source=sha(Path(joint.__file__)),native_source=sha(Path(cl.__file__)))
    if (out/'parent.json').exists():
        require(read(out/'parent.json')['stamp']==read(Path(spec['reference'])/'parent.json')['stamp'],
                'parent state changed')
    save(out/'status.json',result)
    save(out/'result.json',result)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
