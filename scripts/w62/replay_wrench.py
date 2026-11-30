"""Recover weighted moment arms at the five W61 inverse failures from the retained native state."""
import json
from pathlib import Path
import sys
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from s1_w54_f_r52_backend import skew
RAW=Path('/root/autodl-tmp/MCP-RL-w61-learning/work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/final-originals')
SMALL=Path('/root/autodl-tmp/MCP-RL-w61-learning/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/e61-hybrid-m1-01/final-evaluation')
LEGS=('FL','FR','RL','RR')


def run(entry):
    name=entry['run'];err=entry['errors'][0];raw=RAW/name
    result=json.loads(next(SMALL.glob('*/'+name+'.json')).read_text())
    request=json.loads((raw/'requests.jsonl').read_text().splitlines()[-1])
    event=json.loads((raw/'events.jsonl').read_text().splitlines()[-1])
    transitions=[json.loads(line) for line in (raw/'w55-f'/'contact-events.jsonl').read_text().splitlines()]
    previous_lift=[r for r in transitions if r['kind']=='liftoff_committed'][-1]
    # A completed lift switches next_pair to the complementary diagonal.
    outgoing=np.array([i for i,l in enumerate(LEGS) if l not in previous_lift['legs']])
    p=Path(raw/'model.mjb')
    model=mujoco.MjModel.from_binary_path(str(p))
    data=mujoco.MjData(model)
    data.qpos[:]=result['final_qpos'];data.qvel[:]=result['final_qvel']
    base=model.body('trunk').id
    gids=np.array([model.geom(l).id for l in LEGS])
    boundary=np.array(err['boundary'])
    half=np.sqrt(0.001)*.5
    soft=(boundary[:,0]>=.8+half)&(boundary[:,0]<=2.2-half)&(abs(boundary[:,1])<=.6-half)
    model.geom_contype[gids[soft]]=0;model.geom_conaffinity[gids[soft]]=0
    mujoco.mj_forward(model,data)
    points=data.geom_xpos[gids].copy();points[:,2]-=model.geom_size[gids,0]
    for i,g in enumerate(gids):
        hits=[c for c in data.contact if g in (c.geom1,c.geom2)]
        if hits: points[i]=hits[0].pos
    points[soft]=boundary[soft]
    com=data.subtree_com[base].copy()
    G=np.vstack((np.tile(np.eye(3),(1,4)),np.concatenate([skew(p-com) for p in points],axis=1)))
    last_mat=sorted(raw.glob('material-[0-9]*.npz'))[-1]
    with np.load(last_mat) as stream:
        force=stream['foot'][-1,30:42].reshape(4,3)
    with np.load(raw/'trajectory.npz') as trace:
        contact=trace['contact'][-1].copy();last_s=trace['time'][-1]
    with np.load(sorted(raw.glob('physical-[0-9]*.npz'))[-1]) as stream:
        last_physical=stream['physical'][-1]
    columns=result['physical_columns']
    fz=np.array([last_physical[columns.index('grf_'+l+'_z')] for l in LEGS])
    fz[soft]=force[soft,2]
    spec=json.loads((raw/'w55-f/manifest.json').read_text())['config']
    observed=fz>spec['contact_events']['touch_off_N']
    # The last mode-0 request requires all feet confirmed in stance. No intervening
    # lift was committed. The exact smooth ramp is parameterized by the issued due time.
    assert request['mode']==0 and previous_lift['time_s']<request['start_s']
    ramp=spec['contact_events']['load_transfer_ramp_s']
    t=err['consume_s']; due=request['start_s']+request['issued_action'][3]
    begin=max(request['start_s'],due-ramp)
    z=np.clip((t-begin)/ramp,0.,1.)
    fraction=z*z*z*(10-15*z+6*z*z)
    weight=observed.astype(float)
    if np.all(observed):
        weight[outgoing]*=1-fraction
        weight[np.setdiff1d(np.arange(4),outgoing)]*=1+fraction
    scale=np.repeat(weight,3)
    M=G*scale
    pinv,_,rank,sv=np.linalg.lstsq(M,np.eye(6),rcond=None)
    H=scale[:,None]*pinv
    prior=np.asarray(event['response_context']['wrench'])
    projected=scale*np.linalg.lstsq(M,prior,rcond=None)[0]
    row=H[3*err['leg']+2]
    # Force and moments are normalized with the same 0.25-m characteristic length.
    row_scaled=row*np.r_[np.ones(3),np.full(3,.25)]
    return dict(run=name,failing_s=t,last_saved_state_s=float(last_s),target_N=err['target_N'],measured_N=err['measured_N'],
        measured_last_5khz_fz=fz.tolist(),controller_force_points_m=points.tolist(),com_m=com.tolist(),
        required_wrench_saved_at_failed_tick=False,required_wrench_latest_saved_s=event['start_s'],
        previous_saved_wrench_N_Nm=prior.tolist(),conditional_force_N_on_previous_wrench=float(projected.reshape(4,3)[err['leg'],2]),
        last_mode_decision_s=request['start_s'],duration_s=request['issued_action'][3],due_s=due,ramp_s=ramp,ramp_start_s=begin,
        outgoing_legs=outgoing.tolist(),reconstructed_weights=weight.tolist(),reconstructed_weighted_G=M.tolist(),
        singular_values=sv.tolist(),rank=int(rank),threshold_ratio=float(sv[-1]/sv[0]),
        minimum_normalized_wrench_norm_N_for_reported_target=(abs(err['target_N'])/np.linalg.norm(row_scaled) if np.linalg.norm(row_scaled)>0 else None),
        row_gain_norm_normalized=float(np.linalg.norm(row_scaled)),matrix_source='saved final qpos/qvel and force boundary; weights reconstructed from last all-stance mode-0 duration and last measured normal forces',
        prior_wrench_scope='Actual request-time wrench from last closed event, applied only as a counterfactual; it is not the unrecorded final wrench.')


if __name__=='__main__':
    src=ROOT/'docs/research/20261130-w61-review/inverse_error_details.json'
    out=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/control/replay-wrench.json'
    rows=[run(e) for e in json.loads(src.read_text())]
    out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows: print(r['run'],r['rank'],r['threshold_ratio'],r['row_gain_norm_normalized'],r['minimum_normalized_wrench_norm_N_for_reported_target'],r['conditional_force_N_on_previous_wrench'])
