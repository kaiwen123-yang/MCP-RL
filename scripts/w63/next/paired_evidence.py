"""Verify target reload from native samples independently of task success."""
from pathlib import Path
import json,numpy as np
from w63.next.admit import RUN,landing
from w63.next.registry import J,read,sha,write,now,ROOT
from w63.next.contact_replay import native
from w63.ab_native import overlap, runs
from w63.ab_target import SOLE
from w62.material.revisit_data import soft_mask

def local(path,target):
    t,feet,fz=native(path,2)
    frac=overlap(feet[:,3,:2],target['rectangles'])/SOLE
    mask=(fz[:,3]>=1)&soft_mask(feet[:,3,:2])&(frac>=.20)
    event=next(((i,j) for i,j in runs(mask) if j-i>=201),None)
    if event is None:return None
    i,j=event
    return dict(first_s=float(t[i]/5000),mean_overlap_40ms=float(np.mean(frac[i:i+201])),
        min_overlap_40ms=float(np.min(frac[i:i+201])),first20ms_Ns=float(np.sum(fz[i:i+100,3],dtype=float)/5000),
        initial_xy_m=feet[i,3,:2].tolist(),continuous_s=float((j-i-1)/5000))
def early(row):
    p=RUN/row;old=J/row.replace('next-b1-timed-','rv3-value-')
    each=landing(old.name,p)
    if each is None:return None
    s=read(p/'split.json');assert s['robot_integration_state_sha256']==read(old/'split.json')['robot_integration_state_sha256']
    for entry in each['observed']:
        h=entry['history']+'-0'
        before=local(old/h,s['pre_action_public']['target']);after=local(p/h,s['pre_action_public']['target'])
        entry.update(prior=before,new=after)
        if before and after:
            entry.update(delta_mean_overlap_40ms=after['mean_overlap_40ms']-before['mean_overlap_40ms'],
                delta_impulse_20ms_Ns=after['first20ms_Ns']-before['first20ms_Ns'],
                onset_delta_ms=1000*(after['first_s']-before['first_s']))
    return each
def short_result(folder):
    r=read(folder/'receipt.json');split=read(folder/'split.json') if (folder/'split.json').is_file() else None
    out=dict(job=r['job'],parent=r['parent'],case=r['case'],seed=r['seed'],material=r['material'],source=r['source_commit'],
        status=r['status'],acquisition_steps=r['acquisition_steps'],common_steps=r['common_steps'],issued=r['issued'],
        query_steps=r['query_steps'],receipt_sha256=sha(folder/'receipt.json'),paired_public=r.get('matched_public'),branches=[])
    for b in r['branches']:
        if b.get('technical'):out['branches'].append(b);continue
        h=b['history'];p=folder/(h+'-0');assert sha(p/'result.json')==b['result_sha256']
        result=read(p/'result.json');assert result['source_prefix_sha256']==r['source_sha256']
        w=0.;steps=0;times=[];measured_load=0.;relative_motion=0.
        for part in [folder/'common',p]:
            for f in sorted(part.glob('actuation-*.npz')):
                with np.load(f) as z:a=z['signal'].astype(float)
                w+=np.abs(a[:,1:13]*a[:,13:25]).sum()*.0002;steps+=len(a)
                times.append(np.rint(a[:,0]*5000).astype('int64'))
                on=a[:,27:37:3]>=1;measured_load+=on.sum()*.0002
                relative_motion+=(np.linalg.norm(a[:,37:49].reshape(-1,4,3)[:,:,:2],axis=2)*on).sum()*.0002
        ticks=np.concatenate(times)
        assert np.all(np.diff(ticks)==1) and steps==r['common_steps']+b['physics_steps']
        assert abs(w-b['prefix_plus_partial_work_J'])<.0005
        assert ticks[0]==round(split['registered_fork_s']*5000)+1
        if b['route_complete']:assert steps==120000
        out['branches'].append(dict(b,reintegrated_abs_J=float(w),full_or_partial_samples=steps,
            loaded_foot_seconds=float(measured_load),foot_center_tangential_m_per_loaded_foot_s=float(relative_motion/measured_load) if measured_load else None))
    return out
def stats(rows):
    table=dict(both_pass=0,new_only=0,old_only=0,both_fail=0,not_observed=0)
    effects=[];by_material={}
    for row in rows:
        pair=[]
        for b in row['branches']:
            if 'prior_route' not in b:table['not_observed']+=1;continue
            old=b['prior_route'];new=b['route_complete']
            table['both_pass' if new and old else 'new_only' if new else 'old_only' if old else 'both_fail']+=1
            if old and new:pair.append((b['prior_full_work_J']-b['work_J'])/b['prior_full_work_J'])
        if len(pair)==2 and row['paired_public']:
            effects.append(dict(parent=row['parent'],benefit=float(np.mean(pair))))
            by_material.setdefault(str(row['material']),[]).append(float(np.mean(pair)))
    table['net_wins']=table['new_only']-table['old_only']
    return dict(route_pairs=table,paired_parent_effects=effects,material_cluster_effects={k:float(np.mean(v)) for k,v in by_material.items()},
        scope='New transfer vs frozen quick. Full paired route work only. Loaded/fresh are physical interventions. This does not test planner access or authorize C.')
