"""Low-load surface-height proxy from two real sole/normal-load crossings of the same footprint."""
from pathlib import Path
import numpy as np
from w63.ef_cost import CONFIG

def observation(support,query,r):
    target=r.get('registered_target')
    if r.get('source_missing') or target is None:return dict(measured=False,reason='no_registered_source')
    release=target.get('release_s')
    if release is None:return dict(measured=False,reason='no_release')
    boxes=np.asarray(target['rectangles']);half=np.sqrt(.001)/2.
    src,tgt=target['source_leg'],target['target_leg']
    previous=None;source=None;end=r['history'].get('interference_s')
    for path in (Path(support),Path(query)):
        for f in sorted(path.glob('material-*.npz')):
            with np.load(f) as z:foot=z['foot']
            if not len(foot):continue
            # Time and normal force refer to the recorded end of the 0.2 ms force update;
            # sole position is its force-boundary sample. Restrict to soft contact and the registered world region.
            samples=np.column_stack([foot[:,1],foot[:,6+3*src:9+3*src],foot[:,32+3*src],
                                     foot[:,6+3*tgt:9+3*tgt],foot[:,32+3*tgt],foot[:,2+src],foot[:,2+tgt]])
            if previous is not None:samples=np.vstack([previous,samples])
            previous=samples[-1]
            candidates=[]
            for leg,i,fcol,soft in [(src,1,4,9),(tgt,5,8,10)]:
                idx=np.flatnonzero((samples[:-1,fcol]<1.)&(samples[1:,fcol]>=1.)&(samples[1:,soft]>.5))
                candidates.extend((k,leg,i,fcol) for k in idx)
            for k,leg,i,fcol in sorted(candidates):
                before,after=samples[k:k+2]
                frac=(1.-before[fcol])/(after[fcol]-before[fcol])
                t=before[0]+frac*(after[0]-before[0]);pt=before[i:i+3]+frac*(after[i:i+3]-before[i:i+3])
                dimensions=np.maximum(0.,np.minimum(boxes[:,2:],pt[:2]+half)-np.maximum(boxes[:,:2],pt[:2]-half))
                if np.prod(dimensions,axis=1).sum()<.20*.001:continue
                if leg==src and target['source_start']-.004<=t<=target['t_reg']+.0002:
                    source=dict(t=float(t),height_m=float(pt[2]));continue
                if leg!=tgt or not source or t<release or (end is not None and t>end):continue
                change=float(pt[2])-source['height_m']
                return dict(measured=True,source=source,target=dict(t=float(t),height_m=float(pt[2])),
                    threshold_N=1.,height_difference_m=change,settled_residual_m=min(0.,change),
                    interpretation='low-load matched-crossing sole-height difference, not unloaded surface truth')
    return dict(measured=False,reason='missing_same_footprint_low_load_crossing')

def settle_observation(rows,obs):
    if not obs['measured']:return
    t=obs['target']['t']
    for r in rows:
        if r['start_s']-1e-8<=t<=r['end_s']+1e-8:
            delta=obs['settled_residual_m']/CONFIG['recovery_m']
            r['physical_reward_terms']['observed_recovery']+=delta
            r['reward']+=delta
            r['matched_load_height_observation']=obs
            return
