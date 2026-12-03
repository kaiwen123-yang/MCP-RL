"""Distinguish load loss from measured sole departure on sealed W63 source/reload recordings."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from w63.ab_native import overlap,runs
from w63.ab_target import SOLE
from w62.material.revisit_data import soft_mask

ROOT=Path(__file__).resolve().parents[2]
JOBS=ROOT/'work/w63/jobs'
OUT=ROOT/'work/w63/diagnostics/fr-release-native'
DT=.0002
FR,RR=1,3
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def summarize(x):
    if not x: return None
    return dict(min=float(np.min(x)),median=float(np.median(x)),max=float(np.max(x)))

def first_time(t,y,minimum_span):
    for i,k in runs(y):
        if t[k-1]-t[i]>=minimum_span-1e-9:return float(t[i])
    return None

def diagnose(path):
    r=read(path); folder=path.parent;t0=r['query_start_s']
    target=r.get('registered_target')
    base=dict(path=str(path.relative_to(ROOT)),result_sha256=digest(path),case=r['case'],source_prefix_sha256=r['source_prefix_sha256'],
              initial_seed=r['initial_seed'],method=folder.name,source_missing=bool(r['source_missing']),runtime_code=r['code'])
    if not target or r['source_missing']:return base|dict(status='source_missing')
    rects=np.asarray(target['rectangles']);chunks=[];files=[]
    # First physical release, same-foot reloading, then search for a subsequent clearly airborne
    # episode. 1.0 s is an analysis interval only. No simulator/controller is advanced.
    for mf,af in zip(sorted(folder.glob('material-*.npz')),sorted(folder.glob('actuation-*.npz')),strict=True):
        with np.load(mf) as z:foot=z['foot']
        with np.load(af) as z:act=z['signal']
        t=foot[:,1]
        if len(act)!=len(t) or np.max(abs(t-act[:,0]))>4e-6:raise ValueError(f'Clock mismatch {af}')
        if len(t) and t[0]>t0+1.+DT:break
        use=t<=t0+1.+1e-7
        foot=foot[use];act=act[use];t=t[use]
        xyz=foot[:,6:18].reshape(-1,4,3)
        soft=soft_mask(xyz[:,:,:2]);fn=act[:,27:37:3]
        src=overlap(xyz[:,FR,:2],rects)/SOLE
        # Need the other feet only to the first interference, so compute their geometry within this short interval.
        areas=np.stack([src if l==FR else overlap(xyz[:,l,:2],rects)/SOLE for l in range(4)],axis=1)
        chunks.append(np.column_stack([t,xyz[:,FR],foot[:,18+3*FR+2],fn,areas,soft]))
        files.append(dict(material=mf.name,material_sha256=digest(mf),actuation=af.name,actuation_sha256=digest(af)))
        if len(t) and t[-1]>=t0+1.-DT/2:break
    if not chunks:return base|dict(status='no_arrays')
    arr=np.vstack(chunks);t=arr[:,0];xyz=arr[:,1:4];vz=arr[:,4];fz=arr[:,5:9];a=arr[:,9:13];soft=arr[:,13:17]>.5
    loading=(fz>=1.)&(a>0.)&soft
    idx=np.flatnonzero(~loading[:,FR])
    if not len(idx):return base|dict(status='source_still_loaded_in_analysis_window',proof=files)
    release=idx[0];t_rel=float(t[release])
    hit=np.flatnonzero(np.any(loading[release:,:3],axis=1))
    if not len(hit):return base|dict(status='no_interference_in_analysis_window',release_s=t_rel,proof=files)
    i=release+int(hit[0]);feet=np.flatnonzero(loading[i,:3]).tolist()
    first_f=.001
    # The plant's nominal top plane is z=0. Positive clearance is sufficient for geometric departure.
    # A zero 1-N bookkeeping signal alone is insufficient to infer a sustained airborne flight.
    airborne=(fz[:,FR]<1.)&(xyz[:,2]>=first_f)
    clear_at=first_time(t[release:],airborne[release:],.04)
    pad=(t>=t_rel-.002)&(t<=t[i]+.002)
    block=slice(release,i+1);low=fz[release:i,FR]
    ctrl=np.load(folder/'trajectory.npz')['control']
    around=(ctrl[:,0]>=t_rel-.002-1e-8)&(ctrl[:,0]<=t[i]+.002+1e-8)
    swings=read(folder/'b0-swings.json')
    support_swing=[s for s in swings if s['leg']==FR and s['time_s']-1e-8<=t_rel<=s['planned_touchdown_s']+1e-8]
    next_swings=[s['time_s'] for s in swings if s['leg']==FR and s['time_s']>=t_rel]
    immediate=(t>=t[i]-1e-8)&(t<=t[i]+.020+1e-8)
    rr_before=loading[release:i,RR]
    return base|dict(status='measured',release_s=t_rel,first_interference_s=float(t[i]),intervening_feet=feet,
        gap_ms=1000*float(t[i]-t_rel),release_Fz_N=float(fz[release,FR]),recontact_Fz_N=float(fz[i,FR]),
        min_FR_force_N=float(np.min(low)) if len(low) else None,zero_native_force_count=int(sum(low==0.)),
        max_FR_force_20ms_after_reload_N=float(np.max(fz[immediate,FR])),
        min_FR_overlap_fraction=float(np.min(a[block,FR])),max_FR_overlap_fraction=float(np.max(a[block,FR])),
        min_FR_z_mm=float(np.min(xyz[block,2])*1000),max_FR_z_mm=float(np.max(xyz[block,2])*1000),
        FR_vertical_excursion_mm=float(np.ptp(xyz[block,2])*1000),FR_planar_excursion_mm=float(1000*np.linalg.norm(np.ptp(xyz[block,:2],axis=0))),
        FR_vz_range_m_s=[float(np.min(vz[block])),float(np.max(vz[block]))],RR_loaded_any_before_first_interference=bool(np.any(rr_before)),
        planned_FR_support_2ms_near=sorted(set(ctrl[around,102+FR].tolist())),active_committed_FR_swing_at_release=bool(support_swing),
        next_committed_FR_swing_gap_ms=(1000*(min(next_swings)-t_rel) if next_swings else None),
        first_later_continuous_geometric_clearance_s=clear_at,analysis_end_s=float(t[-1]),raw_proof=files)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    patterns={'P1-dynamic':'w63-b-task-*/dynamic-*/result.json','P1-forced-gap-v2':'w63-b-gap-v2-*/*/result.json',
              'P2-sealed-choice':'p2-ac-*/*/result.json','E-development':'E-reward-development-*/query/result.json'}
    observations={}
    for name,pattern in patterns.items():
        observations[name]=[diagnose(p) for p in sorted(JOBS.glob(pattern)) if p.parent.parent.name!='support']
    answers={}
    for group,all_rows in observations.items():
        rr=[v for v in all_rows if v['status']=='measured']
        answers[group]=dict(registered_in_snapshot=len(all_rows),physical_source_observations=len(rr),source_missing=sum(v['source_missing'] for v in all_rows),
          first_interferer_FR_only=sum(x['intervening_feet']==[FR] for x in rr),first_interval_REMAIN_OVERLAP=sum(x['min_FR_overlap_fraction']>0 for x in rr),
          at_least_one_exact_zero_normal=sum(x['zero_native_force_count']>0 for x in rr),no_first_continuous_clearance=sum(x['max_FR_z_mm']<1. for x in rr),
          committed_FR_swing_at_first_release=sum(x['active_committed_FR_swing_at_release'] for x in rr),
          later_clearance_measured=sum(x['first_later_continuous_geometric_clearance_s'] is not None for x in rr),
          positive_RR_before_interference=sum(x['RR_loaded_any_before_first_interference'] for x in rr),
          planned_support_modes=dict(Counter(str(x['planned_FR_support_2ms_near']) for x in rr)),
          numeric={k:summarize([x[k] for x in rr if x[k] is not None]) for k in ('gap_ms','min_FR_overlap_fraction','FR_vertical_excursion_mm',
                  'FR_planar_excursion_mm','max_FR_z_mm','min_FR_z_mm','max_FR_force_20ms_after_reload_N','next_committed_FR_swing_gap_ms')})
    from datetime import datetime,timezone,timedelta
    result=dict(stamped=datetime.now(timezone(timedelta(hours=8))).isoformat(),analysis_code_sha256=digest(Path(__file__)),
                analysis_horizon_s=1.,geometric_clearance_definition='FR sole bottom at least 1mm above original surface plane and Fz <1N for a span >=40ms; independent recorded diagnostic only',
                physical_steps_added=0,training_used_added=0,statistics_unit='recorded trajectories and common support groups; no independent-sample inference',
                frozen_scoring_changes=0,summary=answers,observations=observations)
    tmp=OUT/'receipt.writing';tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n');tmp.replace(OUT/'receipt.json')
    print(json.dumps({k:{f:v for f,v in r.items() if f!='numeric'} for k,r in answers.items()}))
if __name__=='__main__':main()
