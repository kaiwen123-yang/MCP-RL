"""Continuous native metrics at common outward progress and 20 ms after actual touchdown."""
from pathlib import Path

import numpy as np

def path_metrics(folder,record):
    folder=Path(folder)
    if not record['query_steps']:return None
    with np.load(folder/'trajectory.npz') as z:trace=z['control']
    xy=trace[:,1:3].astype(float)
    ts=trace[:,0].astype(float)
    stamps=[];works=[];forces=[]
    cumulative=0.
    for file in sorted(folder.glob('actuation-*.npz')):
        with np.load(file) as z:act=z['signal']
        t=act[:,0].astype(float)
        joules=np.abs(act[:,1:13].astype(float)*act[:,13:25].astype(float)).sum(1)*.0002
        stamps.append(t);works.append(cumulative+np.cumsum(joules));forces.append(act[:,27:37:3])
        cumulative=float(works[-1][-1])
    if not stamps:return None
    t=np.concatenate(stamps);work=np.concatenate(works);force=np.concatenate(forces)
    x=xy[:,0]-xy[0,0];furthest=np.maximum.accumulate(x)
    limits=np.arange(.01,.701,.01)
    limits=limits[limits<=furthest[-1]]
    idx=np.searchsorted(furthest,limits,side='left')
    at=[]
    for i in idx:
        # interpolate first outward crossing; 2 ms trajectory linearly interpolates the measured 5 kHz work clock
        k=len(at);left=max(0,i-1)
        f=(limits[k]-x[left])/(x[i]-x[left]) if x[i]!=x[left] else 1.
        at.append(ts[left]+f*(ts[i]-ts[left]))
    touch=[]
    for item in record.get('events',[]):
        if item['event']!='touchdown':continue
        t0=item['t'];leg=item['foot']
        lo,hi=np.searchsorted(t,[t0-1e-7,t0+.020-1e-7],side='left')
        if hi-lo<99:continue
        fz=np.maximum(force[lo:hi,leg],0)
        touch.append(dict(foot=leg,onset_s=t0,peak_N=float(np.max(fz)),impulse_Ns=float(fz.sum(dtype=float)*.0002)))
    h=record['history']
    return dict(outward_cm=list(range(1,len(at)+1)),work_at_outward_cm_J=np.interp(at,t,work).tolist(),
                full_mechanical_work_J=cumulative,all_touchdowns_20ms=touch,
                impact_peak_p95_N=float(np.quantile([v['peak_N'] for v in touch],.95)) if touch else None,
                impact_impulse_p95_Ns=float(np.quantile([v['impulse_Ns'] for v in touch],.95)) if touch else None,
                achieved_reload_gap_s=h.get('achieved_gap_s'),overlap_fraction=h.get('max_overlap_fraction'),
                sustained_reload=h.get('sustained'),whole_sole_reload_impulse_Ns=h.get('target_whole_sole_impulse_Ns'),
                peak_soft_sinkage_m=record.get('max_measured_sinkage_m'))

def matched_work(a,b):
    n=min(len(a['work_at_outward_cm_J']),len(b['work_at_outward_cm_J'])) if a and b else 0
    if not n:return None
    length=n*.01
    return (a['work_at_outward_cm_J'][n-1]-b['work_at_outward_cm_J'][n-1])/length
