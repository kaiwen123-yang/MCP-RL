"""Read-only. On D57 use work/envs/d57/bin/python -B and a single BLAS thread.
The sliding endpoints below are observations of the stored trajectory.
They are not interventions or independent release trials.
"""
from pathlib import Path
import numpy as np, json, hashlib
base=Path('/root/autodl-tmp/MCP-RL-p03-7c5c693060fe/work/p03/IROS-R2')
arms=['original','edge','guard','oracle']
out=[]
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def windows(x,n):return np.lib.stride_tricks.sliding_window_view(x,n,axis=0)
for i in (0,1,3,4,6,7,9,10):
 for dur,n in [('short',250),('long',750)]:
  for a in arms:
   p=base/('parent-%02d'%i)/(dur+'-'+a)
   r=json.loads((p/'result.json').read_bytes())
   h=H(p/'signals.npz')
   assert r['completed'] and h==r['clock_sha256'] and r['pause_ticks']==n
   f=np.load(p/'signals.npz'); ix=np.flatnonzero(f['external'][:,0]);assert np.array_equal(ix,np.arange(ix[0],ix[0]+n))
   tr=f['trace'][ix]; assert np.all(tr[:,1]==1)
   force=f['raw_fz'].reshape(len(f['trace']),10,4)[ix]
   gyro=np.linalg.norm(f['omega'][ix],axis=1); speed=np.linalg.norm(tr[:,6:8],axis=1)
   speedok=windows((speed<=.05)&(gyro<=.35),100).all(-1)
   assert speedok[-1]==r['last_200ms']['xy_and_angular_still']
   # For each candidate 200 ms interval, minimum 20 ms mean over 4 feet, every 2 ms.
   mins=windows(force.mean(axis=1),10).mean(-1).min(-1)
   v=windows(mins,91).min(-1)
   ends=np.arange(100,n+1)*2
   assert len(v)==len(ends)
   # Endpoints from 0.50s, including the nominal end, spaced 2 ms apart.
   x=ends>=500
   rec=dict(parent=i,route='forward' if not i%3 else 'reverse',duration=dur,arm=a,sha256=h,
       endpoints=int(x.sum()),static=int(speedok[x].sum()),final_min_N=float(v[-1]),min_N=float(v[x].min()),
       final_speed_ok=bool(speedok[-1]),peak_roll_pitch_deg=float(np.max(np.abs(f['rpy'][ix,0:2]))*180/np.pi),
       net_m=r['net_progress_m'],first_lift_ms=r['first_lift_ms'],work_J=r['work_J'],earliest_ms={})
   for level in [0,1,5,10,15,20,25,30]:
    ok=speedok&(v>=level);hits=ends[ok]
    rec['earliest_ms'][str(level)]=int(hits[0]) if hits.size else None
    rec['duration_share_'+str(level)]=float(ok[x].mean())
   for key,j in [('reference',9),('body',6)]:
    vec=np.linalg.norm(tr[:,j:j+2],axis=1)
    stable=vec<=.05
    settled=ends[windows(stable,100).all(-1)]
    rec[key]=dict(initial_m_s=float(np.linalg.norm(f['trace'][ix[0]-1,j:j+2])),last200_peak=float(vec[-100:].max()),first_below_ms=int((np.flatnonzero(stable)[0]+1)*2) if stable.any() else None,
          first_200ms_end=int(settled[0]) if settled.size else None,
          forward_braking_m=float(np.dot(tr[-1,3:5]-tr[0,3:5],tr[0,6:8]/np.linalg.norm(tr[0,6:8]))))
   out.append(rec)
z={}
for dur in ('short','long'):
 for a in arms:
  s=[u for u in out if u['duration']==dur and u['arm']==a]
  vals=lambda k: np.array([u[k] for u in s])
  z[dur+'-'+a]=dict(terminal_still=int(sum(vals('final_speed_ok'))),nparents=len(s),
       min_force_range_N=[float(min(vals('min_N'))),float(max(vals('min_N')))],
       medians={str(k):float(np.median(vals('duration_share_'+str(k)))) for k in (0,1,5,10,15,20,25,30)},
       by_parent_pct_10=(vals('duration_share_10')*100).round(1).tolist(),
       earliest_10ms=[u['earliest_ms']['10'] for u in s])
print(json.dumps(dict(arms=z,rows=out),allow_nan=False))
