"""Audit completed XDR branches from original force, motion and control records."""
import json, math
import numpy as np
from p04.closed_audit import verify_branch,compare,native
from p04.closed_domain_audit import entry,physics
from p04.native_review import check,sha,read
from p02x.resident import put
CARDS={'short_brake':250,'hidden_hold':750}
ARMS=('ppo_pd9_prep','ppo_student_prep')

def confirm(path,d):
    d['verified_branches']=0
    if not d['rows']:return
    spec=d['spec'];parent=read(path/'parent.json')
    info=dict(entry=entry(path,spec),branches={},pairs={},skipped={},optimizer_steps=0,new_physics=0)
    records={}
    for key,row in d['rows'].items():
        if not row.get('completed'):
            info['skipped'][key]=row.get('stop') or 'incomplete'
            continue
        f=path/key
        # Use the original per-branch receipt, ignoring any later parent annotations.
        r=read(f/'result.json')
        check(all(row.get(k)==r.get(k) for k in ('window','arm','duration','completed','hard','steps','success')),'branch summary drift')
        a,b=r['window'];n=b-a
        check(n==CARDS[r['duration']] and r['arm'] in ARMS and r['ticks']==n+2000,'task clock')
        check(math.isfinite(r['hard']['max_native_tolerance_fraction']) and math.isfinite(r['input_margin_rad']),'nonfinite bounds')
        observed,series=verify_branch(f,parent,r,True)
        exposure=physics(f,spec['domain'],True,hold_ticks=n)
        check(exposure['samples']==observed['physical_steps'],'domain length')
        with np.load(f/'signals.npz') as z:
            trace=z['trace'][n-101:n];omega=z['omega'][n-101:n]
            v=np.linalg.norm(trace[:,6:8],axis=1);rates=np.linalg.norm(omega,axis=1)
            ref=np.linalg.norm(trace[:,9:11],axis=1)
            check(len(v)==101 and bool(((v<=.05)&(rates<=.35)).all())==r['still200'],'200ms observation')
            check(bool(((ref<=.05)&(abs(trace[:,11])<=.35)).all())==r['strict_brake_eligible'],'200ms reference')
        info['branches'][key]=dict(exposure=exposure,readback=observed,peak_speed_m_s=v.max(),
            peak_rate_rad_s=rates.max(),peak_ref_speed_m_s=ref.max(),last_speed_m_s=v[-1])
        records[key]=(observed,series)
    for card in CARDS:
        names=[card+'-'+a for a in ARMS]
        if not all(k in records for k in names):continue
        (x,u),(y,v)=[records[k] for k in names]
        info['pairs'][card]=compare(list(ARMS),u,v,x,y)
    put(path/'replay.json',json.loads(json.dumps(info,allow_nan=False,default=native)))
    d.update(replay_sha256=sha(path/'replay.json'),verified_branches=len(records))

