"""Bind the observed failed handovers to contact, force and alarm clocks."""
from pathlib import Path
import numpy as np
import json
from .resident import ROOT,read,PLAN
from .storage import check
from .ladder import sha

def window(k,source):
    root=ROOT.parent/('MCP-RL-p02x-'+source[:12])
    f=root/('work/w63/jobs/p02x-'+k+'-e30/receipt.json');r=read(f)
    check(read(root/'work/p02x/graph.json')['sha']==source and r['case']=='B' and r['disturbance']=='combined'
          and not r['passed'] and sha(r['native_result'])==r['native_sha256'],'unmatched E30')
    raw=Path(r['raw']);arrays={x:[] for x in ('time','event_mode','active_wbc_contact','confirmed_contact','p02_alarm','w63_observation_time')}
    for p in sorted((raw/'w55-f').glob('control-*.npz')):
        with np.load(p) as a:
            for key,rows in arrays.items():rows.append(a[key])
    v={k:np.concatenate(z) for k,z in arrays.items()}
    t=v['time'];active=np.sum(v['active_wbc_contact'],axis=1)
    searching=(v['event_mode']=='search')&~v['confirmed_contact']
    # Longest continuous interval of simultaneous FL and RR search before alarm.
    alarm=np.flatnonzero(v['p02_alarm'])[0]
    both=searching[:,0]&searching[:,3]&(t<t[alarm])
    edges=np.diff(np.r_[0,both.astype(int),0])
    start,end=max(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)),key=lambda x:x[1]-x[0])
    lost=np.flatnonzero((active==0)&(t>=t[start]))[0]
    check(abs(t[alarm]-v['w63_observation_time'][alarm]-.002)<1.e-7,'queued action')
    pts=[]
    for p in sorted(raw.glob('physical-*.npz')):
        with np.load(p) as a:pts.append(a['physical'][:,[1,32,35,38,41]])
    x=np.vstack(pts)
    check(len(x)==r['physics_steps'] and np.allclose(np.diff(x[:,0]),.0002,atol=1.e-8),'physical clock')
    between=(x[:,0]>t[start]+1.e-8)&(x[:,0]<=t[lost]+1.e-8)
    fz=x[between,1:]
    with np.load(raw/'trajectory.npz') as z:
        i=(z['time']>=t[start])&(z['time']<t[lost])
        gap=(z['feet'][i][:,[0,3],2]-.022)*1000
    return dict(job=k,native_sha256=r['native_sha256'],start_s=t[start],simultaneous_end_exclusive_s=t[end],
        search_ticks=int(end-start),no_active_wbc_s=t[lost],early_opportunity_ms=(t[lost]-t[start])*1000,
        first_alarm_application_s=t[alarm],first_alarm_observation_s=v['w63_observation_time'][alarm],
        late_ms=(t[alarm]-t[lost])*1000,physical_samples=int(between.sum()),impulse_before_loss_Ns=(fz.sum(0)*.0002).tolist(),
        FL_RR_bottom_gap_median_mm=np.median(gap,axis=0).tolist(),fraction_without_active_contact_after_loss=float(np.mean(active[lost:]==0)),
        terminal_s=r['physical_s'],terminal_reason=r['reason'])

def capacity():
    from .resident import LIVE
    spec=read(PLAN/'search-repair.json')
    def state(k):
        ref=spec['evidence'][k]
        d=ROOT.parent/('MCP-RL-p02x-'+ref[:12])/'work/p02x'
        check(read(d/'graph.json')['sha']==ref,'L7 source')
        return read(d/'state.json')['tasks']
    original=state('brake80');other=state('assist80')
    closed=lambda v:v.get('state') in ('done','issue')
    # The first L7 owner can occupy two cores while both the planner and
    # the long routes are open. The second owner can only use one.
    remaining=sum(not closed(original.get(k,{})) for k in
                  ('L7_B3','L7_delay_bias_B_E600','L7_combined_A_E600'))
    if not remaining:return True
    if remaining>1:return False
    for k in ('biasguard','mirror','swap','bothmirror'):
        reg=other.get('L7_regress_'+k,{})
        if not closed(reg) and other.get('L7_'+k+'_E30',{}).get('state')!='issue':return False
        if reg.get('passed') and not closed(other.get('L7_'+k+'_E60',{})):return False
    return not any(k.startswith('L7_') and x['state'] in LIVE for k,x in other.items())

def run():
    cfg=read(PLAN/'search-repair.json')
    rows=[window(k,s) for k,s in cfg['evidence'].items()]
    return dict(ok=True,passed=all(x['early_opportunity_ms']>80 and x['late_ms']>0 for x in rows),
        n=len(rows),new_physics_steps=0,foot_order=['FL','FR','RL','RR'],rows=rows,
        scope='Time available for a new E30. No causal claim or qualification from a retrospective interval.')
if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
