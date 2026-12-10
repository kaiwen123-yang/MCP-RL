"""Re-evaluate the registered same-version RR cells using the first sealed 5 kHz landing."""
import os,json,sys,hashlib,subprocess as sp,fcntl
from pathlib import Path as P
import numpy as np
from w63.next.registry import OUT,ROOT,J,CFG,read,write,now,sha
from w63.next.contact_replay import native
from w63.ab_native import overlap,runs
from w63.ab_target import SOLE
from w62.material.revisit_data import soft_mask
RT=ROOT.parent/'MCP-RL-w63-auto-runtime'
RUN=RT/'work/w63/jobs'
POOL=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
TMP=ROOT/'work/auto'
PILOT='rv3-value-m630801-s63091-A'
SOURCE='2382c9b4ddb93426fb54451b183c1a11d13a2d3e'
def name(k):return k.replace('rv3-value-','next-b1-timed-')
def earlier(folder,t0):
    result=[]
    with (folder/'w55-f/handover-requests.jsonl').open() as fp:
        for line in fp:
            if not line.endswith('\n'):break
            item=json.loads(line)
            if item['stage']!='request' or item['sample_time_s']<t0:continue
            pub=item['plan_publication'][3]
            if pub['valid'] and pub['source']=='committed_swing':
                result.append((item['sample_time_s'],pub['target_time_s'],pub['xy']))
                if len(result)==2:break
    return result
def landing(k,folder):
    split=read(folder/'split.json');target=split['pre_action_public']['target'];fork=split['fork_s']
    plan=split['live_plan'];rows=[]
    for h in ('loaded','fresh'):
        p=folder/(h+'-0');base=J/k/(h+'-0')
        if not (p/'live.json').exists() or read(p/'live.json')['physical_s']<8.-1.e-6:return None
        t,xyz,fz=native(p,2)
        assert t[0]==round(fork*5000)+1 and t[-1]==40000
        frac=np.column_stack([overlap(xyz[:,i,:2],target['rectangles'])/SOLE for i in range(4)])
        mask=(fz>=1.)&soft_mask(xyz[:,:,:2])
        occupied=frac*mask
        other=np.flatnonzero((occupied[:,:3]>0).any(axis=1));upto=int(other[0]) if len(other) else len(t)
        sufficient=next(((a,b) for a,b in runs(occupied[:upto,3]>=.20) if b-a>=201),None)
        events=earlier(p,fork);old=earlier(base,fork)
        change=float(events[0][0]-old[0][0]) if events and old else None
        r=dict(history=h,original_commits=old,observed_commits=events,prior_swing_shift_s=change,
            recorded_to_s=t[-1]/5000,prior_interference_s=None if not len(other) else t[other[0]]/5000,
            intended_load_s=plan['expected_load_s'],accepted=False,
            chunks={p1.name:sha(p1) for pattern in ['actuation-*.npz','material-*.npz'] for p1 in sorted(p.glob(pattern))[:2]})
        if sufficient:
            a,b=sufficient;first=float(t[a]/5000);tol=plan['allowed_error_s']
            relevant=[e for e in events if -.1<=first-e[1]<=tol]
            match=bool(len(relevant)==1 and change is not None and abs(change-plan['requested_extra_s'])<1.e-6 and abs(first-plan['expected_load_s'])<=tol)
            r.update(first_loaded_s=first,confirmed_s=float(t[a+200]/5000),valid_span_ms=float((b-a-1)*.2),
              first_Fz_N=float(fz[a,3]),mean_Fz_40ms_N=float(fz[a:a+200,3].mean()),realized_xy_m=xyz[a,3,:2].tolist(),
              overlap_first=float(frac[a,3]),peak_40ms=float(frac[a:a+201,3].max()),mean_40ms=float(frac[a:a+201,3].mean()),
              minimum_40ms=float(frac[a:a+201,3].min()),accepted=match)
        rows.append(r)
    return dict(job=folder.name,source=SOURCE,sample_hz=5000,split_sha256=sha(folder/'split.json'),observed=rows,
                local_only=True,qualified=all(a['accepted'] for a in rows))
def dispatch():
    reg=read(OUT/'b1-timing-admission.json');machine=read(CFG/'next-evidence-v2.json');caps=machine['budget_caps_not_quotas']
    assert sp.check_output(['git','rev-parse','HEAD'],cwd=RT,text=True).strip()==SOURCE
    assert sha(OUT/'b1-timing-admission.json')==sha(RT/OUT.relative_to(ROOT)/'b1-timing-admission.json')
    assert sha(CFG/'next-evidence-v2.json')==read(OUT/'r6-registration.json')['configuration_sha256']
    keys=[k for k,v in reg['evidence'].items() if v['eligible']]
    assert 2*len(keys)<=caps['B1_repaired_task_24s']
    old=sorted((ROOT.parent/'MCP-RL-w63-next-runtime/work/w63/jobs').glob('next-*/dispatch.json'))
    assert len(old)+2*len(keys)<=caps['total_branch_or_stage_max_excluding_source_prefix']
    assert PILOT in keys
    def issue(k):
        job=name(k);folder=RUN/job;lease=POOL/('w63-'+job+'.json')
        if any((folder/n).exists() for n in ['acquisition.json','receipt.json','loaded-issued.json','fresh-issued.json']) or lease.exists():
            return False
        tag='w63-auto-'+job.removeprefix('next-b1-')
        if not sp.run(['tmux','has-session','-t','='+tag],stderr=sp.DEVNULL).returncode:return False
        assert k in [a['parent'] for a in read(OUT/'r6-registration.json')['B1']['assignments'] if a['option']=='quick_reload']
        sp.run(['tmux','new-session','-d','-s',tag,'-c',str(RT),'bash',str(ROOT/'scripts/w63/next/launch_pair.sh'),k],check=True)
        print(now(),'requested',job,flush=True)
        return True
    with (TMP/'admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if issue(PILOT):return 'pilot_requested'
        first=RUN/name(PILOT)
        lease=POOL/('w63-'+name(PILOT)+'.json')
        ended=lease.exists() and read(lease)['state']=='ended'
        pilot=landing(PILOT,first) if (first/'split.json').exists() else None
        if not pilot:return 'pilot_stopped' if ended else 'waiting'
        if not (TMP/'pilot-native.json').exists():write(TMP/'pilot-native.json',pilot)
        if not pilot['qualified']:return 'local_gate_failed'
        requested=[k for k in keys if k!=PILOT and issue(k)]
    return 'released_eligible_pairs' if requested else 'nothing_new_to_issue'
if __name__=='__main__':print(dispatch())
