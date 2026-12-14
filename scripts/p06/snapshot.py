"""One-shot PC readout. Does not issue work, move weights, or change server files."""
from pathlib import Path
import subprocess as sp,json,hashlib
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06'
REMOTE="""
from pathlib import Path as P
import os,json,datetime as dt,hashlib,subprocess,collections,shutil
R=P('/root/autodl-tmp')
J=R/'MCP-RL-w61-joint/work/w61/pool/jobs'
D=R/'P04-release-20261212-d57'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
when=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
d=dict(at=when,queues={},jobs={},receipts={},issues=[],gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader'],text=True).strip(),
       disk_gib=round(shutil.disk_usage(R).free/2**30,1),sessions=[t for t in subprocess.check_output(['tmux','ls','-F','#{session_name}'],text=True).splitlines()if t.startswith(('p06','p04-delivery'))])
for path in sorted(R.glob('MCP-RL-p04-*/work/p04/*/status.json')):
    name=path.parent.name
    if not name.startswith('S6-') and name not in ('j6-panel','j6-rest'):continue
    t=read(path)
    if name=='S6-night':
        d['night']=dict(target=t['target'],admissions=t.get('admission',[]),now=t.get('at'),
            fixed=collections.Counter(q['kind']for q in t['rows'].values()if not q.get('cohort')),
            unopened=sum(q['state']=='standby'for q in t['rows'].values()),
            not_needed=sum(q['state']=='not_needed'for q in t['rows'].values()))
    d['queues'][path.parents[3].name[-12:]+'/'+name]=dict(path=str(path),states=collections.Counter(a['state']for a in t['rows'].values()),
           issues=t.get('issues'),held=t.get('held'),finished=t.get('finished'),at=t.get('at')or t.get('updated'),pilot=t.get('pilot'))
watch=R/'MCP-RL-p04-40bdce9206eb/work/p04/night-health/latest.json'
if watch.exists():d['supervisor']=read(watch)
for f in sorted(J.glob('P04-dev-[SJ]6*.json')):
    lease=read(f);k=f.stem;path=P(lease['runtime'])/'work/p04'/k;v=k[8:]
    src=(path.parent/(k+'.issued')).read_text().strip()
    assert lease['job']==k and path.parents[2].name=='MCP-RL-p04-'+src[:12]
    rec=d['jobs'][v]=dict(state=lease['state'],source=src,lease=sha(f),started=lease.get('started'),end=lease.get('ended'),rc=lease.get('exit_code'))
    if lease['state']=='running':
        pid=lease['pid'];rec.update(pid=pid,alive=P('/proc',str(pid)).is_dir(),cores=lease.get('cpu_groups'))
        if not rec['alive']:d['issues'].append([k,'missing pid'])
    if (path/'live.json').is_file():rec['live']=read(path/'live.json')
    if (path/'start.json').is_file():
        h=read(path/'start.json')
        rec.update(init=h.get('initial',h.get('initial_sha256')),grid=h.get('schedule_sha256',h.get('sampler_sha')),
          parameters=h.get('parameters'),steps=h.get('steps'),parent=h.get('pretrained'),parity=h.get('parity'))
    if v.startswith('S6-') and lease['state']=='ended':
        if lease['exit_code']!=0:
            d['issues'].append([k,'W61 rejected'])
            if (path/'error.json').is_file():rec['error']=read(path/'error.json')
        else:
            rc=read(path/'receipt.json')
            assert rc['ok'] and rc['id']==k and rc['source']==src
            rec['receipt']=sha(path/'receipt.json')
            d['receipts'][v]=rc
    found=next((path/n for n in ('result.json','status.json')if (path/n).exists()),None)
    if found and (v.startswith('S6-ground-')or v.startswith('J6-')):
        a=read(found)
        rec['physical']=dict(status=a.get('status'),planned=a.get('planned'),active=a.get('active'),blocked=a.get('blocked'),
            success=a.get('successes'),pilot_verified=a.get('pilot_verified'),rows={})
        for label,row in a.get('rows',{}).items():
            rec['physical']['rows'][label]={key:row.get(key)for key in ('success','steps','completed','stop','first_lift_ms','still200','work_J','slip_m','peak_force_N','directed_progress_m','memory','policy_force_verified','changed_force_inputs','actual_launches')}
z=read(D/'delivery.json')
# delivery.json refreshes only after a full pass over pending, possibly large assets.
# Take the most recent completed per-ticket proofs from this same writer.
prefix=('P04-dev-S6-','P04-dev-J6')
issues={k:v for k,v in z['issues'].items() if k.startswith(prefix)}
assets=[];recovered={};unposted=[];awaiting=[]
for key,job in d['jobs'].items():
    if job['rc']!=0:continue
    k='P04-dev-'+key
    file=D/'complete'/(k+'.json')
    if not file.is_file():
        unposted.append(k)
        if key.startswith('S6-rescore-'):awaiting.append(d['receipts'][key]['original'])
        continue
    proof=read(file)
    assert proof['job']==k and proof['ticket_sha256']==job['lease'] and proof['source']==job['source']
    assert proof['assets'] and all(a['state']=='uploaded' and a['source']==job['source'] for a in proof['assets'])
    assets.extend(proof['assets'])
    if not key.startswith('S6-rescore-'):continue
    rc=d['receipts'][key];old=rc['original'];oldfile=J/(old+'.json')
    folder=P(read(J/(k+'.json'))['runtime'])/'work/p04'/k
    history=read(folder/'recovery.json')
    assert history['original_sha']==sha(oldfile) and history['original']==read(oldfile)
    assert rc['physics_steps']==0 and history['training_updates']==0 and history['new_physics_steps']==0
    assert rc['files']['recovery.json']==sha(folder/'recovery.json') and history['original']['exit_code']==1
    assert all(rc['files']['original/'+q]==v for q,v in history['files'].items())
    assert rc['stops']['n']==320 and all(t in history['files'] for t in ('native500.npz','commands.npz','error.json'))
    recovered[old]=dict(original=issues.pop(old,'failed W61 ticket'),via=k,new_physics=0,assets=[a['id'] for a in proof['assets']])
d['publish']=dict(at=when,service_last_full_pass=z['at'],assets=assets,issues=issues,recovered=recovered,
    awaiting_upload=unposted,offline_scored_awaiting_upload=awaiting,
    origin='D57 complete records, no original lease changed. Recovery only after published evidence.')
print(json.dumps(d,allow_nan=False))
"""
def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.pending')
    tmp.write_bytes((json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=1)+'\n').encode());tmp.replace(path)
def collect():
    cmd="export CODEX_HOOK=0; nice -n 16 /root/autodl-tmp/MCP-RL-p04-be0690138246/work/envs/d57/bin/python -B -"
    d=json.loads(sp.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=REMOTE.encode()))
    for k,v in d.pop('receipts').items():save(ROOT/'receipts'/(k+'.json'),v)
    pub=d.pop('publish')
    seen=set()
    for a in pub['assets']:
        assert a['state']=='uploaded' and len(a['sha256'])==64 and a['id']not in seen
        seen.add(a['id'])
    for ids in [('S6-gait-',(7811,7812,7813,7814,7815,7816)),('S6-fusion-',(7661,7662,7663)),('S6-visits-',(8531,8532,8533))]:
        for seed in ids[1]:
            matched=[v for k,v in d['jobs'].items()if k.startswith(ids[0])and k.endswith('-'+str(seed))and v.get('init')]
            assert len({v['init']for v in matched})<=1 and len({v.get('grid')for v in matched})<=1
    save(ROOT/'delivery.json',pub);save(ROOT/'snapshot.json',d)
    print(d['at'],d['gpu'],d['disk_gib'],'GiB')
    print('issued',dict(Counter(v['state']for v in d['jobs'].values())),'S6 flags',d['issues'])
    for k,v in d['queues'].items():print(k,v['states'],v.get('issues'))
    print('assets',len(seen),sum(v['size']for v in pub['assets']),pub['issues'])
if __name__=='__main__':collect()
