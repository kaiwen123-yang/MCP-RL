from p07.pulse import *
from pathlib import Path
from datetime import datetime
from collections import Counter
from zoneinfo import ZoneInfo
def getcpu():
 return int(dict(a.split() for a in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
def clock():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def size(path):
 return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()and not p.is_symlink())
before=time.monotonic();c0=getcpu()
v=health();v['status_rev']=revision()
v['operational_state']=read(BOOK/'state.json')
tally=Counter()
v['increased']={}
for k,rev in [('wide','6d5877389749'),('menu','3e2958d41b69'),('rank','3e2958d41b69')]:
 path=BASE/('MCP-RL-p04-'+rev)/'work/p04'/('S7-'+k)
 z=read(path/'status.json')
 check(z['source'].startswith(rev) and z['plan']==sha(path/'plan.json'),'registered GPU cohort')
 v['increased'][k]=dict(source=z['source'],states=z['counts'],issues=z['issues'],finished=z.get('finished'))
extra=list(BASE.glob('MCP-RL-p04-*/work/p04/S7-extra/status.json'))
if len(extra)==1:
 s=read(extra[0]);check(s['plan']==sha(extra[0].parent/'plan.json'),'extension plan')
 v['increased']['extra']=dict(source=s['source'],states=s['counts'],issues=s['issues'],finished=s.get('finished'),blocks=s['blocks'])
 rem=extra[0].parents[1]/'P07-throughput'
 if (rem/'latest.json').is_file():
  q=read(rem/'latest.json');v['highwater']=read(rem/'state.json')['peak_mib'];v['extra_watch']=q['at']
v['highmem']=[]
v['menus']=[]
v['instant']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,utilization.memory,power.draw','--format=csv,noheader,nounits'],text=True).strip()
v['allocations']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines()
v.update(gait=[],predictors=[],diagnostics=[],native=[],waiting=[],recovered=[],incidents=[],agents=[],bytes={},verified=[])
for key,sub in [('7ee742344082','S7-night'),('2cf62c9ff9cc','P7X-queue')]:
 loc=BASE/('MCP-RL-p04-'+key)/'work/p04'/sub
 meta=read(loc/'status.json')
 check(meta['source'][:12]==key and meta['plan']==sha(loc/'plan.json'),'overnight source')
 v[sub]=dict(states=dict(Counter(e.get('stage',e.get('state'))for e in meta['rows'].values())),
       source=meta['source'],held=meta.get('held'),phase=meta.get('phase'),finished=meta.get('finished'),issues=meta.get('issues',meta.get('errors')),admission=meta.get('admission',meta.get('activated')))
v['gates']=[]
for p in sorted([*POOL.glob('P04-dev-?7-*.json'),*POOL.glob('P04-dev-P7X-*.json')]):
 job=read(p);tag=p.stem;d=Path(job['runtime'])/'work/p04'/tag
 check(job['job']==tag,'task mismatch')
 check(d.parents[2].name=='MCP-RL-p04-'+(d.parent/(tag+'.issued')).read_text().strip()[:12],'issued source')
 if job['state']=='ended' and job['exit_code']!=0:
  error=read(d/'error.json').get('message','')if (d/'error.json').exists()else ''
  v['incidents'].append(dict(task=tag,exit_code=job['exit_code'],ended=job['ended'],message=error,log=sha(d/'progress.jsonl')if (d/'progress.jsonl').exists() else None));continue
 if job['state']=='waiting':v['waiting'].append(tag);continue
 if job['state']=='running':
  case='GPU' if job['demand']['gpu_mib'] else 'CPU'
  pid=job['pid'];alive=Path('/proc',str(pid)).exists()
  tally[case]+=int(alive)
  v['agents'].append(dict(job=tag,pid=pid,device=case,active=alive,since=job['started']))
 fin=job['state']=='ended'
 if fin:
  v['bytes'][tag]=size(d)
  proof=D/'complete'/p.name
  if proof.is_file():
   val=read(proof);check(val['ticket_sha256']==sha(p),'delivery')
   v['verified']+=val['assets']
 if tag.startswith((PREFIX+'wide-',PREFIX+'rank-',PREFIX+'extra-')):
  live=read(d/'live.json')if(d/'live.json').exists()else {}
  cfg=read(d/'start.json')if(d/'start.json').exists()else {}
  rec=dict(job=tag,complete=fin,started=job['started'],**{k:cfg[k]for k in ('arm','seed','batch','schedule','delay_samples','initial','trainable','strata')if k in cfg})
  rec.update({k:live[k] for k in ('step','optimizer_steps','loss','elapsed_s','samples_s','allocated','reserved','phase','block_deltas')if k in live})
  if rec.get('step',0)>0:
   check(rec['optimizer_steps']==rec['step']and min(rec['block_deltas'])>0,'no model update')
  if fin:
   _,r=complete(tag)
   check(r['roundtrip'] and r['optimizer_steps']==2048 and r['checkpoint']==sha(d/'weights.pt'),'weights changed')
   rec.update(test=r['test'],stress=r['stress'],checkpoint=r['checkpoint'])
  v['highmem'].append(rec)
 if tag.startswith(PREFIX+'menu-')and fin:
  _,r=complete(tag)
  check(r['roundtrip']and r['prediction_sha']==sha(d/'predictions.npz'),'menu changed')
  v['menus'].append({k:r[k]for k in ('arm','seed','queries','groups','summary','weight')})
 if tag.startswith(PREFIX+'gait-')and(d/'progress.jsonl').exists():
  start=read(d/'start.json');rows=[json.loads(z)for z in (d/'progress.jsonl').read_bytes().splitlines()if z.strip().endswith(b'}')]
  if not rows:continue
  row=rows[-1];u=row['update'];check(u==len(rows)and row['optimizer_steps']==32*u and row['actor_delta']>0,'gait update')
  v['gait'].append(dict(task=tag,seed=start['seed'],arm=start['arm'],initial=start['initial_sha256'],matrix=start['schedule_sha256'],update=u,decisions=row['policy_decisions'],steps=row['optimizer_steps'],actor_delta=row['actor_delta'],totals=row['totals'],rate=row['decisions_s'],elapsed=row['elapsed_s'],last20_s=statistics.median(k['last_update_s']for k in rows[-20:]),tail=[[k['at'],round(k['last_update_s'],2)] for k in rows[-120:]],complete=fin))
 if tag.startswith((PREFIX+'final-',PREFIX+'compare-')):
  live=read(d/'live.json')if(d/'live.json').exists()else {}
  state=dict(task=tag,complete=fin,started=job['started'],step=live.get('step',0),phase=live.get('phase'))
  if (d/'progress.jsonl').exists():
   progress=[json.loads(l)for l in (d/'progress.jsonl').read_bytes().splitlines()if l.strip().endswith(b'}')]
   if progress:
    end=progress[-1];check(end['optimizer_steps']==end['step'] and min(end['trunk_delta'],end['decoder_delta'])>0,'forecast update')
    state.update({i:end.get(i) for i in ('step','loss','optimizer_steps','samples_s','trunk_delta','decoder_delta','reserved','elapsed_s')})
    state['first_loss']=progress[0]['loss']
  if fin:
   f,r=complete(tag)
   check(r['optimizer_steps']==2048 and r['roundtrip']and r['checkpoint']==sha(d/'weights.pt')and sha(d/'predictions.npz')==r['prediction_sha'],'model hashes')
   state.update(ended=job['ended'],schedule=r['config']['schedule'],initial=r['config']['initial'],checkpoint=r['checkpoint'],test=r['summary']['test'],params=r['config']['trainable'])
   if (d/'recovery.json').exists():v['recovered'].append(read(d/'recovery.json')['original'])
  v['predictors'].append(state)
 if fin and tag.startswith(PREFIX+'aged-'):
  v['diagnostics'].append(dict(job=tag,scores={i:{k:v['overall'][k] for k in ('n','time_mae_ms','risk_brier','peak_mae_N','risk_missed','risk_false_alarms')} for i,v in read(d/'scores.json').items()}))
 if fin and tag.startswith('P04-dev-P7-update-'):
  u=read(d/'result.json')
  v['gates'].append({k:u.get(k)for k in ('id','blocked','status','n','batch','heldout','accepted_steps','mean_effect','median_effect','history')})
 if tag.startswith(('P04-dev-J7-', 'P04-dev-P7-h-','P04-dev-P7X-')):
  rec=dict(task=tag,complete=fin,started=job['started'],ended=job.get('ended'),cases=[])
  for f in sorted(d.glob('*/result.json')):
   if not f.parent.name.startswith(('short_brake-','hidden_hold-')):continue
   z=read(f)
   if 'steps' not in z:continue
   rec['cases'].append(dict(name=f.parent.name,success=z['success'],n=z['steps'],slip=z.get('slip_m'),peak=z.get('peak_force_N'),work=z.get('work_J'),progress=z.get('directed_progress_m'),fourth=(z.get('clock_audit',{}).get('fourth')or{}).get('confirmed_ms'),file_sha=sha(f),size=size(f.parent),stamp=datetime.fromtimestamp(f.stat().st_mtime,ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')))
  v['native'].append(rec)
v['active_workers']=dict(tally)
v['old_release']=[read(p)['assets'][0] for p in sorted((D/'complete').glob('P04-dev-S6-*.json'))]
v['recent_delivery']=[]
for line in (BASE/'MCP-RL-p04-23bd65f0fc12/work/p04/release.log').read_text().splitlines():
 h=line.split()
 if len(h)==4 and h[1].endswith('.tar')and h[2].isdigit()and h[0].startswith('2026-12-14'):v['recent_delivery'].append([h[0],int(h[2])])
v['recent_delivery']=v['recent_delivery'][-85:]
if time.monotonic()-before<1:time.sleep(1-(time.monotonic()-before))
v['cpu']=round((getcpu()-c0)/1e6/(time.monotonic()-before),2)
v['completed_audit_at']=clock()
print(json.dumps(v,ensure_ascii=False,allow_nan=False))
