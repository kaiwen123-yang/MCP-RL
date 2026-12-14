"""Run once on the operator PC. No SSH-side edits, no dispatch."""
import sys,subprocess as sp,json,hashlib,statistics,datetime as dt
from pathlib import Path
Q=Path(__file__).resolve().parent
O=Q.parents[1]/'results/terrain_memory/p07'
O.mkdir(exist_ok=True,parents=True)
snap=Q/'fetch.py'
rev='009a9a285317f81b3a121be0d07f3ca17a27a3a1'
r=sp.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','autodl-d57',f'cd /root/autodl-tmp/MCP-RL-p04-{rev[:12]} && export CODEX_HOOK=0 PYTHONPATH=$PWD/scripts:$PWD/src OPENBLAS_NUM_THREADS=1 && work/envs/d57/bin/python -B -'],input=snap.read_bytes(),capture_output=True)
if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace')[-1000:])
s=json.loads(r.stdout);assert s['status_rev']==rev
for v in set(i['seed']for i in s['gait']):
 cohort=[j for j in s['gait']if j['seed']==v]
 assert len(set((i['initial'],i['matrix'])for i in cohort))==1
for tag in set(i['task'].split('-')[-1]for i in s['predictors']):
 cohort=[j for j in s['predictors']if j['task'].endswith(tag)and j['complete']]
 assert len(set(i['schedule'] for i in cohort))<=1
 assert len(set(i['initial'] for i in cohort if not '-tiny-'in i['task']))<=1
for kind in ('wide','rank'):
 for seed in (7661,7662,7663):
  sib=[i for i in s['highmem'] if i.get('seed')==seed and f'-{kind}-' in i['job']]
  assert len(set((i['initial'],i['schedule'],i['delay_samples']) for i in sib))<=1
print('extra',[(k,r['states'])for k,r in s['increased'].items()])
print('large',[(r['job'],r.get('step'),r.get('reserved'),round(r.get('samples_s',0))) for r in s['highmem'] if not r['complete']])
old=s.pop('old_release')
print('clock',s['completed_audit_at'],'resources',s['active_workers'],s['gpu'],s['cpu'],s['free_ram_gib'],'s6',len(old))
print('W61',[(k,v['states'],len(v['errors']))for k,v in s['queues'].items()])
print('gait',[(x['arm'],x['update'],x['last20_s'])for x in s['gait']][:8])
print('training',[(x['task'][11:],x['step'],int(x['complete']),round(x.get('elapsed_s',0))) for x in s['predictors']])
print('faults',[i['task'] for i in s['incidents'] if not i['task'].startswith(('P04-dev-S7-forecast-','P04-dev-S7-force-','P04-dev-S7-stress-'))])
if '--online' in sys.argv:
 known=s['verified']+old
 ids={i['id']:i for i in known}
 assert len(ids)==len(known)
 for rid in sorted(set(v['rid']for v in known)):
  d=json.loads(sp.check_output(['gh','api','repos/kaiwen123-yang/MCP-RL/releases/'+str(rid)]))
  assets={v['id']:v for v in d['assets']}
  for x in known:
   if rid!=x['rid']:continue
   y=assets[x['id']]
   assert d['tag_name']==x['tag'] and y['name']==x['name']and y['state']=='uploaded'and y['size']==x['size']and y['digest']=='sha256:'+x['sha256'] and y['browser_download_url']==x['url']
 s['online_check']=dict(older=len(old),p07=len(s['verified']),bytes=sum(i['size']for i in known),mode='metadata_sha256',ids=sorted(ids))
 print('verified',len(ids))
(O/'status.json').write_text(json.dumps(s,sort_keys=True,indent=1,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8',newline='\n')
