"""One-shot R9 recovery evidence. Read only, retain the original registered owner."""
from p14.common import *
from p14 import r9 as plan
from p14.r9_forecast import REV
from pathlib import Path
from collections import Counter
import json
root=plan.ct.root(REV);scope=root/plan.LABEL;status=read(scope/'status.json');live=read(scope/'latest.json')
rows,seal=plan.load();tasks=status['tasks']
check(seal==status['registry']==live['registry'] and REV==status['source']==live['source'],'version')
check(status['deadline']is None and not status['kill_on_conversation_end']and not status['wall_deadline_enabled'],'timing')
old={k for k,t in tasks.items() if t.get('issued') and t['issued']<'2027-01-01T01:00'}
fresh={k for k,t in tasks.items() if t.get('issued') and k not in old}
check(len(old)==745 and all(tasks[k]['stage']=='done' for k in old),'checkpoint')
sent=Counter()
with (scope/'controller.log').open() as f:
 for line in f:
  part=line.split()
  if len(part)>2 and part[1]=='submitted' and part[2].startswith(plan.PREFIX):sent[part[2]]+=1
check(all(sent[k]==1 for k in old|fresh),'submission duplicate or missing')
remaining={k for k,t in tasks.items() if t['stage']=='new'}
check(len(fresh)+len(remaining)==145 and not (old&fresh),'new area')
phys=0; jobs=[];receipts=[]; unissued_owners=[]
for k in sorted(old|fresh):
 t=tasks[k]
 check((root/(k+'.issued')).read_text().strip()==REV,'issuer identity')
 if t['stage']=='done':
  item=plan.ct.verified(REV,plan.LABEL,k)
  check(not t.get('blocked'),'blocked')
  if k in old:phys+=int(t.get('physical')or 0)
  if k in fresh:
   check(item['learned'] and len(item['groups'])==len(plan.sim.worlds(rows[k]['args'][0])),'new deployment')
   for g in item['groups']:
    check(len(g['rows'])==17 and len({r['input_sha']for r in g['rows']})==1,'paired rollout')
    check(sha(root/k/('field-'+str(g['slot']))/'trace.npz')==g['digest'],'trace')
 if t.get('assets'):
  a=read(PUB/'complete'/(k+'.json'))
  check(sorted(x['id']for x in a['assets'])==sorted(t['assets']),'receipt parity')
  for x in a['assets']:
   check(x['source']==REV and x['state']=='uploaded','remote receipt')
   receipts.append([x['id'],x['name'],x['size'],'sha256:'+x['sha256']])
 if k in fresh:
  jobs.append(dict(name=k,issued=t['issued'],stage=t['stage'],ended=t.get('ended'),positions=t.get('physical'),assets=t.get('assets',[])))
for k in remaining:
 if (root/(k+'.issued')).exists():unissued_owners.append(k)
check(phys==30591 and len({r[0]for r in receipts})==len(receipts),'initial checkpoint, unique publication')
start=min(tasks[k]['issued'] for k in fresh)
data=dict(revision=REV,seal=seal,as_of=status['at'],live_at=live['at'],last_previous_completion=max(tasks[k]['ended'] for k in old),
 first_new_issuance=start,old_done=len(old),old_positions=phys,issued_after_wait=len(fresh),
 post_wait_counts=dict(Counter(tasks[k]['stage']for k in fresh)),not_issued=len(remaining),
 newly_issued_after_snapshot=unissued_owners,old_reissued=sum(max(0,sent[k]-1)for k in old),tasks=dict(Counter(v['stage']for v in tasks.values())),
 first_after_wait=sorted(jobs,key=lambda x:(x['issued'],x['name']))[:12],
 completed_by_phase=dict(Counter(rows[k]['args'][0]for k,t in tasks.items()if t['stage']=='done')),
 physical_total=sum(int(t.get('physical') or 0)for t in tasks.values() if t['stage']=='done'),receipts=len(receipts),
 free_gib=live['free_gib'],admission_gib=plan.FREE_GIB,issues=live['issues'],upload_issues=live['upload_issues'],
 holds=live['holds'],active=live['active'],eligible_new=sum(t['stage']=='new'and all(tasks[j]['stage']=='done' for j in rows[k]['needs'])for k,t in tasks.items()),
 deadline=status['deadline'],wall_deadline_enabled=status['wall_deadline_enabled'],kill_on_conversation_end=status['kill_on_conversation_end'])
data['first_post_wait_receipt']=read(PUB/'complete'/(plan.key(19017)+'.json'))['assets'][0]
data['receipt_total_bytes']=sum(r[2] for r in receipts)
data['peak_running']=read(scope/'collection.json')['high_water']
data['deadline']=status['deadline']
print(json.dumps(data,ensure_ascii=False,indent=1))
