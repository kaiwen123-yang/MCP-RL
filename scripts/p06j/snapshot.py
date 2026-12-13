"""PC only. Fetch status, proofs, and small readouts. Raw trajectory and model files stay on D57."""
import csv,json,subprocess
from pathlib import Path
DEST=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06j'
REMOTE=r"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
base=Path('/root/autodl-tmp')
leases=base/'MCP-RL-w61-joint/work/w61/pool/jobs'
proof=read(base/'P04-release-20261212-d57/delivery.json')
assets={a['id']:a for a in proof['assets'] if a['name'].startswith('P04-dev-J6-')}
out=dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),queues={},jobs={},delivery=dict(
    at=proof['at'],shared_count=proof['verified'],issues=proof['issues'],assets=list(assets.values())))
for f in base.glob('MCP-RL-p04-*/work/p04/j6-*/status.json'):
 out['queues'][f.parents[3].name]=read(f)
for f in sorted(leases.glob('P04-dev-J6-*.json')):
 j=read(f);k=f.stem;d=Path(j['runtime'])/'work/p04'/k
 src=(d.parent/(k+'.issued')).read_text().strip()
 assert j['job']==k and d.parents[2].name=='MCP-RL-p04-'+src[:12] and j['demand']['gpu_mib']==0
 info=out['jobs'][k]=dict(source=src,lease_sha=sha(f),**{n:j.get(n) for n in ('state','exit_code','pid','started','ended','slots')})
 r=d/'result.json' if j['state']=='ended' else d/'status.json'
 if not r.exists():continue
 z=read(r)
 assert z['id']==k
 info.update(receipt_sha=sha(r),**{n:z.get(n) for n in ('active','blocked','successes','planned','unissued','status','error','entry_qualified','reason','branch_steps','pilot_verified','checks','paired','readback','reused')})
 info['rows']={}
 for name,v in z.get('rows',{}).items():
  item=info['rows'][name]={n:v.get(n) for n in ('stop','completed','success','failure_class','technical_error','ticks','steps','clock_sha256','hard','hold_last200','inherited_fulfilled','port_verified','policy_force_verified','changed_force_inputs','unbound_lift_ticks','directed_progress_m','work_J','slip_m','peak_force_N','model','online','clock_audit','late_count','physical','prewrite_refusal','applied_margin_rad','mapped_ticks','applied_ticks')}
  item['nonzero_applied']=(v.get('transfer') or {}).get('nonzero_applied')
  item['latency']=(v.get('latency') or {}).get('all')
  if (d/(name+'.error')).is_file():item['error']=(d/(name+'.error')).read_text()[-760:]
 ids=[x for x in assets.values() if x['name'].rsplit('-',1)[0]==k]
 if ids:
  rec=read(base/'P04-release-20261212-d57/complete'/f.name)
  assert rec['ticket_sha256']==sha(f) and ids==rec['assets'] and all(x['source']==src and x['state']=='uploaded' for x in ids)
  info['assets']=[a['id'] for a in ids]
print(json.dumps(out,allow_nan=False))
"""
def main():
    z=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57','export CODEX_HOOK=0; /root/miniconda3/bin/python -B -'],input=REMOTE.encode()))
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/'snapshot.json').write_bytes((json.dumps(z,sort_keys=True,ensure_ascii=False,indent=1)+'\n').encode())
    table=[]
    for k,j in z['jobs'].items():
        for name,r in j.get('rows',{}).items():
            c=r['clock_audit'] or {};ev=c.get('fourth') or {}
            t=(r['online'] or {}).get('forward',{})
            table.append(dict(lease=k,branch=name,**{x:r[x] for x in ('completed','success','stop','failure_class','steps',
                'policy_force_verified','nonzero_applied','late_count','directed_progress_m','work_J','slip_m','peak_force_N')},
                applied_margin_rad=r.get("applied_margin_rad"),refusal_tick=(r.get("prewrite_refusal") or {}).get("tick"),still200=(r['hold_last200'] or {}).get('measured_still'),rechecked=c.get('rebuilt_frames'),
                forward_p50_ms=t.get('p50_ms'),forward_p95_ms=t.get('p95_ms'),forward_p99_ms=t.get('p99_ms'),
                fourth_confirmed_ms=ev.get('confirmed_ms'),fourth_observed_after_touch_ms=ev.get('available_ms'),
                lifts=len(c.get('post_lifts',[])),confirmed=c.get('confirmed'),censored=c.get('incomplete')))
    if table:
        with (DEST/'branches.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
    print(z['at'],len(z['jobs']),'leases',len(table),'records',sum(bool(r['steps']) for r in table),'with physics',len(z['delivery']['assets']),'assets')
if __name__=='__main__':main()
