"""Read small J6I proofs via SSH. Refresh paired tables, keep missing/incomplete outcomes explicit."""
from pathlib import Path
import csv,collections,hashlib,json,statistics,subprocess
ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'results/terrain_memory/p06j/impact'
QUERY=r"""
from pathlib import Path
import json,datetime,hashlib
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
root=Path('/root/autodl-tmp')
pool=root/'MCP-RL-w61-joint/work/w61/pool/jobs'
out=dict(at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),
    jobs={},queues={})
delivery=read(root/'P04-release-20261212-d57/delivery.json')
out['assets']=[a for a in delivery['assets'] if a['name'].startswith('P04-dev-J6I-')]
for f in root.glob('MCP-RL-p04-*/work/p04/j6-impact*/status.json'):
 out['queues'][f.parents[3].name]=read(f)
for f in sorted(pool.glob('P04-dev-J6I-*.json')):
 j=read(f);k=f.stem;d=Path(j['runtime'])/'work/p04'/k
 src=(d.parent/(k+'.issued')).read_text().strip()
 assert k==j['job'] and d.parents[2].name=='MCP-RL-p04-'+src[:12] and j['demand']['gpu_mib']==0
 v=out['jobs'][k]=dict(source=src,lease_sha=sha(f),**{a:j.get(a) for a in ('state','exit_code','started','ended','pid')})
 terminal=j['state']=='ended'
 h=d/('result.json' if terminal else 'status.json')
 if not h.is_file():continue
 q=read(h)
 v.update({a:q.get(a) for a in ('status','active','error','reason','blocked','unissued','planned','successes','common_plant_steps','branch_steps')})
 v['branch_records']=list(q['rows'])
 if terminal:v['receipt_sha']=sha(h)
 if (d/'measures.json').exists():
  z=read(d/'measures.json')
  if terminal and q.get('measurements'):assert sha(d/'measures.json')==q['measurements']
  v['records']={a:z[a] for a in ('observed','controls','paired')}
  for label,data in z['observed'].items():
   assert data['receipt']==sha(d/label/'result.json')
   data['full_replay']=z['readback'][label]['full']
   data['order_checks']=z['readback'][label].get('verified_offsets')
 if terminal and not j['exit_code'] and any(x['name'].rsplit('-',1)[0]==k for x in out['assets']):
  proof=read(root/'P04-release-20261212-d57/complete'/f.name)
  assert proof['ticket_sha256']==sha(f) and all(a in out['assets'] and a['state']=='uploaded' for a in proof['assets'])
  v['assets']=[a['id'] for a in proof['assets']]
print(json.dumps(out,allow_nan=False))
"""
def save(name,rows):
    if not rows:return
    with (DEST/name).open('w',encoding='utf8',newline='') as f:
        q=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');q.writeheader();q.writerows(rows)
def med(xs):
    return round(statistics.median(xs),6) if xs else None
def main():
    source=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-T','autodl-d57','export CODEX_HOOK=0; /root/miniconda3/bin/python -B -'],input=QUERY.encode()))
    (DEST/'status.json').write_bytes((json.dumps(source,sort_keys=True,indent=1,ensure_ascii=False)+'\n').encode())
    panel=json.loads((DEST/'plan.json').read_bytes())
    table=[];summary=[]
    for spec in panel['positions']:
        i=spec['parent'];category=spec['domain']['tier'];job=source['jobs'].get(spec['domain']['id'],{})
        z={k:dict(items) for k,items in job.get('records',{}).items()}
        if i!=80:
            retry=source['jobs'].get('P04-dev-J6I-r1-%02d'%i,{})
            for k,items in retry.get('records',{}).items():z.setdefault(k,{}).update(items)
            if retry:job=retry
        if i in (5,49) and (DEST/'recovered.json').exists():
            old=source['jobs'][spec['domain']['id']]
            rec=json.loads((DEST/'recovered.json').read_bytes())[str(i)]
            assert rec['observed']['short_brake-normal']['parent_receipt']==old['receipt_sha']
            for k,items in rec.items():
                if k!='controls':assert not set(items)&set(z.get(k,{}))
                z.setdefault(k,{}).update(items)
        for card in spec['cards']:
            for arm in panel['arms']:
                label=card+'-'+arm
                r=z.get('controls',{}).get(card) if arm=='base' else z.get('observed',{}).get(label)
                r=r or {};f=r.get('fourth') or {};c=z.get('paired',{}).get(label,{})
                outcome='physical_recovered' if r.get('verified_physics') else 'complete' if r.get('completed') else ('interrupted' if r else 'not_entered' if job.get('status') in ('no_source','no_decision') else 'pending')
                good=bool(c.get('common_valid') and c['original_pass'] and c['candidate_pass'] and c['fourth_confirmed'] and
                        (r.get('edits') or {}).get('verified') and c['cmd_after_onset_ms'] is not None and
                        c['grf_after_onset_ms'] is not None and c['delta_peak_N']<0)
                table.append(dict(parent=i,tier=category,role='anchor' if i in (5,49) else 'random',card=card,arm=arm,
                    outcome=outcome,available=bool(r),success=r.get('success'),stop=r.get('stop'),fourth_ms=f.get('confirmed_ms'),
                    fourth_longest_ms=f.get('peak_interval_ms'),confirmed=r.get('confirmed'),lifts=r.get('lifts'),
                    edited=(r.get('edits') or {}).get('verified'),**{k:r.get(k) for k in ('peak_N','peak_foot','peak_soft','peak_after_release_ms',
                    'max_4ms_average_N','peak_p999_N','above400_ms','impulse_near_peak_Ns','directed_progress_m','work_J','slip_m','port','cache_hits','new_forwards')},
                    **{k:c.get(k) for k in ('common_valid','same_fourth','delta_peak_N','peak_drop_pct','delta_max_4ms_average_N',
                    'delta_work_J','delta_slip_m','delta_directed_progress_m','prefix_ticks','cmd_after_onset_ms','grf_after_onset_ms')},
                    retained_and_lower=good if arm!='base' and r and not r.get('verified_physics') else None))
    for role in ('anchor','random'):
        for card in ('short_brake','hidden_hold'):
            for arm in panel['arms']:
                t=[x for x in table if (x['role'],x['card'],x['arm'])==(role,card,arm)]
                valid=[x for x in t if x['common_valid']]
                summary.append(dict(role=role,card=card,arm=arm,registered=len(t),observed=sum(x['available'] for x in t),
                        physical_recovered=sum(x['outcome']=='physical_recovered' for x in t),interrupted=sum(x['outcome']=='interrupted' for x in t),not_entered=sum(x['outcome']=='not_entered' for x in t),
                        passed=sum(x['success'] is True for x in t),fourth=sum(x['fourth_ms'] is not None for x in t),
                        paired_complete=len(valid),retained_and_lower=sum(bool(x['retained_and_lower']) for x in t),
                        median_peak_delta_N=med([x['delta_peak_N'] for x in valid]),
                        median_peak_pct_drop=med([x['peak_drop_pct'] for x in valid])))
    assert len(table)==140
    save('trials.csv',table);save('summary.csv',summary)
    print(source['at'],len(source['jobs']),'leases',sum(x['available'] for x in table),'observed including reused',len(source['assets']),'receipts')
    for x in table:
        if x['available'] and x['role']=='anchor':print(x['parent'],x['card'],x['arm'],x['success'],x['peak_N'],x['fourth_ms'],x['retained_and_lower'])
if __name__=='__main__':main()
