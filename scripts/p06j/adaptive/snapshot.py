"""Read small J6A proofs via SSH. Refresh paired tables, keep missing/incomplete outcomes explicit."""
from pathlib import Path
import csv,collections,hashlib,json,statistics,subprocess
ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'results/terrain_memory/p06j/adaptive'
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
out['assets']=[a for a in delivery['assets'] if a['name'].startswith('P04-dev-J6A-')]
for f in root.glob('MCP-RL-p04-*/work/p04/j6-adaptive*/status.json'):
 out['queues'][f.parents[3].name]=read(f)
for f in sorted(pool.glob('P04-dev-J6A-*.json')):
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
   data['full_replay']=z['readback'][label]['full'];data['adaptive']=z['readback'][label].get('adaptive')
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
def collect():
    q=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57','export CODEX_HOOK=0; /root/miniconda3/bin/python -B -'],input=QUERY.encode()))
    (DEST/'status.json').write_bytes((json.dumps(q,indent=1,sort_keys=True,ensure_ascii=False)+'\n').encode())
    return q

def summarize(q):
    plan=json.loads((DEST/'plan.json').read_bytes())
    extra=json.loads((DEST/'addendum.json').read_bytes())
    amended={s['parent']:s for s in extra['positions'] if s['parent']>=92}
    previous=json.loads((DEST/'anchors.json').read_bytes()) if (DEST/'anchors.json').is_file() else {}
    table=[];summary=[]
    for spec in plan['parents']:
        if spec['parent'] in amended:spec=amended[spec['parent']]
        i=spec['parent'];domain=spec['domain']
        job=q['jobs'].get(domain['id'],{})
        records=job.get('records',{})
        controls=records.get('controls',{})
        arms=spec['arms'] if i>=92 else ['base','fixed',*spec['arms'],'early_fixed','early']
        ext=q['jobs'].get('P04-dev-J6A-early-%02d'%i,{}).get('records',{})
        for card in spec['cards']:
            for arm in arms:
                label=card+'-'+arm
                data=ext if i<92 and arm.startswith('early') else records
                r=data.get('observed',{}).get(label,{})
                if i<92 and arm=='early_fixed':
                    r=data.get('controls',{}).get(card+'-early_fixed',{})
                    if not r:r=previous.get(str(i)+'-'+card,{}).get('early_fixed',{}).get('measurements',{})
                if i<92 and arm in ('base','fixed'):r=controls.get(card if arm=='base' else card+'-fixed',{})
                c=data.get('paired',{}).get(label,{})
                aux=r.get('adaptive') or {};fourth=r.get('fourth') or {}
                state='full' if r.get('completed') else ('interrupted' if r else 'entry_failed' if job.get('status') in ('no_source','no_decision') else 'pending')
                activity='unavailable'
                if c.get('common_valid'):activity='same_commands' if c['matches_base'] else 'active'
                row=dict(parent=i,registration='supplement' if arm in ('early','early_fixed') else 'primary',
                    source='prior' if i in (5,49) and arm in ('base','fixed','early_fixed') else 'new',
                    cohort='development' if i<92 else 'heldout',tier=domain['tier'],medium=domain['medium'],
                    direction=domain['route'],card=card,arm=arm,status=state,activity=activity,
                    fourth_ms=fourth.get('confirmed_ms'),fourth_span_ms=fourth.get('peak_interval_ms'),
                    **{key:r.get(key) for key in ('success','stop','failure','peak_N','peak_after_release_ms','post_peak_N','max_4ms_Ns','max_20ms_Ns','max_60ms_Ns','excess_BW_Ns','impulse_Ns','work_J','post_absolute_J','post_positive_J','post_negative_J','post_work_per_m','slip_m','directed_progress_m','lifts','confirmed','port','cache_hits','new_forwards')},
                    **{key:aux.get(key) for key in ('decisions','load_changes','braking','sensitive_to_cost','sensitive_to_lf')},
                    **{key:c.get(key) for key in ('prefix_ticks','cmd_after_onset_ms','grf_after_onset_ms','joint_nonworse','delta_peak_N','delta_max_4ms_Ns','delta_max_20ms_Ns','delta_impulse_Ns','delta_excess_BW_Ns','delta_work_J','delta_post_work_per_m','delta_slip_m','delta_directed_progress_m')})
                table.append(row)
    assert len(table)==184 and len({(x['parent'],x['card'],x['arm']) for x in table})==184
    save('positions.csv',table)
    for cohort in ('development','heldout'):
        for card in ('short_brake','hidden_hold'):
            for arm in [*plan['methods'],'early_fixed','early']:
                t=[v for v in table if v['arm']==arm and v['card']==card and v['cohort']==cohort]
                a=[v for v in t if v['activity']=='active']
                summary.append(dict(cohort=cohort,card=card,arm=arm,n=len(t),full=sum(v['status']=='full' for v in t),
                 entry_failed=sum(v['status']=='entry_failed' for v in t),interrupted=sum(v['status']=='interrupted' for v in t),
                 pending=sum(v['status']=='pending' for v in t),success=sum(v['success'] is True for v in t),
                 fourth_confirmed=sum(v['fourth_ms'] is not None for v in t),active_pairs=len(a),
                 unchanged_pairs=sum(v['activity']=='same_commands' for v in t),
                 nonworse_active=sum(v['joint_nonworse'] is True for v in a),
                 **{k:med([v[k] for v in a if v[k] is not None]) for k in ('delta_peak_N','delta_max_4ms_Ns','delta_max_20ms_Ns','delta_impulse_Ns','delta_work_J','delta_slip_m','delta_directed_progress_m')}))
    save('summary.csv',summary)
    print(q['at'],len(q['jobs']),'leases',dict(collections.Counter(v['status'] for v in table)),len(q['assets']),'verified assets')
    for v in table:
        if v['cohort']=='development' and v['status']=='full':
            print(v['parent'],v['card'],v['arm'],v['activity'],*(round(v[k],4) if v[k] is not None else None for k in ('peak_N','max_20ms_Ns','slip_m','work_J','fourth_ms','load_changes','braking')))
if __name__=='__main__':
    import sys
    summarize(json.loads((DEST/'status.json').read_bytes()) if '--offline' in sys.argv else collect())
