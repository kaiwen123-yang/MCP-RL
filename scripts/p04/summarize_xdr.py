"""Compact population tables from an XDR receipt snapshot. No access to the simulator."""
from pathlib import Path
from statistics import median
from collections import Counter
import hashlib,json,csv
BASE=Path(__file__).resolve().parents[2]/'results/terrain_memory/p04'
FOLDER=BASE/'xdr'
def read(p):return json.loads(p.read_bytes())
def save(name,rows):
    if not rows:return
    with (FOLDER/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def med(values):
    keep=[v for v in values if v is not None]
    return round(median(keep),6) if keep else None
def main():
    p=read(FOLDER/'domains.json')
    assert hashlib.sha256((FOLDER/'domains.json').read_bytes()).hexdigest()=='0e827a2e016b8b986bcf726781c78a547d5872d96adfc468668c8ec1d7e29d82'
    s=read(BASE/'snapshot.json');book=s['rows']
    receipts=read(FOLDER/'ledger.json') if (FOLDER/'ledger.json').is_file() else {}
    assert p['positions']==len(p['parents'])==72 and p['planned_branches']==288
    assert set(receipts)<={x['id'][8:] for x in p['parents']}
    output=[];pairs=[];branches=[]
    for x in p['parents']:
        k=x['id'][8:];t=book.get(k,{});r=receipts.get(k,{})
        state=t.get('state','unissued')
        if r:
            assert r['receipt_sha256']==t['sha256'] and r['lease_sha']==t['lease_sha']
            assert len(r['branches'])+r['unissued']==4
        entry=r.get('entry',{})
        meta={h:x[h] for h in ['parent','tier','medium','route']}
        output.append(dict(**meta,state=state,status=r.get('status',t.get('status')),
            assigned_mu=x['hard_mu'],load_kg=x['load_kg'],initial_vy=x['vy_m_s'],initial_yaw=x['yaw_rad'],
            specimen=x['specimen'],qualified=r.get('entry_qualified'),min_speed=entry.get('minimum'),
            actual_cut=entry.get('tick'),prefix_verified=r.get('prefix_verified'),physical_verified=r.get('physical_effect_verified'),
            both_cards_verified=r.get('pair_verified'),verified_branches=r.get('verified_branches'),
            observed=len(r.get('branches',{})) if r else t.get('closed',0),passes=r.get('successes'),
            blocked=r.get('blocked'),failure_class=r.get('failure_class'),receipt_sha256=r.get('receipt_sha256')))
        if not r:continue
        for card,ticks in p['cards'].items():
            records=[]
            for arm in p['arms']:
                v=r['branches'].get(card+'-'+arm)
                records.append(v)
                if v is None:continue
                h=v.get('hard') or {};ph=v.get('physical') or {}
                if v.get('completed'):
                    assert v['window'][1]-v['window'][0]==ticks
                    assert v['ticks']==ticks+2000 and h['samples']==v['ticks'] and h['rows']==190*v['ticks']
                    assert v['still200']==v['hold_last200']['measured_still']
                    assert v['strict_brake_eligible']==v['hold_last200']['reference_still']
                if v.get('success'):
                    assert v['completed'] and v['hard_verified'] and v['port_verified'] and v['inherited_fulfilled']
                    assert not v.get('unbound_lift_ticks')
                    if ticks==750:assert v['strict_brake_eligible'] and v['still200']
                branches.append(dict(**meta,card=card,arm=arm,hard_rows=h.get('rows'),hard_bad_ticks=h.get('bad_ticks'),
                    hard_contacts=ph.get('loaded_hard_contacts'),moving_soft=ph.get('moving_loaded_soft_samples'),
                    moment_Nm=ph.get('peak_moment_Nm'),**{n:v.get(n) for n in ('steps','completed','success','stop','failure_class',
                    'input_margin_rad','port_verified','strict_brake_eligible','still200','restart','actual_launches',
                    'policy_force_verified','changed_force_inputs','prep','first_lift_ms','directed_progress_m','work_J','slip_m','peak_force_N')}))
            a,b=records
            if a is None or b is None:continue
            full=bool(a['completed'] and b['completed'])
            verified=bool(full and card in r.get('effects',{}) and r.get('entry_qualified') and r.get('prefix_verified') and
                all(z.get('physical',{}).get('verified') and z['port_verified'] and z['hard_verified'] for z in (a,b)))
            def diff(k,scale=1):
                if verified and a[k] is not None and b[k] is not None:return round((b[k]-a[k])*scale,8)
            pairs.append(dict(**meta,card=card,full=full,verified=verified,pd9=a['success'],student=b['success'],
                progress_mm=diff('directed_progress_m',1000),work_J=diff('work_J'),slip_mm=diff('slip_m',1000),
                peak_force_N=diff('peak_force_N'),lift_ms=diff('first_lift_ms'),
                first_control_change_ms=r.get('effects',{}).get(card,{}).get('u')))
    save('starts.csv',output);save('cards.csv',branches);save('pairs.csv',pairs)
    totals=[]
    for tier in ['all',*p['tiers']]:
        def chosen(x):return tier=='all' or x['tier']==tier
        parents=[v for v in output if chosen(v)]
        for card in p['cards']:
            rows=[v for v in branches if chosen(v) and v['card']==card]
            observed=[v for v in pairs if chosen(v) and v['card']==card]
            valid=[v for v in observed if v['verified']]
            totals.append(dict(tier=tier,card=card,allocated_parents=len(parents),terminal_parents=sum(x['state']=='ended' for x in parents),
                eligible_parents=sum(bool(x['qualified']) for x in parents),terminal_branches=len(rows),
                complete=sum(bool(x['completed']) for x in rows),reference200=sum(bool(x['strict_brake_eligible']) for x in rows),
                measured200=sum(bool(x['still200']) for x in rows),
                pd9_pass=sum(bool(x['success']) for x in rows if x['arm']==p['arms'][0]),
                student_pass=sum(bool(x['success']) for x in rows if x['arm']==p['arms'][1]),
                pairs_with_both_records=len(observed),pairs_verified=len(valid),
                pd9_alone=sum(bool(x['pd9'] and not x['student']) for x in observed),
                student_alone=sum(bool(x['student'] and not x['pd9']) for x in observed),
                **{key+'_median':med([x[key] for x in valid]) for key in ('progress_mm','slip_mm','work_J','peak_force_N')}))
    save('summary.csv',totals)
    print(s['at'],len(receipts),'parent receipts,',len(branches),'terminal cards,',len(pairs),'pairs',
          dict(Counter(x['state'] for x in output)))
if __name__=='__main__':main()
