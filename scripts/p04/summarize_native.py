"""Offline P2 and P4 card arithmetic. No simulator, reruns, or deleted failures."""
import csv, json, math
from pathlib import Path
from statistics import median, mean
root=Path(__file__).resolve().parents[2]/'results/terrain_memory/p04'
dest=root/'native'
d=json.loads((root/'receipts/P2R-review.json').read_bytes())
extra=json.loads((dest/'port-go.json').read_bytes())
rows=d['rows']
all_keys=[x['logical_id'] or (x['parent'],x['name']) for x in rows]
assert len(rows)==d['closed']==d['issued']==len(set(all_keys))==372
assert d['planned']==428 and not d['issues']
assert sum(z['hard']['rows'] for z in rows)==d['hard_rows']==187084260
assert sum(z['hard']['bad_ticks'] for z in rows)==d['hard_bad']==0
assert all(not z['defaults'] and z['inherited_fulfilled'] for z in rows)
prefix=[x for r in d['parents'] for x in r['checks'].values()]
common=[x for x in prefix if 'metrics' in x]
go=[x for x in prefix if 'equal' in x]
assert len(common)==320 and len(go)==6
assert all(x['cut'] and len(x['metrics'])==4 and all(y['covered'] and y['identical'] for y in x['metrics'].values()) for x in common)
assert all(x['cut'] and x['matched'] and x['covered'] and all(x['equal'].values()) for x in go)
a=[x for x in rows if not x['mechanism_only']]
pilot=[x for x in rows if x['mechanism_only']]
assert {x['parent'] for x in pilot}=={0,15} and len(pilot)==46
assert {x['parent'] for x in a}==set(range(1,15)) and len(a)==326
assert all(x['pre200_moving'] for x in a)
assert sum(x['completed'] for x in a)==325
pulse=[x for x in a if x['lateral_impulse_Ns']]
assert len(pulse)==156 and sum(x['lateral_impulse_Ns']>0 for x in pulse)==78
assert all(x['pre_pulse_still'] and abs(abs(x['lateral_impulse_Ns'])-1.44)<1e-8 and
           abs(x['pulse_end_exclusive_s']-x['pulse_start_s']-.08)<1e-8 for x in pulse)
arms=['guard','hold_horizon','stand_restart','edge','notice50','reset_transfer_only','go_only']
def keyed(z):return z['parent'],z['duration'],z['arm']
book={keyed(x):x for x in a}
assert len(book)==len(a)
def subset(arm):return [x for x in a if x['arm']==arm and x['success'] is not None]
def write(name,table):
    with (dest/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
summary=[]
for arm in arms:
    q=subset(arm)
    no=[x for x in a if x['arm']==arm and x['hold_success'] is not None]
    summary.append(dict(arm=arm,parents=len(set(x['parent'] for x in q)),release=len(q),
        complete=sum(x['completed'] for x in q),restart=sum(x['restart'] for x in q),
        registered=sum(x['success'] for x in q),eligible_long=sum(x['strict_brake_eligible'] for x in q),
        still200_long=sum(x['strict_brake_eligible'] and x['still200'] for x in q),
        never=len(no),held=sum(x['hold_success'] for x in no),
        registered_under_400mm=sum(x['success'] and x['directed_progress_m']<.4 for x in q)))
write('counts.csv',summary)
def second(x):
    return x['markers'][1]['load40_ms'] if len(x['markers'])>=2 else None
def delta(y,x):
    return None if y is None or x is None else round(y-x,6)
table=[];paired=[]
for left,right in [('guard',arm)for arm in arms[1:]]+[('edge','notice50'),('stand_restart','reset_transfer_only')]:
    q=[]
    for y in subset(right):
        x=book[y['parent'],y['duration'],left]
        full=x['completed'] and y['completed']
        q.append(dict(left=left,right=right,parent=x['parent'],card=x['duration'],full=full,
            pass_left=x['success'],pass_right=y['success'],progress_mm=round(1000*(y['directed_progress_m']-x['directed_progress_m']),6) if full else None,
            lift_ms=delta(y['first_lift_ms'],x['first_lift_ms']),second_confirm_ms=delta(second(y),second(x)) if full else None,
            recovery_ms=delta(y['recovery100_after_load_ms'],x['recovery100_after_load_ms']) if full else None))
    paired.extend(q)
    for name in ('progress_mm','lift_ms','second_confirm_ms','recovery_ms'):
        z=[x[name] for x in q if x[name] is not None]
        avg=[]
        for p in set(x['parent'] for x in q):
            vals=[x[name] for x in q if x['parent']==p]
            if None not in vals:avg.append(mean(vals))
        table.append(dict(left=left,right=right,metric=name,planned=len(q),usable=len(z),
            plus=sum(v>0 for v in z),minus=sum(v<0 for v in z),median=round(median(z),6),mean=round(mean(z),6),
            minimum=min(z),maximum=max(z),parents_complete=len(avg),parents_plus=sum(v>0 for v in avg),
            parents_minus=sum(v<0 for v in avg),parent_median=round(median(avg),6)))
write('paired.csv',paired);write('deltas.csv',table)
for x in a:
    label=f"parent-{x['parent']:02d}/{x['name']}"
    if label not in extra:continue
    e=extra[label]
    assert e['sha256']==x['sha256']
    if 'go_vs_guard' in e:
        g=e['go_vs_guard']
        assert g['guard_sha256']==book[x['parent'],x['duration'],'guard']['sha256'] and g['contact']['identical']
        assert not g['applied_ctrl']['identical'] and not g['raw_fz']['identical']
    else:
        t=e['refusal']
        assert (t['tick']-e['window'][1])*2==1778 and not x['completed'] and not x['port_verified']
        outside={i:(y-hi)/math.ulp(hi) for i,(y,(lo,hi)) in enumerate(zip(t['raw'],t['bounds'])) if y>hi}
        assert set(outside)=={2,3} and min(outside.values())>16
hg=[x for x in d['paired_during_hold'] if x.get('vs_guard')=='hold_horizon' and x['parent'] not in (0,15)]
assert len(hg)==56 and all(x[k]['first_ms'] is not None for x in hg for k in ('contact','first_force','u','fz'))
print('P2R',len(a),'P2 pilots',len(pilot),'verified prefixes',len(prefix),'registered',sum(x['registered'] for x in summary))
