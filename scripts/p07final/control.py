"""Re-tabulate the frozen P07J receipt and pair audit, no physics or D57 required."""
import json, csv, subprocess as sp, sys, statistics as st
from pathlib import Path

COMMIT='2650fbf5e2e39c16f639a00fd092cb514fa710d4'
J=Path(sys.argv[1]) if len(sys.argv)>1 else Path('D:/Codex/P07J-dev-20261214')
DEST=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/final'
def get(name):
    return sp.check_output(['git','-C',str(J),'show',COMMIT+':results/terrain_memory/p07j/'+name])
def table(name):return list(csv.DictReader(get(name).decode('utf8').splitlines()))
def save(name,rows):
    with (DEST/name).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
pos=table('positions.csv')
effects=table('effects.csv')
raw=json.loads(get('readback.json'))['jobs']
snap=json.loads(get('snapshot.json'))
assert len(snap['jobs'])==24 and len(pos)==180 and len([i for i in pos if i['role']=='science'])==176
assert sum(t['state']=='pass' for t in pos if t['role']=='science')==163
assets={int(t['id']):t for t in csv.DictReader((DEST/'assets.csv').open(encoding='utf8'))}
for z in snap['jobs'].values():
    for a in z['assets']:
        assert a['sha256']==assets[a['id']]['sha256'] and a['size']==int(assets[a['id']]['size'])
summary=[]
for card in ('short_brake','hidden_hold'):
    for name in sorted(set(r['comparison']for r in effects)):
        group=[i for i in effects if i['comparison']==name and i['card']==card]
        for k in ('post_single_N','post_total_N','worst_first4_Ns','worst_first10_Ns','post_4ms_Ns','full_slip_m','net_m','at_60cm_ms','to_60cm_J'):
            rows=[i for i in group if i['valid']=='True' and i[k]!='']
            x=[float(i[k])for i in rows]
            y=[float(i[k])for i in rows if i['offline_gap_passed']=='True']
            summary.append(dict(card=card,contrast=name,metric=k,total=len(group),n=len(x),
                less=sum(v<0 for v in x),same=sum(v==0 for v in x),more=sum(v>0 for v in x),
                mean=st.mean(x),median=st.median(x),min=min(x),max=max(x),
                no_warning_n=len(y)if y else '',no_warning_mean=st.mean(y)if y else ''))
save('control.csv',summary)
execution=[]
for t in effects:
    if t['comparison']!='two_minus_one':continue
    assert t['valid']=='True'
    b=raw[t['job']];card=t['card'];a=b['pairs'][card+'-two'];c=a['first_plan_change']
    assert c['same_state'] and c['identical_candidates'] and a['ctrl_rad']['peak']>0 and a['fz_N']['peak']>0
    pre=b['branches'][card+'-two']['preview']
    execution.append(dict(parent=t['job'][-3:],card=card,release_ms=c['release_ms'],response_delay_ms=c['response_delay_ms'],
          offline_gap_passed=c['offline_gap_passed'],qp_initial_gap=c['qp_initial_gap'],axis=c['qp_gap_axis'],
          **{k:pre[k]for k in ('choices','disagreement','checked_previews','rejected','extra_p50_ms','extra_p95_ms')},
          **{k:t[k]for k in ('post_single_N','post_total_N','worst_first4_Ns','worst_first10_Ns','at_60cm_ms','to_60cm_J')}))
assert len(execution)==16 and sum(not i['offline_gap_passed']for i in execution)==7
save('control-execution.csv',execution)
print([(k,sum(x[k]for x in execution)) for k in ('choices','disagreement','checked_previews','rejected')])
print([(i['card'],i['mean'],i['median'])for i in summary if i['contrast']=='two_minus_one' and i['metric']=='worst_first10_Ns'])
