"""Local consistency checks, using only P07 evidence packaged in this branch."""
import csv
import json
from pathlib import Path
from collections import Counter,defaultdict

R=Path(__file__).resolve().parents[2]
P=R/'results/terrain_memory/p07'
F=P/'final'
def rows(name):
    with (F/name).open(encoding='utf8')as f:return list(csv.DictReader(f))
def count(g,k):return sum(int(r[k])for r in g)
def same(a,b):assert abs(float(a)-b)<1e-6,(a,b)
def verify():
    a=rows('assets.csv');q=rows('ledger.csv')
    d=json.loads((F/'delivery.json').read_bytes())
    assert len(q)==d['tickets']==411 and len(a)==len({r['id']for r in a})==d['assets']==413
    assert count(a,'size')==count(q,'bytes')==d['bytes']==150227609600
    assert len(set(i['rid']for i in a))==15 and max(r['at']for r in a)==d['last_upload']
    assert Counter(r['exit_code']for r in q)=={'0':399,'1':8,'-15':4}
    proof=defaultdict(list)
    for i in a:
        assert len(i['sha256'])==64 and i['state']=='uploaded'
        proof[i['job']].append(i)
    assert len(proof)==399
    for r in q:
        g=proof.get(r['job'],[])
        assert len(g)==int(r['parts']) and count(g,'size')==int(r['bytes']) and bool(g)==(r['exit_code']=='0')
    assert len(rows('training.csv'))==36 and count(rows('training.csv'),'policy_decisions')==301989888
    cost=rows('secondary.csv')
    assert len(cost)==108 and count(cost,'all_384_finished')==36813 and count(cost,'all_384_fall')==4659
    assert count(cost,'all_384_warn')==7 and count(cost,'no_stop_64_finished')==6350
    summaries=rows('../cause/factor/arm_summary.csv')
    s={(r['cohort'],r['seed'],r['panel'],r['condition'],r['arm']):r for r in summaries}
    assert len(s)==len(summaries)==1440
    assert len(rows('../cause/factor/panel_sources.csv'))==108
    for row in cost:
        cohort='matched3' if int(row['seed'])<7914 else 'main6'
        target=s[(cohort,row['seed'],row['panel'],'all',row['arm'])]
        assert target['joint']==row['stop_320_strict']and target['full']==row['stop_320_full']
    def summary(arm,cond='all',seed='all'):return s['matched3',seed,'all',cond,arm]
    for cond,expected in [('short',235),('combo',-54)]:
        assert int(summary('coupled',cond)['joint'])-int(summary('swapband',cond)['joint'])==expected
    assert s['main6','all','all','all','coupled']['joint']=='5103' and s['main6','all','now','all','coupled']['joint']=='1686'
    assert summary('band','all','7913')['joint']=='960' and summary('band','all','7912')['joint']=='0'
    z=rows('markers.csv');assert len(z)==9216
    cross=rows('late_matched.csv')
    assert len(cross)==239
    c=[r for r in cross if r['seed']=='7913']
    assert len(c)==175 and sum(r['coupled_arm20']!='' for r in c)==173
    for k,n in [('swapband',93),('band',175)]:
        assert count(c,k+'_joint')==n
        assert all(float(i['coupled_arm_change_mm'])<float(i[k+'_arm_change_mm'])and float(i['coupled_torque_change'])<float(i[k+'_torque_change'])for i in c)
    p=[r for r in z if r['condition']=='compound' and r['arm']=='coupled' and r['seed']=='7913' and r['joint']=='1']
    t={r['id']:r for r in rows('../review/combo-success.csv')}
    angles=[float(t['7913-'+r['panel']+'-'+r['world']]['end_tilt']) for r in p]
    assert len(p)==12 and all(r['arm20'] and r['tau2']for r in p) and min(angles)>28 and sum(y>40 for y in angles)==8
    assert len(rows('decision/P7X-prefix.csv'))==126
    assert Counter(r['wait_ms'] for r in rows('decision/P7X-prefix.csv'))=={'76':125,'94':1}
    assert sum(int(r['greedy_wait'])for r in rows('decision/gate.csv')if r['cohort']=='all')==126
    x=rows('decision/coverage.csv')
    assert [count([r for r in x if r['cohort']=='all'],k)for k in ('planned','issued','passed','failed','unissued')]==[1536,1512,1500,12,24]
    decisions={r['contrast']:r for r in rows('decision/paired-card-mean.csv') if r['cohort']=='all'}
    for k,n in [('w1_i1',.006280),('fresh_bit0',.000269),('trained_minus_always_wait',-.003061),('joint',.002474)]:
        same(decisions[k]['mean'],n)
    m={r['subset']:r for r in rows('forecast/menu_summary.csv')if r['model']=='joint' and r['view']=='test_same'}
    assert m['all']['groups']=='332' and m['all']['heterogeneous_risk']=='0' and m['same_full']['groups']=='240'
    same(m['informative_complete']['gain_N'],-.08179145)
    assert len(rows('forecast/weights.csv'))==44
    j=rows('control-execution.csv')
    assert len(j)==16 and count(j,'choices')==2038 and count(j,'checked_previews')==8152 and count(j,'rejected')==0
    assert len({i['parent']for i in j if all(float(r['worst_first10_Ns'])<0 for r in j if r['parent']==i['parent'])})==3
    assert sum(r['offline_gap_passed']=='False' for r in j)==7
    print('P07 verified: 411 tickets, 413 assets, 108 panels, 9216 marker records, 64 P7X parents, 44 forecast weights and 16 J7 contrasts.')
if __name__=='__main__':verify()
