"""Stratify completed paired baselines by force margin. No changes to labels or fitted weights."""
from pathlib import Path
import collections,csv,json,hashlib,statistics,subprocess
d=Path(__file__).resolve().parent
cases=list(csv.DictReader((d/'困难窗口.csv').open(encoding='utf-8-sig')))
keys={r['hash']:r for r in cases}
assert len(keys)==202
code="""
import csv,json,hashlib,pathlib
D=pathlib.Path('MCP-RL-p04-9b75f31bc3d4/work/p04')
a={}
for name in ['reference','teacher','distill','student']:
    p=D/('P04-dev-MFpanel-'+name)
    f=p/'p1'/'predictions.csv'
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    assert json.loads((p/'receipt.json').read_bytes())['files']['p1/predictions.csv']==h
    for r in csv.DictReader(f.open(encoding='utf-8-sig')):
        if not r['probe'].startswith('hard_'):continue
        key=r['method']+'/'+r['rule']+'/'+r['seed']
        t=a.setdefault(key,dict(panel=name,sha=h,values={}))['values']
        assert r['window_sha']not in t
        t[r['window_sha']]=[r['predicted']=='True',r['label']=='True']
print(json.dumps(a))
"""
cmd="cd /root/autodl-tmp;export CODEX_HOOK=0; nice -n 15 MCP-RL-p04-25b5b6a178ed/work/envs/d57/bin/python -B -"
a=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=code.encode()))
def group(r):
    if r['label']=='True':return 'fn106'
    if int(r['misses_below_90pct_cut']):return 'fp_deep31'
    if r['endpoint21_ok']=='True':return 'fp_hidden25'
    return 'fp_visible_mild40'
groups=['fp_hidden25','fp_visible_mild40','fp_deep31','fn106']
assert collections.Counter(map(group,cases))==dict(zip(groups,[25,40,31,106]))
by=collections.defaultdict(list);out=[]
for k,b in sorted(a.items()):
    assert b['values'].keys()==keys.keys()
    r=dict(zip(['model','readout','seed'],k.split('/')))
    p=collections.defaultdict(list)
    for h,(passed,actual)in b['values'].items():
        q=keys[h]
        assert actual==(q['label']=='True')
        p[group(q)].append(int(passed!=actual))
    r.update({g:sum(p[g])for g in groups})
    r.update(fp96=sum(r[g]for g in groups[:3]),panel=b['panel'],sha=b['sha'])
    out.append(r);by[k.rsplit('/',1)[0]].append(r)
with (d/'误差分层.csv').open('w',newline='',encoding='utf-8-sig')as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for name,rows in by.items():
    if name.split('/')[0] in ('pd1','pd9','teacher','distill','student','temporal33','temporal9','leg33'):
        print(name,len(rows),[round(statistics.mean(x[g]for x in rows),2)for g in groups+['fp96']])
