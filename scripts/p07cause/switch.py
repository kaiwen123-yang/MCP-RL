"""Same weights and equal commanded prefix up to +0.6s. Diagnostics only."""
from pathlib import Path
import collections as co
import numpy as np
import json,csv
from collect import ROOT,digest,HERE
rows=[]
mat={}
pairs=[]
for path in sorted(HERE.glob('g791?-*.npz')):
    if 'now' in path.name: continue
    with np.load(path) as ar:
        keys=list(ar['keys']); a=ar['x']
    meta=json.loads(path.with_suffix('.json').read_bytes())
    name=path.stem[1:]
    src=ROOT/'work/p04'/('P04-dev-S7-panel-coupled-'+name)/'recordings/commands.npz'
    with np.load(src)as raw:
        x={k:raw[k]for k in ['q0','v0','request','omega','cue','phases','bias','down_N','pose','vel']}
    for z,r in zip(a,meta):
        j=r['world']; s=r['go']+30
        r['cmd_sha']=digest(*(x[k][j]for k in ('q0','v0','phases')),*(x[k][:s,j]for k in ('request','omega','cue','down_N','bias')))
        r['pre_q']=x['pose'][s-1,j];r['pre_v']=x['vel'][s-1,j];r['turn']=float(x['omega'][s,j])
        r['x']=z; rows.append(r)
idx={k:i for i,k in enumerate(keys)}
fallback=[r for r in rows if r['kind']=='fall']

lookup={(r['world'],r['seed'],r['panel']):r for r in rows}
pairs=[]
for r in fallback:
 if r['panel']=='now':continue
 c=lookup.get((r['world'],r['seed'],'straight' if r['panel']=='lag30' else 'lag30'))
 if c and c['kind']=='pass':pairs.append((r,c))
def avgdiff(r,c,l,h,k):
 return float(np.mean(r['x'][r['go']+l:r['go']+h,idx[k]]-c['x'][c['go']+l:c['go']+h,idx[k]]))

assert len(pairs)==72
records=[]
for r,c in pairs:
    assert r['cmd_sha']==c['cmd_sha'] and r['checkpoint']==c['checkpoint'] and r['go']==c['go'] and abs(r['turn']-c['turn'])>.37
    tag=dict(failure=r['case'],control=c['case'],prefix_hash=r['cmd_sha'],weight=r['checkpoint'],
             abs_thigh_delta_at_600=float(max(abs(r['pre_q'][[8,11]]-c['pre_q'][[8,11]]))),
             q_diff_max=float(max(abs(r['pre_q']-c['pre_q']))),v_diff_max=float(max(abs(r['pre_v']-c['pre_v']))),
             turn_F=r['turn'],turn_S=c['turn'])
    for l,h in [(25,30),(30,31),(31,35),(35,40),(40,50),(50,60),(60,80),(80,100)]:
        row=dict(tag,from_ms=l*20,to_ms=h*20)
        for k in ['f_target','fu_thigh','fu_knee','fppo_thigh','fq_thigh','ftau_thigh','ftau_knee','pitch','fN','f_x','com_v','com_xbase']:
            row[k]=avgdiff(r,c,l,h,k)
        def arm(rr):
            a=rr['x'][rr['go']+l:rr['go']+h]
            return a[:,idx['fN_pos']].sum()/max(a[:,idx['fN']].sum(),1e-5)
        row['f_arm']=arm(r)-arm(c)
        records.append(row)
with (HERE/'switch.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
for k in ('abs_thigh_delta_at_600','q_diff_max','v_diff_max'):
    print(k,np.percentile([t[k]for t in records],[50,90,100]))
for st in sorted(set(t['from_ms']for t in records)):
    tt=[t for t in records if t['from_ms']==st]
    print(st,[(k,round(float(np.median([t[k]for t in tt])),6),sum(t[k]<0 for t in tt)) for k in ['fu_thigh','f_target','f_arm','ftau_thigh','pitch']])
