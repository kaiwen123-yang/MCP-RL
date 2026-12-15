"""Audit endpoint budgets and paired secondary costs, reading existing scores only."""
from pathlib import Path
import csv, json, subprocess as sp
P=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/final'
REMOTE=r"""
from pathlib import Path
import os,json,collections,hashlib,datetime as dt,time,subprocess as sp
b=Path('/root/autodl-tmp');pool=b/'MCP-RL-w61-joint/work/w61/pool/jobs'
home=b/'P04-release-20261212-d57'
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def w(rev):return b/('MCP-RL-p04-'+rev)/'work/p04'
def job(name):
 x=load(pool/('P04-dev-'+name+'.json'))
 return Path(x["runtime"])/'work/p04'/('P04-dev-'+name)

import numpy as np
def quant(x):
 a=x[np.isfinite(x)]
 return (len(a),float(np.median(a)) if len(a)else None)
trains=[];rows=[];pairs=[];lookup={}
for p in sorted(pool.glob('P04-dev-S7-gait-*.json')):
 t=load(p)
 assert t['state']=='ended'and t['exit_code']==0
 d=Path(t['runtime'])/'work/p04'/p.stem
 r=load(d/'receipt.json')
 assert r['training_complete']and r['optimizer_steps']==16384 and r['update']==512 and r['actor_delta']>0
 assert r['checkpoint']['sha256']==sha(d/'update-000512.pt')
 trains.append({k:r[k]for k in ['arm','seed','optimizer_steps','update','actor_delta','policy_decisions','physics_steps','elapsed_s','decisions_s']})
 for panel in ['now','lag30','straight']:
  sd=d.parent/(p.stem.replace('S7-gait-','S7-panel-')+'-'+panel)
  rec=load(sd/'receipt.json'); data=load(sd/'summary.json')
  assert rec['checkpoint']==r['checkpoint']['sha256'] and rec['stops']==data['stops']
  assert all(sha(sd/f)==rec['files'][f] for f in ['summary.json','score/cases.npz','score/work500.npz'])
  z=dict(np.load(sd/'score/cases.npz'))
  with np.load(sd/'score/work500.npz') as w0:
   assert w0['gates'][1]=='body_10pct'and w0['windows'][3]=='full'and np.array_equal(w0['ids'],z['world'])
   z['slip_mm']=w0['slip_mm'][:,3,1]
  item=dict(seed=r['seed'],arm=r['arm'],panel=panel,all_384_finished=data['all384']['completed'],all_384_fall=data['all384']['fall'],
    all_384_warn=data['all384']['warnings'],stop_320_full=data['stops']['full'],stop_320_strict=data['stops']['exchange_joint'],
    no_stop_64_finished=data['all384']['completed']-data['stops']['full'])
  assert 0<=item['no_stop_64_finished']<=64
  for k in ('late__ctrl_frac25','full_J_m','post_J_m','post_position_m','slip_mm'):
   item[k+'_n'],item[k+'_median']=quant(z[k][z['full']])
  rows.append(item)
  lookup[r['seed'],r['arm'],panel]=z
for base,other,seeds in [('band','coupled',range(7911,7917)),('swapband','coupled',range(7911,7914))]:
 for k in ('full_J_m','post_J_m','post_position_m','slip_mm','late__ctrl_frac25'):
  for test in ('full','exchange_joint'):
   for panel in ['now','lag30','straight','all']:
    delta=[]
    for seed in seeds:
     for s in (('now','lag30','straight') if panel=='all' else [panel]):
      a=lookup[seed,base,s];b1=lookup[seed,other,s]
      mask=a[test]&b1[test]&np.isfinite(a[k])&np.isfinite(b1[k])
      delta.extend((b1[k][mask]-a[k][mask]).tolist())
    pairs.append(dict(test=test,metric=k,comparison=other+' minus '+base,panel=panel,n=len(delta),lower=sum(x<0 for x in delta),
                    median=float(np.median(delta)) if delta else None))
print(json.dumps([trains,rows,pairs],allow_nan=False))
"""
def main():
    d=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',
        "export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''; exec ionice -c 3 nice -n 15 /root/miniconda3/bin/python -B -"],input=REMOTE.encode()))
    assert list(map(len,d))==[36,108,80]
    for name,z in zip(['training','secondary','paired_cost'],d):
        with (P/(name+'.csv')).open('w',encoding='utf8',newline='') as fp:
            w=csv.DictWriter(fp,list(z[0]),lineterminator='\n');w.writeheader();w.writerows(z)
    print('budget',[sum(r[k]for r in d[0])for k in ('policy_decisions','physics_steps','optimizer_steps')])
    print('outcome',[sum(r[k]for r in d[1])for k in ('all_384_finished','all_384_fall','all_384_warn','no_stop_64_finished')])
    print([r for r in d[2]if r['panel']=='all' and r['test']=='exchange_joint'])
if __name__=='__main__':main()
