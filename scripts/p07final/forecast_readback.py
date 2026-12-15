"""Read only frozen P07 receipts, calibration scores and cached predictions. No model loading or controller calls."""
from pathlib import Path
import json,subprocess as sp,hashlib
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'results/terrain_memory/p07'
OUT=B/'final/forecast'
SNAP='1e33eb10515f4beab41577dc208877d51ac9c7ba'
def status_bytes():
    path='results/terrain_memory/p07/status.json'
    raw=(ROOT/path).read_bytes()
    if json.loads(raw)['completed_audit_at']!='2026-12-15T11:10:45+08:00':
        raw=sp.check_output(['git','-C',str(ROOT),'show',SNAP+':'+path])
    assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()=='faf35d658806acbbf12a119dcd3ba18b57913f3025ed469ca209257d13454ac5'
    return raw

REMOTE=r'''from pathlib import Path
import numpy as np, json, os,hashlib, collections
base=Path('/root/autodl-tmp');pool=base/'MCP-RL-w61-joint/work/w61/pool/jobs'
def get(path):return json.loads(path.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def job(n):
 tag='P04-dev-S7-'+n;t=pool/(tag+'.json');r=get(t)
 assert r['state']=='ended' and r['exit_code']==0
 proof=get(base/'P04-release-20261212-d57'/'complete'/t.name);assert proof['ticket_sha256']==sha(t)
 return Path(r['runtime'])/'work/p04'/tag

import statistics as st
out={}
def sub(m,fields):return {k:m[k]for k in fields.split() if k in m}
for tag,expected in jobs.items():
 d=job(tag)
 r=get(d/'receipt.json')
 assert r['ok'] and r['id']==d.name and r['simulation_only'] and not r['closed_loop'],tag
 entry={'receipt':sha(d/'receipt.json'),'source':r['source']}
 def check(fn):
  assert sha(d/fn)==r['files'][fn],(fn,tag)
  entry[fn]=r['files'][fn]
  return d/fn
 if tag.startswith("menu-"):
  assert expected==r['weight']
  s=get(check('scores.json'));groups=get(check('groups.json'))
  entry.update(menu={},zero=s['batches']['zero_plan_max_differences'])
  for view,row in s['views'].items():
   a=[t for t in groups if t['view']==view]
   assert len(a)==row['overall']['groups']
   def group(b):
    if not b:return {'groups':0}
    return dict(groups=len(b),parents=len(set(i['parent']for i in b)),candidates=sum(i['n']for i in b),
        risk_positive=sum(i['n_risk']for i in b),risk_positive_menus=sum(int(i['n_risk']>0)for i in b),
        heterogeneous_risk=sum(int(0<i['n_risk']<i['n'])for i in b),
        gain_N=st.mean(i['uniform_peak_regret_N']-i['peak_regret_N']for i in b),
        span_N=st.mean(i['observed_span_N']for i in b),
        predicted_span_N=st.mean(i['predicted_span_N']for i in b),
        uniform_regret_N=st.mean(i['uniform_peak_regret_N']for i in b),
        peak_regret_N=st.mean(i['peak_regret_N']for i in b))
   z=dict(all=group(a),same_full=group([t for t in a if t['identical_full_commands']]),
          same_to_first=group([t for t in a if t['commands_equal_until_min_pre']]),
          split_complete=group([t for t in a if t['actual_full']and not t['commands_equal_until_min_pre']]),
          split_incomplete=group([t for t in a if not t['actual_full'] and not t['commands_equal_until_min_pre']]),
          same_peak=group([t for t in a if t['observed_span_N']<=1e-4]),
          informative=group([t for t in a if t['observed_span_N']>=1]),
          informative_complete=group([t for t in a if t['actual_full']and t['observed_span_N']>=1]))
   for key,field in [('all','overall'),('informative','informative'),('same_full','equal_control_full'),('same_to_first','equal_control_before_first_endpoint'),('same_peak','unchanged_peak')]:
    assert z[key]['groups']==row[field]['groups']
    if z[key]['groups']:assert abs(z[key]['gain_N']-row[field]['gain_over_uniform_N'])<1e-6
   entry['menu'][view]=dict(cuts=z,calibration=row['calibration'],parent_equal=row['parent_equal_mean']['gain_over_uniform_N'])
 elif tag.startswith('aged-'):
  assert r['weight']==expected,(tag,r['weight'],expected)
  entry.update(drift=r['drift'],aged={})
  for view,row in get(check('scores.json')).items():
   entry['aged'][view]=dict(paired=row.get('paired'),by_parent={key:sub(val,'n time_mae_ms peak_mae_N impulse_mae_Ns risk_brier risk_known risk_positive')for key,val in row['by_parent'].items()})
 else:
  with np.load(check('predictions.npz'))as a:
   z=get(check('evaluation.json'))
   external=tag.startswith('external-')
   if external:
    assert r['model']['checkpoint']==expected and r['prediction_sha']==r['files']['predictions.npz']
    fields=z['metrics']['common']
    m=fields['overall']
    parents=fields['by_parent']
    entry.update(paired=z['paired']['common'],counts=r['counts'],by_offset=z['paired']['common_by_offset'])
   else:
    assert r['checkpoint']==expected
    fields=z['metrics']['test']
    m=fields.get('overall',fields)
    parents=fields.get('by_parent',fields.get('parents'))
    entry['paired']=fields['paired']
   entry['overall']=sub(m,'n n_confirmed full_or_confirmed risk_known risk_positive risk_missed risk_false_alarms time_mae_ms peak_mae_N impulse_mae_Ns risk_brier confirmation_brier time_bias_ms within10')
   entry['parents']={k:sub(t,'n n_confirmed time_mae_ms peak_mae_N impulse_mae_Ns risk_known risk_positive risk_missed risk_false_alarms risk_brier') for k,t in parents.items()}
   pos=a['first_risk_ms']>=0
   keep=(a['status']==1)|(a['follow_ms']>=a['horizon_ms'])|pos
   if not external:keep&=a['split']==2
   else:keep&=a['known']==1
   y=pos[keep];p=a['p_risk'][keep].astype(float)
   assert len(y)==m['risk_known'] and int(y.sum())==m['risk_positive'],(tag,len(y),int(y.sum()))
   assert abs(m['risk_brier']-((p-y)**2).mean())<1e-7
   assert int(((p<.5)&y).sum())==m['risk_missed'] and int(((p>=.5)&~y).sum())==m['risk_false_alarms']
   assert np.isfinite(p).all() and p.min()>=-1e-6 and p.max()<=1+1e-6,(tag,p.min(),p.max())
   entry['probability_limits']=[float(p.min()),float(p.max()),int(((p<0)|(p>1)).sum())]
   bins=[];index=np.clip((10*p).astype(int),0,9)
   for k in range(10):
    sel=index==k
    if sel.any():
     bins.append(dict(index=k,n=int(sel.sum()),predicted=float(p[sel].mean()),observed=float(y[sel].mean())))
   entry['calibration']=dict(bins=bins,ece=sum(t['n']*abs(t['observed']-t['predicted'])for t in bins)/len(p),pmean=float(p.mean()),frequency=float(y.mean()))
 out[tag]=entry
print(json.dumps(out,allow_nan=False))
'''

def collect():
    status=json.loads(status_bytes())
    assert status['completed_audit_at']=='2026-12-15T11:10:45+08:00'
    jobs={t['task'][11:]:t['checkpoint'] for t in status['predictors']}
    for k,h in list(jobs.items()):
        for prefix in ['external','aged','menu']:
            jobs[prefix+'-'+k.split('-',1)[1]]=h
    jobs.update({r['job'][11:]:r['checkpoint'] for r in status['highmem']})
    assert len(jobs)==107
    cmd='export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""; exec nice -n 15 ionice -c 3 /root/miniconda3/bin/python -B -'
    raw=sp.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',cmd],input=('jobs='+repr(jobs)+'\n'+REMOTE).encode())
    out=json.loads(raw)
    assert set(out)==set(jobs)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'supplement.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print('checked completed receipts',len(out),'no new inference',len(raw))

if __name__=='__main__':
    collect()
