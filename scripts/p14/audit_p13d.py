"""Recompute all P13D signed score arrays. No model or policy evaluation."""
from pathlib import Path
import numpy as np,json,hashlib,csv,collections,sys
from p14.common import BASE,sha,read
D=BASE/'MCP-RL-p04-13094c84189d/work/p04'
P='P04-dev-PX13D-'
def write(p,a):
 with p.open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a)
def audit(out):
 s=read(D/(P+'analysis')/'summary.json')
 ledger={k:(h,c)for k,h,c in read(D/(P+'analysis')/'ledger.json')}
 seen=set();rows=[];progress=[];delta=[];fails=collections.Counter();controls=[]
 for i,seed in enumerate(s['seeds']):
  for j,arm in enumerate(s['arms']):
   fn=D/(P+'fit-'+str(i))/(arm+'-'+str(seed))/'progress.jsonl'
   data=[json.loads(t)for t in fn.open()]
   assert [a['update']for a in data]==list(range(1,1025))
   for t in range(128,1025,128):
    q=data[t-128:t]
    progress.append(dict(seed=seed,arm=j,epoch=t,speed_mae=np.mean([r['speed_mae']for r in q]),
                 reward=np.mean([r['mean_reward']for r in q]),falls=sum(a['counts']['falls']for a in q)))
  for epoch in (512,1024):
   for panel in s['epochs'][str(epoch)]['panels']:
    data=[]
    for j,arm in enumerate(s['arms']):
     key=P+f'eval-{i}-{j}-{epoch}-{panel}'
     f=D/key/'outcomes.npz';r=read(f.parent/'result.json')
     assert (sha(f),r['checkpoint'])==ledger[key] and r['outcomes_sha256']==ledger[key][0]
     assert r['seed']==seed and r['arm']==arm and r['epoch']==epoch and key not in seen
     seen.add(key)
     with np.load(f)as z:
      d={k:z[k] for k in ['world','group','draw','stop','restart','full','sustained','fall','all_first','all_reason','fall_pre','fall_wait','fall_early','fall_late','stall2','speed_miss','no_post_switch','full_J_m','slip_m_per_m','warnings','joint_limit','nonfinite']}
     data.append(d)
     assert (d['world']==np.arange(64,384)).all()
     assert np.array_equal(d['fall'],d['all_reason'][64:]==1)
     if j%4==0:ref=d
     assert all(np.array_equal(d[k],ref[k])for k in ('world','stop','restart','group','draw'))
     active=np.array_equal(d['all_first'][:64],ref['all_first'][:64])and np.array_equal(d['all_reason'][:64],ref['all_reason'][:64])
     controls.append(dict(seed=seed,epoch=epoch,panel=panel,arm=j,reference=(j//4)*4,
                       no_stop_falls=int(sum(d['all_reason'][:64]==1)),same_first_and_reason=active))
     for stop in (0,20,50,100):
      sel=(d['restart']-d['stop']==stop) if stop else np.ones(320,dtype=bool)
      entry=dict(seed=seed,arm=j,epoch=epoch,panel=panel,stop_ticks=stop,n=int(sum(sel)))
      for k in ['full','sustained','fall','fall_pre','fall_wait','fall_early','fall_late','speed_miss','stall2','no_post_switch','warnings','joint_limit','nonfinite']:
       entry[k]=int(d[k][sel].sum())
      x=d['sustained'];y=ref['sustained']
      entry.update(gain=int((sel&x&~y).sum()),loss=int((sel&~x&y).sum()))
      for k in ['full_J_m','slip_m_per_m']:
       useful=sel&np.isfinite(d[k])&np.isfinite(ref[k])&d['full']&ref['full']
       entry['n_pair_'+k]=int(useful.sum())
       entry['paired_sum_'+k]=float(np.sum(d[k][useful]-ref[k][useful]))
      rows.append(entry)
 assert len(seen)==len(ledger)==480
 out.mkdir(exist_ok=True,parents=True)
 write(out/'P13D-panels.csv',rows);write(out/'P13D-controls.csv',controls);write(out/'P13D-training.csv',progress)
 for arm in [1,2,3,5,6,7]:
  for stop in [0,20,50,100]:
   r=[a for a in rows if a['arm']==arm and a['epoch']==1024 and a['stop_ticks']==stop]
   v=np.array([np.mean([(z['gain']-z['loss'])*100/z['n']for z in r if z['seed']==i])for i in s['seeds']])
   rng=np.random.default_rng(261226);lo,hi=np.quantile(v[rng.integers(0,12,size=(20000,12))].mean(1),[.025,.975])
   if not stop:assert abs(v.mean()-s['epochs']['1024']['phase_vs_reference'][str(arm)]['delta_pp'][0])<1e-8
   a=dict(arm=arm,reference=arm//4*4,stop_ticks=stop,pp=v.mean(),cluster_lo=lo,cluster_hi=hi,
          wins=int((v>0).sum()),worst_seed=s['seeds'][int(v.argmin())],min_pp=v.min(),max_pp=v.max(),
          without_9413_pp=np.delete(v,2).mean(),gain=sum(t['gain']for t in r),loss=sum(t['loss']for t in r))
   for k in ['full_J_m','slip_m_per_m']:
    a['n_'+k]=sum(t['n_pair_'+k]for t in r)
    a['delta_'+k]=sum(t['paired_sum_'+k]for t in r)/a['n_'+k]
   delta.append(a)
 write(out/'P13D-contrasts.csv',delta)
 print('verified',len(ledger),len(progress)*128)
 print('controls',[(j,sum(x['same_first_and_reason']for x in controls if x['arm']==j and x['epoch']==1024))for j in range(8)])
 print('9413',[(i,sum(r['fall']for r in rows if r['epoch']==1024 and r['seed']==9413 and r['arm']==i and r['stop_ticks']==0))for i in range(8)])
 print('1024',[(x['arm'],round(x['pp'],3),round(x['without_9413_pp'],3),x['worst_seed'])for x in delta if not x['stop_ticks']])
if __name__=='__main__':audit(Path('docs/research/20261226-p14/legacy'))
