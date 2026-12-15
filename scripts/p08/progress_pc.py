"""Refresh operating counts without replacing the scientific 17:57 pilot report."""
import json,subprocess as sp,time
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p08'
REMOTE="""export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
cd /root/autodl-tmp/MCP-RL-p04-0a2ca64c33fc
export PYTHONPATH=$PWD/scripts:$PWD/src
work/envs/d57/bin/python -B - <<'PY'
from p08.finish import *
v=collect();ops=v['queues'];assets=[];extra={};diagnosis={};ratios=[]
roots={k:home(k) for k in REG}
roots['dynamics']=BASE/'MCP-RL-p04-ba9bb6b53a8a/work/p04'
for k,w in roots.items():
 q=w/('P08-'+k);s=read(q/'status.json')
 check(s['registry']==sha(q/'plan.json') and s['source']==read(q/'plan.json')['source'],'registry')
 ops[k]={x:s.get(x) for x in ('at','source','registry','counts','delivered','physical','held','issues','finished','outcome','phase','n')}
 for j,t in s['tasks'].items():
  if t['stage']!='done':continue
  f=w/j/'result.json'
  check(t['result']==sha(f) and t['lease']==sha(J/(j+'.json')),'receipt')
  r=read(f)
  if k=='recover' and r.get('arm'):
   item=read(f.parent/'evaluation.json')
   extra[j]={n:item['metrics']['test'][n] for n in ('time_mae_ms','peak_mae_N','impulse_mae_Ns')}
  if k=='dynamics' and r['block']<5:
   check(r['summary_sha']==sha(f.parent/'summary.json'),'summary')
   m=read(f.parent/'summary.json')
   diagnosis[j]=dict(arms=m['arms'],definitions=m['definitions'],focus=[u for u in m['focus'] if u['world'] in (94,379)])
  if t.get('assets'):
   a=read(PUB/'complete'/(j+'.json'))
   check(a['ticket_sha256']==t['lease'] and a['source']==s['source'] and [z['id']for z in a['assets']]==t['assets'],'binding')
   for z in a['assets']:
    check(z['state']=='uploaded' and z==read(PUB/'proofs'/(z['name']+'.json')),'proof')
    assets.append(dict(job=j,**z))
total=Counter()
for a in ops.values():total.update(a['counts'])
v.update(registered=sum(a['n']for a in ops.values()),counts=total,delivered=sum(a['delivered']for a in ops.values()),
         settled=all(a['finished'] for a in ops.values()),scope='9 original queues + dynamics. Active detail excludes separate dynamics workers. One technical report after original nine settle is outside these counts.')
v['cpu_samples']=[json.loads(l)for l in (BASE/'P08-cpu-20261215/cpu.log').read_text().splitlines() if l.startswith('{')][-60:]
print(json.dumps(dict(live=v,proof=assets,extra=extra,mechanics=diagnosis),allow_nan=False))
PY
"""
def main():
    result=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57','bash -se'],input=REMOTE.encode()))
    v=result['live'];items=result['proof'];index={}
    for rid in sorted(set(a['rid']for a in items)):
        for i in range(3):
            try:
                d=json.loads(sp.check_output(['gh','api',f'repos/kaiwen123-yang/MCP-RL/releases/{rid}']))
                assert d['id']==rid and not d['draft']
                index.update({f['id']:(d['tag_name'],f)for f in d['assets']});break
            except Exception:
                if i>=2:raise
                time.sleep(3)
    for a in items:
        tag,r=index[a['id']]
        assert tag==a['tag'] and r['browser_download_url']==a['url'] and r['digest']=='sha256:'+a['sha256']
        assert all(r[k]==a[k]for k in ('id','name','size','state'))
    assert len({a['id']for a in items})==len(items) and len({a['job']for a in items})==v['delivered']
    assert sum(v['counts'].values())==v['registered']==665
    v['verified_metadata']=dict(jobs=v['delivered'],assets=len(items),bytes=sum(a['size'] for a in items),method='Live GitHub Release metadata and W61 proofs, no asset downloads')
    for k,x in result.items():
        (OUT/(k+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print(v['at'],v['counts'],v['verified_metadata'],v['cpu'],v['gpu_pct_used_total_mib_watts'])
if __name__=='__main__':main()
