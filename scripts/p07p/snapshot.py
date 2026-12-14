"""Finite PC-only readback. Running parents do not contribute partial pairs."""
from pathlib import Path
import sys,json,csv,subprocess as sp,time,hashlib
REMOTE=r"""
from pathlib import Path
import hashlib,json,datetime,numpy as np,os
B=Path('/root/autodl-tmp');J=B/'MCP-RL-w61-joint/work/w61/pool/jobs';D=B/'P04-release-20261212-d57/complete'
S='792db30258079f79e528f7cbc3c2a3ed061442b0';pilot='8a1d227f0e49ef46e8005b9bd47203f3499f847a'
folder=B/('MCP-RL-p04-'+S[:12])/'work/p04/P7-queue'
def check(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
q=read(folder/'status.json')
check(q['source']==S and q['plan']==sha(folder/'plan.json'),'queue source')
overview=dict(at=datetime.datetime.now().astimezone().isoformat(),source=S,plan=q['plan'],passed=[],issues=q['issues'],held=q['held'],
    active=q['active'],free_gib=q['free_gib'],leases={},received={},training=[],paired=[],branches=[])
for file in sorted(J.glob('P04-dev-P7-*.json')):
 k=file.stem;t=read(file);rev=pilot if k=='P04-dev-P7-h-000' else S
 rt=Path(t['runtime']);parent=rt/'work/p04';d=parent/k
 check(t['job']==k and rt.name=='MCP-RL-p04-'+rev[:12]and (parent/(k+'.issued')).read_text().strip()==rev,'source token')
 lv={h:t.get(h) for h in ('state','registered','started','ended','exit_code','pid','command')};overview['leases'][k]=lv
 if t['state']!='ended':
  if (d/'status.json').is_file():
   live=read(d/'status.json')
   lv.update(active=live.get('active'),recorded=len(live['rows']))
  continue
 check(t['exit_code']==0,'abnormal exit '+k)
 f=d/'result.json';r=read(f);check(r['source']==rev and r['id']==k,'result identity')
 lv.update(status=r['status'],blocked=r['blocked'],sha=sha(f),lease_sha=sha(file))
 pub=D/file.name
 if pub.is_file():
  batch=read(pub)
  check(batch['job']==k and batch['source']==rev and batch['ticket_sha256']==sha(file),'ticket changed after transfer')
  overview['received'][k]=[{x:v[x]for x in ('id','name','tag','size','sha256','rid','url')} for v in batch['assets']]
 if r['blocked']:continue
 if 'update' in k:
  overview['training'].append({x:r.get(x)for x in ('id','batch','n','history','accepted_steps','mean_effect','median_effect','clean_value','heldout','initial_calibration')})
  continue
 if r['status']!='complete':continue
 c=read(d/'assignment.json');arms=read(d/'panel.json');card=c['card']
 assert len(arms)==4
 for arm,a in arms.items():
  child=d/(card+'-'+arm);summary=read(child/'result.json')
  h=read(child/'hierarchy.json');logs=read(child/'policy.json')['events'];cp=read(child/'consumption.json')['commits']
  check(sha(child/'result.json')==a['file_sha'] and h==a['h'] and sha(child/'hierarchy.json')==a['event']['hierarchy'],'fork digest')
  check(len(logs)==len(cp)==len(summary['commits']),'order count')
  for e,o in zip(logs,cp):
   check(e['action']==o['action'] and e['tick']==o['issued']and e['mode']==o['mode'],'consumption')
  if h.get('proposal') is not None:
   evt=next(v for v in logs if v['tick']==h['tick'])
   check(evt['obs']==h['received']and evt['action']==h['proposal'],'conditional activation')
   expected=np.array([0.,0.,0.,.07])+np.array([.022,.015,.004,.02])*np.tanh(np.array(h['anchor'])+np.array([.066,.055,.08,.115])*h['latent'])
   check(np.allclose(expected,h['proposal'],rtol=0,atol=1.e-14),'proposal transformation')
  entry=dict(parent=c['parent'],card=card,arm=arm,medium=c['medium'],route=c['route'],stress=int(c['load_kg']>0),version=c['policy']['version'],
       order_ms=None if not h.get('tick') else 2*(h['tick']-summary['window'][1]),
       decision_count=len(cp),first_lift_ms=summary.get('first_lift_ms'),brakes=a['brakes'],
       fourth_ms=a['fourth']['confirmed_ms'] if a.get('fourth') else None,
       weight_sha=summary['hybrid_rl']['checkpoint_sha256'],result_sha=a['file_sha'])
  entry.update({z:a.get(z) for z in ('success','stop','steps','hard','port','peak','work','slip','m','postpeak','j20','score','n')})
  overview['branches'].append(entry)
 if not r.get('eligible'):continue
 left,right=arms['G1']['h'],arms['G2']['h']
 z=[63,66,69,72]
 check(left['received']==right['received']and left['tick']==right['tick'] and right['received']==right['used'],'mask prefix')
 check(all(v==(left['first'][j] if j in z else left['received'][j])for j,v in enumerate(left['used'])),'mask leak')
 obs_delta=max(abs(left['used'][j]-right['used'][j]) for j in z)
 ab=r['paired']['contact'];n=c['cards'][card]
 row=dict(parent=c['parent'],wait_ms=2*(left['tick']-left['t0']),arrival_delta_N=obs_delta,wait_probability=left['prob_wait'],
    first_command_ms=None if ab['applied_ctrl'] is None else 2*(ab['applied_ctrl']-n),
    first_reaction_ms=None if ab['raw_fz'] is None else (ab['raw_fz']+1-10*n)/5,
    raw_background=arms['G1']['score']-arms['G0']['score'],raw_increment=arms['G2']['score']-arms['G1']['score'],
    raw_total=arms['G2']['score']-arms['G0']['score'])
 overview['paired'].append(row)
print(json.dumps(overview,allow_nan=False))
"""
if __name__=='__main__':
    base=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07p'
    base.mkdir(parents=True,exist_ok=True)
    command='export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1; /root/miniconda3/bin/python -B -'
    v=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',command],input=REMOTE.encode()))
    labels=('branches','paired')
    for name in labels:
        data=v.pop(name)
        if data:
            with (base/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
        v[name+'_count']=len(data)
    byid={};cache={}
    for job,assets in v['received'].items():
        for a in assets:
            rid=a['rid']
            if rid not in cache:
                for i in range(3):
                    try:
                        r=json.loads(sp.check_output(['gh','api',f'repos/kaiwen123-yang/MCP-RL/releases/{rid}']))
                        assert r['tag_name']==a['tag'] and not r['draft']
                        cache[rid]={i['id']:i for i in r['assets']}
                        break
                    except Exception:
                        if i==2:raise
            item=cache[rid][a['id']]
            assert item['state']=='uploaded' and item['name']==a['name'] and item['size']==a['size']
            assert item['digest']=='sha256:'+a['sha256'] and item['browser_download_url']==a['url']
            assert item['id']not in byid
            byid[item['id']]=item['size']
    v.update(verified=len(byid),bytes=sum(byid.values()),audit='GitHub REST ID, URL, tag, state, length and SHA256. No raw payload.')
    (base/'status.json').write_text(json.dumps(v,indent=1,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    print({k:v[k] for k in ('at','active','issues','paired_count','branches_count','verified','bytes')})
