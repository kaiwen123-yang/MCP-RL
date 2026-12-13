"""Audit the shared X5 evidence from P04. No remote writes, inference or training.
--fetch retrieves compact verified metrics only. Default recomputes from local metrics.
"""
from pathlib import Path
from statistics import mean
import json,csv,sys,hashlib,subprocess,collections
base=Path(__file__).resolve().parents[2]/'results/terrain_memory/p04'
out=base/'x5'
out.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_bytes())
def dump(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def need(x,reason):
    if not x:raise ValueError(reason)
seeds=[7661,7662,7663]
arms=['base','clock','wide','both']
jobs=read(base/'snapshot.json')['rows']
cross=read(base/'xdr/matched-receipts.json')['cross']
REDUCE=r"""
from pathlib import Path
import json,hashlib,collections
p=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs')
def j(f):return json.loads(f.read_bytes())
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
pack={}
for k,h in targets.items():
 t=j(p/('P04-dev-'+k+'.json'));assert t['exit_code']==0 and t['job']=='P04-dev-'+k
 d=Path(t['runtime'])/'work/p04'/t['job']
 r=j(d/'receipt.json')
 assert r['ok'] and r['id']==d.name and sha(d/('summary.json' if k.startswith('X5-test-') else 'receipt.json'))==h, k
 assert all(sha(d/file)==v for file,v in r['files'].items())
 if k.startswith('X5-fit-'):
  assert r['files']['weights.pt']==r['checkpoint'] and r['files']['resume.pt']==r['resume']
  assert r['config']==j(d/'start.json')
  pack[k]=dict(receipt=h,source=r['source'],steps=r['steps'],roundtrip=r['roundtrip'],checkpoint=r['checkpoint'],resume=r['resume'],config=r['config'])
 else:
  assert r['input_digest']==r['files']['inputs.csv']
  pack[k]=dict(receipt=sha(d/'receipt.json'),summary=h,source=r['source'],weight=r['checkpoint'],model_source=r['training_source'],samples=r['samples'],
   obs=r['input_digest'],score=j(d/'summary.json'),scorer=j(d/'start.json')['scorer'])
print(json.dumps(pack,allow_nan=False,separators=(',',':')))
"""
if '--fetch' in sys.argv:
    targets={k:v['sha256'] for k,v in jobs.items() if k.startswith(('X5-fit-','X5-test-'))}
    need(len(targets)==24,'incomplete fit/test roster')
    cmd=['ssh','-o','BatchMode=yes','-T','autodl-d57','export CODEX_HOOK=0; nice -n 16 /root/miniconda3/bin/python -B -']
    raw=subprocess.check_output(cmd,input=('targets='+repr(targets)+'\n'+REDUCE).encode())
    data=json.loads(raw)
    (out/'metrics.json').write_bytes((json.dumps(data,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode())
d=read(out/'metrics.json')
rows=[];ids=[];shadow=[];keys={};views=[];ref={}
for seed in seeds:
    for arm in arms:
        cell=f'{arm}-{seed}'
        m='X5-fit-'+cell;e='X5-test-'+cell
        t=d[m];s=d[e];cfg=t['config']
        for k in (m,e):need(d[k].get('summary',d[k]['receipt'])==jobs[k]['sha256'],k+' selection drift')
        need(t['steps']==4096 and cfg['batch']==2048 and cfg['examples']==8388608 and cfg['parameters']==72679405 and
            cfg['training_endpoints']==545534 and t['roundtrip'] and cfg['arm']==arm and cfg['seed']==seed,'cell')
        need(cfg['timing_loss_weight']==(.12 if arm in ('clock','both') else 0) and
             len(cfg['views'])==(6 if arm in ('wide','both') else 3),'treatment')
        need(s['weight']==t['checkpoint'] and s['model_source']==t['source'] and len(s['score'])==19 and
             s['samples']==4272701,'test')
        for k in ('initial','grid_sha','driver_sha'):
            need(keys.setdefault((seed,k),cfg[k])==cfg[k],k)
        for k in ('views_sha','streams_sha'):
            need(keys.setdefault((seed,len(cfg['views']),k),cfg[k])==cfg[k],k)
        for k in ('obs','scorer'):need(keys.setdefault(k,s[k])==s[k],k)
        ids.append(dict(seed=seed,arm=arm,weight=s['weight'],resume=t['resume'],init=cfg['initial'],
                        draws=cfg['grid_sha'],packet_draws=cfg['views_sha'],test=s['obs'],queries=s['samples']))
        for tag,r in s['score'].items():
            for rule,z in r['rules'].items():
                need(z['n']==150 and z['censored']==3 and z['n_pos']==106 and z['n_neg']==96 and
                     z['match10']+z['early10']+z['late10']+z['miss']==150,'event counts')
                rows.append(dict(seed=seed,arm=arm,domain=tag,rule=rule,force_N=r['pressure']['force'],brier10=r['pressure']['brier10'],
                    **{k:z[k]for k in ('strict','match10','reported_before','not_sustained','late10','miss','false_pos','false_neg','deep_fp','balanced_error')}))
        for block in range(3):
            z=cross[f'X5-cross-{cell}-{block}']
            need(z['weight']==s['weight'] and z['observed']==[92,92,96][block],'cross')
            for domain,v in z['shadow'].items():
                need(ref.setdefault((block,domain),v['pd9'])==v['pd9'],'PD9 identity')
                shadow.append(dict(seed=seed,arm=arm,block=block,domain=domain,**v['pair50'],pd9_strict=v['pd9']['strict']))
need(len(set(x['weight']for x in ids))==12 and len(set(x['init']for x in ids))==3,'distinct weights')
need(len(rows)==1368 and len(shadow)==144,'coverage')
dump('identities.csv',ids);dump('views.csv',rows);dump('cross.csv',shadow)
domains=sorted({q['domain'] if q['domain']=='clean' else q['domain'][:-1] for q in rows})
fields=list(rows[0])[4:]
means=[];effects=[]
for domain in domains:
    for rule in sorted({q['rule'] for q in rows}):
        by={}
        for seed in seeds:
            for arm in arms:
                a=[x for x in rows if x['arm']==arm and x['seed']==seed and x['rule']==rule and x['domain'] in (domain,domain+'0',domain+'1')]
                need(len(a)==(1 if domain=='clean' else 2),domain)
                by[arm,seed]={k:mean(z[k] for z in a) for k in fields}
            for k in fields:
                a,b,c,e=[by[arm,seed][k] for arm in arms]
                effects.append(dict(domain=domain,rule=rule,seed=seed,metric=k,clock=(b-a+e-c)/2,wide=(c-a+e-b)/2,interaction=e-c-b+a))
        for arm in arms:
            means.append(dict(domain=domain,rule=rule,arm=arm,**{k:mean(by[arm,n][k]for n in seeds) for k in fields}))
dump('means.csv',means);dump('contrasts.csv',effects)
print('paired',len(ids),'weights',len(rows),'scores',len(shadow),'shadow blocks/views',keys['obs'])
