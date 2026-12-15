"""Audit the closed P07 ledger and GitHub asset metadata. Only reads remote evidence."""
import csv, json, subprocess as sp, datetime as dt, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

DEST=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/final'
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

records=[]; assets=[]
for p in sorted([*pool.glob('P04-dev-?7-*.json'),*pool.glob('P04-dev-P7X-*.json')]):
    j=load(p)
    assert j['state']=='ended' and j['job']==p.stem
    d=Path(j['runtime'])/'work/p04'
    src=(d/(p.stem+'.issued')).read_text().strip()
    assert Path(j['runtime']).name=='MCP-RL-p04-'+src[:12]
    key=sha(p)
    proof=home/'complete'/p.name
    verified=[]
    if j['exit_code']==0:
        r=load(proof)
        assert r['ticket_sha256']==key and r['source']==src and r['job']==p.stem and r['assets']
        for a in r['assets']:
            assert a==load(home/'proofs'/(a['name']+'.json'))
            assert a['state']=='uploaded' and a['name'].startswith(p.stem+'-') and a['source']==src and a['size']>0
            verified.append(a)
            assets.append(dict(job=p.stem,**{k:a[k]for k in ('id','rid','tag','name','state','size','sha256','at','url')}))
    else:
        assert not proof.exists()
    records.append(dict(job=p.stem,source=src,started=j['started'],ended=j['ended'],exit_code=j['exit_code'],
                        sha256=key,parts=len(verified),bytes=sum(a['size']for a in verified)))
q={}
for rev,n in [('7ee742344082','S7-night'),('2cf62c9ff9cc','P7X-queue'),('a73e19c2bfa8','S7-extra')]:
    d=load(w(rev)/n/'status.json')
    assert d['finished'] and d['plan']==sha(w(rev)/n/'plan.json')
    q[n]=dict(counts=dict(collections.Counter(x.get('stage',x.get('state'))for x in d['rows'].values())),finished=d['finished'],
               issues=d.get('issues',d.get('errors',{})),plan=d['plan'],activated=d.get('activated'))
for rev,n in [('009a9a285317','P07-run'),('8fc400c61b16','P07-overnight'),('a73e19c2bfa8','P07-throughput')]:
    d=load(w(rev)/n/'state.json')
    q[n]=dict(finished=d['finished'],restarted=d.get('restored',d.get('restarts',{})))
    assert d['finished']
lg=load(w('8fc400c61b16')/'P07-overnight/latest.json')['ledger']
assert not lg['active'] and not lg['pending'] and lg['verified']==len([r for r in records if r['exit_code']==0])
print(json.dumps([records,assets,q]))
"""
def audit_release(rid):
    for attempt in range(3):
        try:
            doc=json.loads(sp.check_output(['gh','api','repos/kaiwen123-yang/MCP-RL/releases/'+str(rid)]))
            assert doc['id']==rid and not doc['draft']
            return doc['tag_name'],{t['id']:t for t in doc['assets']}
        except Exception:
            if attempt==2:raise
            time.sleep(2)

def main():
    cmd="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1; exec ionice -c 3 nice -n 15 /root/miniconda3/bin/python -B -"
    rows,assets,q=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=REMOTE.encode()))
    ids=sorted(set(a['rid']for a in assets))
    assert len({a['id']for a in assets})==len(assets)
    with ThreadPoolExecutor(max_workers=3)as pool:
        db=dict(zip(ids,pool.map(audit_release,ids)))
    for a in assets:
        tag,index=db[a['rid']]
        actual=index[a['id']]
        assert a['tag']==tag and all(actual[k]==a[k]for k in ('state','id','name','size'))
        assert actual['digest']=='sha256:'+a['sha256'] and actual['browser_download_url']==a['url']
    result=dict(at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds'),
                tickets=len(rows),completed=sum(t['exit_code']==0 for t in rows),assets=len(assets),
                releases=len(ids),bytes=sum(t['size']for t in assets),last_upload=max(t['at']for t in assets),
                method='W61 ticket hash, upload proof and live GitHub release metadata with SHA-256',queues=q)
    DEST.mkdir(exist_ok=True,parents=True)
    for name,data in [('ledger',rows),('assets',assets)]:
        with (DEST/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
    (DEST/'delivery.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')
    print({k:v for k,v in result.items() if k!='queues'})
if __name__=='__main__':main()
