"""Certify completed P14 compact deliveries without editing any former worker or receipt.
Run from the independent development checkout. Rehash every original archive to a sink.
"""
import os,sys,subprocess as sp,collections,csv,json,re,time
from pathlib import Path
from .common import BASE,ROOT,POOL,PUB,read,put,sha,check,now
from p04.delivery import closed
from p08.retire import verify_group
from p08.v3_barrier import verify_publication
from p10.reclaim import control_evidence
def github(path):
    q=['gh','api','repos/kaiwen123-yang/MCP-RL/'+path]
    for j in range(4):
        r=sp.run(q,capture_output=True)
        if not r.returncode:return json.loads(r.stdout)
        time.sleep(2**j)
    raise ValueError(path)
def certify(rev,lane,contact=False,motion=False):
    check(re.fullmatch(r'[a-f0-9]{40}',rev) and re.fullmatch(r'[a-z][0-9]?',lane),'identity')
    root=BASE/('MCP-RL-p04-'+rev[:12])
    w=root/'work/p04'
    tag='P14'+lane.upper();prefix='P04-dev-PX14'+lane.upper()+'-'
    d=w/tag
    status=read(d/'status.json')
    head=read(d/'boundary.json')
    check(status['source']==head['source']==rev and status['registry']==head['registry'],'version')
    check(not status['wall_deadline_enabled'] and status['deadline']is None and not status['kill_on_conversation_end'],'time')
    check(status['finished'] or (lane=='p' and read(d/'latest.json')['phase']=='hold'),'not terminal')
    if status['finished']:check(read(d/'complete.json')['results']==sha(d/'status.json'),'final state')
    name='p04-dev-'+rev[:12];g=github('releases/tags/'+name)
    check(g['tag_name']==name and github('commits/'+name)['sha']==rev,'release commit')
    assets={}
    for index in range(1,100):
        page=github("releases/%s/assets?per_page=100&page=%d"%(g['id'],index))
        assets.update({v['id']:v for v in page})
        if len(page)<100:break
    store=ROOT/'results/terrain_memory/p14'/('motion-20261227/receipts' if motion else 'contact-20261226/receipts' if contact else 'audit-20261226')
    store.mkdir(exist_ok=True,parents=True)
    rows=[];fail=[];compact=0;other=collections.Counter()
    for k,t in sorted(status['tasks'].items()):
        check(k.startswith(prefix),'ticket scope')
        if t['stage']not in ('done','error'):
            other[t['stage']]+=1;continue
        check(t.get('assets') and t['lease']==sha(POOL/(k+'.json')),'publication '+k)
        ids=verify_publication(k,rev,t['lease'])
        check(t['assets']==ids,'asset ID')
        ticket=POOL/(k+'.json')
        sign=read(d/'accepted'/ticket.name)
        path=w/k
        z=read(path/'result.json')
        check(z['id']==sign['id']==k and sign['result']==t['result']==sha(path/'result.json') and
              z['source']==sign['source']==rev and sign['lease']==t['lease'],'accepted')
        if t['stage']=='done':
            if z['group']=='control':
                check(control_evidence(path,z,prefix),'compact control signature')
                compact+=1
            if (path/'data.json').exists():check(sha(path/'data.json')==z['digest'],'payload digest')
        else:
            check(z['blocked'],'expected technical failure')
            fail.append(k)
        src,files=closed(ticket)
        check(src==rev,'ticket source')
        parts=[[]];size=0
        for f in files:
            n=f.stat().st_size
            if size+n>1150*1024**2:parts.append([]);size=0
            parts[-1].append(f);size+=n
        proof=read(PUB/'complete'/ticket.name)
        check(len(proof['assets'])==len(parts),'part count')
        for a,part in zip(proof['assets'],parts):
            h=assets[a['id']]
            check(h['state']=='uploaded' and h['name']==a['name'] and h['digest']=='sha256:'+a['sha256']
                  and h['size']==a['size'] and a['rid']==g['id'],'remote object')
            verify_group(part,a)
            rows.append(dict(job=k,status=t['stage'],members=len(part),id=a['id'],bytes=a['size'],digest=h['digest'],url=h['browser_download_url']))
    old=read(d/'reclaimed.json')if (d/'reclaimed.json').is_file()else {}
    result=dict(at=now(),lane=tag,source=rev,release=g['html_url'],release_id=g['id'],signed_jobs=len({r['job']for r in rows}),
        technical_failure_receipts=fail,unissued=dict(other),controls_with_valid_hash=compact,assets=len(rows),
        bytes=sum(x['bytes']for x in rows),members=sum(x['members']for x in rows),streams_verified=len(rows),
        legacy_storage_checks_with_errors=len(old.get('issues',{})),automated_disposal=False,
        note="Signatures, member bytes, tar SHA-256 and current GitHub asset metadata verified. No archive or removal by this checker.")
    put(store/(lane+'.json'),result)
    with (store/(lane+'.csv')).open('w')as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');c.writeheader();c.writerows(rows)
    print(tag,len(rows),compact,result['members'],result['bytes'],len(fail),'legacy issues',result['legacy_storage_checks_with_errors'],flush=True)
if __name__=='__main__':
    contact=sys.argv[1:2]==['--contact']
    motion=sys.argv[1:2]==['--motion']
    for arg in sys.argv[1+int(contact or motion):]:
        lane,rev=arg.split('=',1);certify(rev,lane,contact,motion)
