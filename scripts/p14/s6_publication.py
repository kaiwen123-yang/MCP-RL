"""Recover stale, incomplete GitHub starter names for this queue. P04 owns byte uploads."""
from datetime import datetime
import fcntl,time
from .common import *
import importlib
_lane=os.environ.get('P14_LANE','g')
g=importlib.import_module('p14.'+(_lane if _lane in ('g','h','i','j','k','l','m','n','n2','o','p','p2','s','p3','q','y','s2','z','x','x2','p4','q2','x3','p5','z2','s3','a2','s4','j2','b2','c2','v2','v3','z3','v4','z4','v5','j3','d2','d3','g2','w2','g3','w3','w4','d4','e4','j4','b4','d5','w5','z5','e5','t4','l4','g4','e6','h4','a5','d6','u5','k5','h5','c6','k6','u6','k7','b5','t5','h7','k8','j8','r8','v8','m8','n8','o8','p8','q8','r9','t9') else 'g'))
from p04.delivery import closed
from p08.retire import verify_group

def gh(path,*options):
    return json.loads(subprocess.check_output(['gh','api','repos/kaiwen123-yang/MCP-RL/'+path,*options]))

def epoch(t):return datetime.fromisoformat(t.replace('Z','+00:00')).timestamp()

def resolve(k,rev):
    name=k+'-0000.tar'
    if any((PUB/q/(name+'.json')).exists()for q in ('proofs','posted')):return
    f=PUB/'plans'/name
    if not f.is_file():return
    plan=read(f)
    check(plan['tag']=='p04-dev-'+rev[:12] and plan['name']==name and plan['source']==rev,'plan')
    attempts=read(PUB/'attempts'/name)
    if not 0<len(attempts)<6:return
    page=1
    while True:
        assets=gh(f"releases/{plan['rid']}/assets?per_page=100&page={page}")
        hit=next((x for x in assets if x['name']==name),None)
        if hit or len(assets)<100:break
        page+=1
    if not hit or hit['state']!='starter':return
    key=f"releases/assets/{hit['id']}"
    row=gh(key)
    if time.time()-epoch(row['updated_at'])<120:return
    check(row['state']=='starter' and row['name']==name and not row.get('digest') and row['download_count']==0
       and row['size']==plan['size'] and row['uploader']['login']=='kaiwen123-yang'
       and abs(epoch(row['created_at'])-epoch(attempts[-1]))<35,'starter identity')
    source,files=closed(POOL/(k+'.json'))
    check(source==rev,'source')
    verify_group(files,plan)
    if (PUB/'complete'/(k+'.json')).exists() or gh(key)['state']!='starter':return
    alt=name[:-4]+f"-incomplete-upload-{row['id']}.tar"
    note=g.D/('interrupted-'+str(row['id'])+'.json')
    data=dict(job=k,source=rev,at=now(),preserved_name=alt,plan=plan,asset_id=row['id'])
    put(note,data)
    gh(key,'--method','PATCH','-f','name='+alt)
    after=gh(key)
    check(after['id']==row['id']and after['name']==alt and after['state']=='starter','starter retention')
    put(note,dict(data,verified=now()))
    print(now(),k,'preserved',row['id'],flush=True)

def main():
    rev=frozen()
    jobs,_=g.load()
    with (g.D/'publication.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        peak=0
        while True:
            current=g.D/'latest.json'
            if current.exists():
                q=read(current)
                peak=max(peak,q.get('counts',{}).get('running',0))
                running=[k for k in q.get('active',[]) if (POOL/(k+'.json')).exists()
                         and read(POOL/(k+'.json'))['state']=='running']
                stages=sorted(set(read(g.D/'intents'/(k+'.json'))['row']['args'][0]
                    for k in running if k.startswith(g.PREFIX+'control-')))
                put(g.D/'collection.json',dict(at=now(),high_water=peak,running=running,
                    stages=stages,source=rev,progress=q.get('progress'),counts=q.get('counts'),
                    completed_paths=q.get('physics_positions'),published=q.get('published'),
                    backlog=q.get('awaiting_upload'),technical=q.get('issues'),uploads=q.get('upload_issues')))
            if (g.D/'complete.json').exists():return
            issues=read(PUB/'delivery.json')['issues']
            for k in jobs.keys()&issues.keys():
                if issues[k]=='metadata_mismatch'and not (PUB/'complete'/(k+'.json')).is_file():
                    try:resolve(k,rev)
                    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
                        print(now(),k,type(exc).__name__,flush=True)
            time.sleep(24)
if __name__=='__main__':main()
