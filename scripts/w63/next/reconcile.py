"""Reconcile complete jobs with live GitHub state. A lost response never reissues a simulation."""
import sys, os, json, subprocess as sp, time, fcntl, hashlib
from pathlib import Path as P
from datetime import datetime
from zoneinfo import ZoneInfo
HERE=P(__file__).resolve().parents[3]
BASE=HERE.parent
RT=BASE/'MCP-RL-w63-next-runtime'
B1=BASE/'MCP-RL-w63-auto-runtime'
CONF=HERE/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next'
TMP=HERE/'work/auto'
REPO='kaiwen123-yang/MCP-RL'
def read(p):return json.loads(p.read_bytes())
def stamp():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,doc):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(p.name+f'.{os.getpid()}.pending')
    t.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=1)+'\n');t.replace(p)
def api(path):
    return json.loads(sp.check_output(['gh','api','repos/'+REPO+'/'+path],text=True))
def prove(assets,remote):
    idx={r['id']:r for r in remote['assets']}
    assert len(assets)>0 and len(set(x['id'] for x in assets))==len(assets)
    for x in assets:
        a=idx.get(x['id'])
        if not a:raise RuntimeError('Missing live asset id '+str(x['id']))
        if a['state']!='uploaded' or not all(a[k]==x[k] for k in ('id','name','size','digest','browser_download_url')):
            raise ValueError('Differing remote asset '+x['name'])
def upload(rt,job,source,rel):
    from w63 import delivery
    work=rt/'work/w63'
    delivery.WORK=work;delivery.PUB=work/'published'
    delivery.PUB.mkdir(parents=True,exist_ok=True)
    delivery.release=lambda:dict(id=rel['id'],tag_name=rel['tag_name'])
    old=delivery.originals
    def select(k):
        for p,n in old(k):
            if p.suffix.lower() not in {'.json','.jsonl','.npz','.mp4','.xml','.log','.bin','.mjb','.csv'}:continue
            if p.is_symlink() or not p.resolve().is_relative_to(work):continue
            if p.suffix in ('.json','.jsonl','.log','.xml'):
                with p.open('rb') as f:
                    for line in f:
                        if any(t in line.lower() for t in (b'authorization: bearer',b'github_pat_',b'-----begin private',b'ghp_',b'access_token=')):
                            raise ValueError('Non-public content')
            yield p,n
    delivery.originals=select
    try:
        out=delivery.PUB/job/'complete.json'
        if out.is_file():
            doc=read(out);assert doc['job']==job and doc['source_commit']==source
            prove(doc['assets'],rel);return doc['assets']
        # Finish the existing deterministic volumes. The upstream publisher reconciles ambiguous POST by name and digest.
        delivery.publish(dict(id=job,state='closed',source_commit=source))
        return read(out)['assets']
    finally:delivery.originals=old

def render(rt,job):
    p=rt/'work/w63/jobs'/('video-'+job)/'receipt.json'
    if not p.exists():
        env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(rt/'scripts'),str(rt/'src'),str(rt/'work/upstreams/mujoco_mpc/python')]))
        record=TMP/(job+'.render.log')
        task=['-m','w63.media',job] if rt==RT else [str(HERE/'scripts/w63/next/pair_movie.py'),job]
        with record.open('ab') as log:
            sp.run([sys.executable,'-B','scripts/w61/lease.py','--runtime',str(rt),'--job','w63-evidence-'+job,
                '--slots','1','--cores','1.3','--ram-gib','4','--gpu-mib','1800','--scratch-gib','1','--',
                sys.executable,'-B','-u',*task],cwd=rt,env=env,stdout=log,stderr=sp.STDOUT,check=True)
    data=read(p)
    assert data['parent_sha256']==sha(rt/'work/w63/jobs'/job/'receipt.json')
    for x in data['movies']:
        assert sha(P(x['path']))==x['sha256'] and P(x['pts_file']).exists()
    return data
def deliver(job):
    is60=job.startswith('next-bplus-')
    rt=RT if is60 else B1
    root=rt/'work/w63';folder=root/'jobs'/job
    r=read(folder/'receipt.json');src=r['source_commit']
    if is60:
        assert sha(P(r['native_result']))==r['native_sha256']
        assert sha(folder/'execution-contract.json')==r['contract_sha256']
    else:
        assert sha(folder/'acquisition.json') and read(folder/'acquisition.json')['source_commit']==src
    tag='s1-w63-next-b2-20261210' if is60 else 's1-w63-next-b1-20261210'
    key='releases/tags/'+tag
    if not is60:
        latest=json.loads(sp.check_output(['gh','api','repos/'+REPO+'/releases?per_page=15','--jq','[.[].tag_name]'],text=True))
        if tag not in latest:
            sp.run(['gh','release','create',tag,'--repo',REPO,'--target',src,'--latest=false','--title','S1 W63 B1 · target RR timing pairs','--notes','Same-parent loaded and fresh branches. Timing and execution evidence only. Per-part source extents are in W63-members.json.'],check=True)
    rel=api(key)
    assert rel['tag_name']==tag
    complete=TMP/(job+'.remote.json')
    if complete.exists():
        prev=read(complete);prove(prev['assets'],rel);return prev
    video=None
    if (is60 and (P(r['raw'])/'trajectory.npz').is_file()) or (not is60 and list(folder.glob('*-0/result.json'))):
        video=render(rt,job)
    assets=upload(rt,job,src,rel)
    if video and video['movies']:
        assets=assets+upload(rt,'video-'+job,src,rel)
    live=api(key);prove(assets,live)
    row=dict(job=job,source_commit=src,verified_at=stamp(),release=live['html_url'],receipt_sha256=sha(folder/'receipt.json'),assets=assets,
             bytes=sum(x['size'] for x in assets),media=[{k:v[k] for k in ('sha256','frame_count','first_real_s','last_real_s','first_pts_s','last_pts_s')} for v in (video or {}).get('movies',[])])
    save(complete,row)
    print(stamp(),job,'confirmed',len(assets),row['bytes'],flush=True)
    return row
def main(job):
    lock=(RT/'work/w63/next-publish/publisher-bplus.lock' if job.startswith('next-bplus-') else TMP/'b1-upload.lock')
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        deliver(job)
if __name__=='__main__':main(sys.argv[1])
