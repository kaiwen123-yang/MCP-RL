"""One conditional B+ E60. The earlier loaded B failure precludes any B launch."""
from pathlib import Path as P
import json,sys,os,subprocess as sp,hashlib,fcntl,time
import harvest as h
from harvest import ROOT,RT,WORK,JOBS,STATE,DEST,HEAD,read,write,now
from finish_plus import snapshot
sys.path[:0]=[str(RT/'scripts'),str(RT/'src')]
os.environ['PYTHONPATH']=os.pathsep.join([str(RT/'scripts'),str(RT/'src'),str(RT/'work/upstreams/mujoco_mpc/python')])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
prior='next-b2-bias-combined-a-e30'
job='next-bplus-bias-combined-a-e60'
folder=JOBS/job
def qualify():
    a=read(ROOT/DEST/'combined-admission.json')
    p=JOBS/prior/'receipt.json'
    r=read(p)
    assert a['case']=='A' and r['case']=='A' and r['disturbance']=='combined' and r['passed']
    assert a['prior_sha256']==sha(p) and r['source_commit']==HEAD and r['physics_steps']==150000
    assert a['video_clock_sha256']==sha(JOBS/('video-'+prior)/'full-native.pts.npz')
    assert len(a['prior_failures_reviewed'])==6
    assert read(RT/'experiments/terrain_memory/w63/reorientation/next-evidence-v2.json')['budget_caps_not_quotas']['Bplus_same_case_new_E60']==6
    return r
def run():
    from w63.next import execution_run as frozen
    native=frozen.native
    r=qualify();c=read(JOBS/prior/'execution-contract.json')
    assert sha(JOBS/prior/'execution-contract.json')==r['contract_sha256']
    sys.path.insert(0,str(RT/'scripts/w63/next'))
    sources=c['w57_execution_sources']
    for k,v in sources.items():assert sha(RT/k)==v
    def base(p):
        v=read(p)
        if P(p).name=='execution-contract.json' and 'w57_execution_sources' in v:
            assert sha(P(p))==c['w63']['source_W59_contract_sha256']
            v['w57_execution_sources']=sources
        return v
    native.read=base;native.BACKEND=frozen.BACKEND
    native.job_id=lambda method,dist,case,stage:{'E30':prior,'E60':job}[stage]
    native.run('bias-port-v2','combined','A','E60')
    q=folder/'receipt.json';v=read(q)
    assert v['build']==r['build']
    v.update(source_commit=HEAD,r2_gate_sha256=r['r2_gate_sha256'],predecessor=prior,training_updates=0,formal_training=False,hardware=False)
    write(q,v)
def send():
    with (STATE/'publisher-bplus.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        r=h.close_one(job);snapshot(r,'result')
        write(STATE/(job+'.result'),r)
        media=h.movie(job) if r['receipt'] else None
        r['assets']=h.deposit(job,'closed' if r['receipt'] else 'technical_interruption')
        if media and media['movies']:
            r['assets']+=h.deposit('video-'+job,'closed')
            r['video_clock']=[{k:v[k] for k in ('frame_count','first_pts_s','last_pts_s','first_real_s','last_real_s','sha256')} for v in media['movies']]
        snapshot(r,'delivery');write(STATE/(job+'.delivered'),r)
def start():
    qualify();folder.mkdir(exist_ok=False)
    write(folder/'dispatch.json',dict(job=job,stage='B+',case='A',disturbance='combined',predecessor=prior,source_commit=HEAD,
        runner_sha256=sha(P(__file__)),approval_sha256=sha(ROOT/DEST/'combined-admission.json'),
        stage_limit_s=60,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
    with (folder/'worker.log').open('x') as log:
        rc=sp.call([sys.executable,'scripts/w61/lease.py','--runtime',str(RT),'--job','w63-next-v2-bplus-combined-a',
            '--slots','1','--cores','1','--ram-gib','5','--gpu-mib','4096','--scratch-gib','5','--',sys.executable,
            '-B','-u',str(P(__file__).resolve()),'worker'],cwd=RT,stdout=log,stderr=sp.STDOUT)
    q=folder/'receipt.json'
    v=dict(job=job,source_commit=HEAD,exit_code=rc,wall_end=now(),receipt=q.exists())
    if q.exists():
        r=read(q);v.update({k:r[k] for k in ('stage_status','passed','reason','physical_s','physics_steps')})
    write(folder/'worker-exit.json',v);print(v,flush=True)
    send()
if __name__=='__main__':
    if sys.argv[1:] == ['worker']:run()
    elif sys.argv[1:] == ['delivery']:send()
    elif sys.argv[1:] == ['issue']:start()
