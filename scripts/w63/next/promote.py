"""B+ delay-bias only. The 9db1ea329 execution sources, build, actor and disturbance stay frozen."""
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,sys,os,subprocess as sp
import harvest as h
from harvest import RT,ROOT,WORK,JOBS,DEST,HEAD,read,write,now
sys.path[:0]=[str(RT/'scripts'),str(RT/'src')]
os.environ['PYTHONPATH']=os.pathsep.join([str(RT/'scripts'),str(RT/'src'),str(RT/'work/upstreams/mujoco_mpc/python')])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def name(c,stage):
    return ('next-b2-bias-delay-bias-' if stage=='E30' else 'next-bplus-bias-delay-bias-')+c.lower()+'-'+stage.lower()
def eligible(c):
    review=read(ROOT/DEST/'bplus-admission.json')
    a=review['cases'][c];old=JOBS/name(c,'E30')
    r=read(old/'receipt.json')
    assert r['passed'] and r['source_commit']==HEAD==review['runtime'] and r['physics_steps']==150000
    assert a['prior_receipt']==sha(old/'receipt.json') and a['build']==r['build']
    assert a['video_map']==sha(JOBS/('video-'+old.name)/'full-native.pts.npz')
    assert sha(JOBS/('video-'+old.name)/'full-native.mp4')==a['movie_sha256']
    assert review['reviewed_failure_movies']==6 and review['issued_scope']==['delay-bias-A','delay-bias-B']
    assert read(RT/'experiments/terrain_memory/w63/reorientation/next-evidence-v2.json')['budget_caps_not_quotas']['Bplus_same_case_new_E60']==6
    assert sp.check_output(['git','rev-parse','HEAD'],text=True,cwd=RT).strip()==HEAD
    return r
def child(c):
    from w63.next import execution_run as frozen
    native=frozen.native
    r=eligible(c);folder=JOBS/name(c,'E60')
    sys.path.insert(0,str(RT/'scripts/w63/next'))
    old_contract=read(JOBS/name(c,'E30')/'execution-contract.json')
    source=old_contract['w57_execution_sources']
    for f,digest in source.items():assert sha(RT/f)==digest, f
    def read_inputs(p):
        v=read(p)
        if P(p).name=='execution-contract.json' and 'w57_execution_sources' in v:
            assert sha(P(p))==old_contract['w63']['source_W59_contract_sha256']
            v['w57_execution_sources']=source
        return v
    native.read=read_inputs
    native.BACKEND=frozen.BACKEND
    native.job_id=lambda method,dist,case,stage:name(case,stage)
    native.run('bias-port-v2','delay-bias',c,'E60')
    q=folder/'receipt.json';v=read(q)
    assert v['build']==r['build'] and v['contract_sha256']==sha(folder/'execution-contract.json')
    v.update(source_commit=HEAD,r2_gate_sha256=r['r2_gate_sha256'],predecessor=r['job'],training_updates=0,
             formal_training=False,hardware=False)
    write(q,v)
def dispatch(pair):
    c,cpu=pair;r=eligible(c);path=JOBS/name(c,'E60')
    path.mkdir(exist_ok=False)
    item=dict(job=path.name,source_commit=HEAD,stage='B+',case=c,disturbance='delay-bias',predecessor=r['job'],
              runner_sha256=sha(P(__file__)),approval_sha256=sha(ROOT/DEST/'bplus-admission.json'),
              stage_limit_s=60,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    write(path/'dispatch.json',item)
    with (path/'worker.log').open('x') as log:
        rc=sp.call(['taskset','-c',','.join(map(str,cpu)),sys.executable,'-B','-u',str(P(__file__).resolve()),c],
                   cwd=RT,stdout=log,stderr=sp.STDOUT)
    rec=path/'receipt.json'
    out=dict(job=path.name,wall_end=now(),exit_code=rc,receipt=rec.is_file(),source_commit=HEAD)
    if rec.is_file():
        v=read(rec);out.update({k:v[k] for k in ('stage_status','passed','reason','physical_s','physics_steps')})
    write(path/'worker-exit.json',out);print(out,flush=True)
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in ('A','B'):child(sys.argv[1])
    else:
        groups=json.loads(os.environ['W61_PAIR_CPUS']);assert len(groups)==2
        for c in 'AB':eligible(c)
        with (WORK/'bplus-issued.json').open('x') as f:
            json.dump(dict(time=now(),source=HEAD,groups=groups,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False),f)
        with ThreadPoolExecutor(2) as pool:list(pool.map(dispatch,zip('AB',groups)))
