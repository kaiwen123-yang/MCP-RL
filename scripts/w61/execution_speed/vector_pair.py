"""Compare the vectorized single-core path after the ready frozen head has been admitted."""
import os,sys,time,json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import paired as study
from register import save,read
W=study.W;E=study.E/'vector';BASE=study.E
POOL=study.old.LEASE.parents[2]/'work/w61/pool'
NAME='w61-e-speed-v2-vector'
def run_arm(arm,groups,cfg):
    folder=W/'vector-full'/arm
    p=folder/'pair.json'
    if p.exists():return read(p)
    folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    with ThreadPoolExecutor(2) as workers:
        futures=[workers.submit(study.case,arm,case,cpus,folder,cfg) for case,cpus in zip(('A','B'),groups)]
        rows=[f.result() for f in futures]
    result=dict(arm=arm,groups=groups,slots=os.environ['W61_SLOTS'],wall_s=time.monotonic()-start,cases=rows,
                completed=all(z['rc']==0 and z['observed']==128 and z['reason']=='batch_cut' for z in rows))
    save(p,result);print(arm,result['wall_s'],result['completed'],flush=True);return result

def physical():
    cfg=read(study.PROTOCOL);cfg['column_workers']=1
    groups=json.loads(os.environ['W61_PAIR_CPUS']);a=run_arm('vector',groups,cfg)
    if not a['completed']:
        save(E/'full.json',dict(status='technical_interruption',arms={'vector':a},production_eligible=False));return 1
    gold=study.ROOT/'work/w61/learning/cpu-exact-v1/full/exact'
    parity={c:study.old.compare(gold/c,W/'vector-full/vector'/c) for c in ('A','B')}
    exact=all(all(r[k] for k in ('trajectory_float32_bitwise','exact_events_and_rewards','exact_requests','event_ids_ordered','exact_swing_references','same_end')) for r in parity.values())
    reference=read(BASE/'full.json')
    incumbent='v2' if reference.get('production_eligible') else 'v1'
    baseline=reference['arms'][incumbent];cached=baseline['wall_s']/a['wall_s']
    arms={'vector':a,incumbent:baseline}
    if not exact or cached<.97:
        save(E/'full.json',dict(status='complete_real_work',arms=arms,incumbent=incumbent,comparison=parity,source_identical=exact,wall_speedup=cached,production_eligible=False,formal_used=0));return 0
    same_group=baseline['groups']==groups
    incumbent_time=(W/'full'/incumbent/'pair.json').stat().st_mtime
    age=time.time()-incumbent_time
    simultaneous_load=read(POOL/'jobs'/(NAME+'.json'))['resource_sample']
    ref_load=read(POOL/'jobs'/(study.NAME+'.json'))['resource_sample']
    # Reuse only the identical physical CPU partitions and a recent same-host
    # full reference with headroom and a clear margin. Otherwise obtain a
    # whole new reference before enabling this path.
    reuse=same_group and age<=1800 and cached>=1.075 and abs(simultaneous_load['total_cpu_cores']-ref_load['total_cpu_cores'])<=3.
    if not reuse:
        cfg['column_workers']=3 if incumbent=='v2' else 1
        current=run_arm(incumbent,groups,cfg);arms[incumbent]=current
        if not current['completed']:
            save(E/'full.json',dict(status='technical_interruption',arms=arms,production_eligible=False));return 1
        compared={c:study.old.compare(W/'vector-full'/incumbent/c,W/'vector-full/vector'/c) for c in ('A','B')}
        exact=exact and all(all(x[k] for k in ('trajectory_float32_bitwise','exact_events_and_rewards','exact_requests','event_ids_ordered','exact_swing_references','same_end')) for x in compared.values())
    speed=arms[incumbent]['wall_s']/a['wall_s']
    save(E/'full.json',dict(status='closed',arms=arms,source_identical=exact,incumbent=incumbent,comparison=parity,
        wall_speedup=speed,production_eligible=exact and speed>=1.025,same_group=True,reused_recent_full=bool(reuse),original_reference_age_s=age,formal_used=0))
    print('vector qualified',speed,exact,flush=True);return 0
def watch():
    while not (BASE/'full.json').exists():time.sleep(4)
    if read(BASE/'full.json').get('status')!='closed':return 1
    plan=study.ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/parallel-final/live.json'
    # Give the first on-time 8192 frozen campaign its own first native/long
    # admission before placing this additional full measurement on the pool.
    while True:
        r=read(plan)
        if any('-v032-' in n and ('-short-' in n or '-recovered-' in n) and s not in ('awaiting_8192','eligible','waiting','ready','offered') for n,s in r.get('evaluations',{}).items()):break
        jobs=[read(j) for j in (POOL/'jobs').glob('w61-e-final-*-v032-*.json') if '-short-' in j.name or '-recovered-' in j.name]
        if any(q.get('started') for q in jobs):break
        if r.get('completed'):break
        time.sleep(5)
    cfg=read(BASE/'full.json');cores='6' if cfg.get('production_eligible') else '2'
    cmd=[sys.executable,str(study.old.LEASE),'--runtime',str(study.ROOT),'--job',NAME,'--slots','2','--cores',cores,
        '--ram-gib','4.75','--gpu-mib','1500','--scratch-gib','1','--',sys.executable,'-u',str(Path(__file__).resolve()),'physical']
    return subprocess.call(cmd)
if __name__=='__main__':raise SystemExit(physical() if sys.argv[1:]==['physical'] else watch())
