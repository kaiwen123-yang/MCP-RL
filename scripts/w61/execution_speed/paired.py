"""Clock complete two-case on-policy collectors through the same atomic pair, with v1 as the control."""
import json,os,sys,time,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'scripts/w61/cpu_sampling'))
import experiment as old
W=ROOT/'work/w61/learning/execution-speed-v2';E=old.OUT.parent/'w61-e-execution-speed-v2'
PROTOCOL=ROOT/'experiments/terrain_memory/w61/learning/execution-speed-v2.json'
NAME='w61-e-speed-v2-full'
def case(arm,case,cpus,folder,config):
    v1=config['v1_runtime']
    entry=Path(v1['driver']).parent/'entry.py' if arm=='v1' else HERE/'entry.py'
    build=v1['build'] if arm=='v1' else W/'build/identity.json'
    if arm=='vector':entry=W/'vector/entry.py';build=W/'vector/identity.json'
    ck=old.START/'ppo-s6001/policy-001.pt'
    if old.digest(ck)!=config['checkpoint_sha256']:raise ValueError('Input policy identity differs')
    args=['taskset','-c',','.join(map(str,cpus)),sys.executable,'-u',str(entry),'--out',str(folder/case),
        '--weights',str(ck),'--method','PPO','--seed','6001','--version','1','--episode','0','--case',case,
        '--role','train','--offset','0','--quota','128','--duration','60']
    env=dict(os.environ,W61_EXACT_ROOT=str(ROOT),W61_EXACT_BUILD=str(build),W61_COLUMN_WORKERS=str(config['column_workers']),
        OMP_WAIT_POLICY='PASSIVE',GOMP_SPINCOUNT='1000',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (folder/(case+'.log')).open('w') as f:r=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
    out=folder/case/'result.json';raw=old.read(out) if out.exists() else {}
    return dict(case=case,rc=r.returncode,actor=config['checkpoint_sha256'],command=args,
                physical_s=raw.get('physical_s'),observed=raw.get('observed'),reason=raw.get('reason'),cpu_h=raw.get('cpu_h'),
                wall_s=raw.get('wall_s'),resource_max_rss_gib=raw.get('max_rss_gib'))

def physical():
    config=old.read(PROTOCOL);groups=json.loads(os.environ['W61_PAIR_CPUS'])
    if len(groups)!=2:raise ValueError('An atomic pair is required')
    arms={};gold=ROOT/'work/w61/learning/cpu-exact-v1/full/exact'
    for arm in config['order']:
        folder=W/'full'/arm
        if (folder/'pair.json').exists():arms[arm]=old.read(folder/'pair.json');continue
        folder.mkdir(parents=True,exist_ok=False)
        begin=time.monotonic()
        with ThreadPoolExecutor(2) as ex:
            futures=[ex.submit(case,arm,c,group,folder,config) for c,group in zip(('A','B'),groups)]
            rows=[f.result() for f in futures]
        span=time.monotonic()-begin
        valid=all(r['rc']==0 and r['observed']==128 and r['reason']=='batch_cut' for r in rows)
        pair=dict(arm=arm,completed=valid,cases=rows,wall_s=span,closed_pairs_per_hour=3600/span,slots=os.environ['W61_SLOTS'],groups=groups)
        old.save(folder/'pair.json',pair);arms[arm]=pair
        print(arm,span,[(r['rc'],r['observed'],r['reason']) for r in rows],flush=True)
        if not valid:
            old.save(E/'full.json',dict(status='technical_interruption',arm=arm,arms=arms,production_eligible=False));return 1
        match={c:old.compare(gold/c,folder/c) for c in ('A','B')}
        exact=all(all(z[k] for k in ('trajectory_float32_bitwise','exact_events_and_rewards','exact_requests','event_ids_ordered','exact_swing_references','same_end')) for z in match.values())
        old.save(E/(arm+'-historical-parity.json'),dict(arm=arm,exact=exact,comparison=match))
        if not exact:
            old.save(E/'full.json',dict(status='matched_work_closed',arm=arm,arms=arms,comparison=match,production_eligible=False));return 0
    ratio=arms['v1']['wall_s']/arms['v2']['wall_s'];qual=ratio>=config['minimum_full_pair_speed']
    old.save(E/'full.json',dict(status='closed',arms=arms,source_identical=True,wall_speedup=ratio,production_eligible=qual,
                  input_checkpoint_sha256=config['checkpoint_sha256'],physics_dt_s=.0002,formal_training_used=0,
                  absolute_replay_source=str(gold),v1_parity='v1-historical-parity.json',v2_parity='v2-historical-parity.json'))
    print('matched full',ratio,'qualified',qual,flush=True)
    return 0

if __name__=='__main__':
    if sys.argv[1:] == ['physical']:raise SystemExit(physical())
    config=old.read(PROTOCOL)
    cmd=[sys.executable,str(old.LEASE),'--runtime',str(ROOT),'--job',NAME,'--slots','2','--cores',str(2*config['column_workers']),
         '--ram-gib','4.75','--gpu-mib','1500','--scratch-gib','1.','--',sys.executable,'-u',str(Path(__file__).resolve()),'physical']
    raise SystemExit(subprocess.call(cmd))
