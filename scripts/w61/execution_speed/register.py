"""Freeze and admit the second runtime only on genuinely faster and scientifically identical work."""
import hashlib,json,os,shutil,time
from pathlib import Path
from column_build import ROOT,HERE,W,digest
E=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/w61-e-execution-speed-v2'
POOL=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool'
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.pending')
    t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def freeze():
    cfg=read(ROOT/'experiments/terrain_memory/w61/learning/execution-speed-v2.json')
    build=read(W/'build/identity.json')
    if build!=cfg['v2_build'] or digest(build['binary'])!=build['sha256'] or digest(HERE/'physics.py')!=build['physics_sha256']:
        raise ValueError('Candidate implementation differs from the complete evaluated build')
    reference=cfg['v1_runtime']
    original=Path(reference['driver'])
    if digest(original)!=reference['driver_sha256']:raise ValueError('Existing registered launcher changed')
    driver=original.read_text()
    driver=driver.replace("name='W61 exact CPU packet reuse'","name='W61 exact parallel columns and shared support inversion'")
    driver=driver.replace("registered_build=str(source),base_collector_sha256=", "registered_build=str(source),physics_sha256=build['physics_sha256'],base_collector_sha256=")
    driver=driver.replace("binary_sha256=build['sha256']))","binary_sha256=build['sha256'],physics_sha256=build['physics_sha256']))")
    selected={'driver.py':driver.encode(),'entry.py':(HERE/'entry.py').read_bytes(),'physics.py':(HERE/'physics.py').read_bytes(),
              'exact-material-v2.so':Path(build['binary']).read_bytes()}
    digest_set={name:hashlib.sha256(blob).hexdigest() for name,blob in selected.items()}
    tag=hashlib.sha256(json.dumps(digest_set,sort_keys=True).encode()).hexdigest()[:16]
    target=W/('runtime-'+tag);target.mkdir(exist_ok=True)
    for name,blob in selected.items():
        p=target/name
        if p.exists() and digest(p)!=digest_set[name]:raise ValueError('Existing immutable CPU runtime differs')
        if not p.exists():p.write_bytes(blob)
    frozen=dict(build,binary=str(target/'exact-material-v2.so'),original_build=str(W/'build/identity.json'))
    save(target/'build.json',frozen)
    return dict(root=str(ROOT),name='exact-physics-v2-'+tag,driver=str(target/'driver.py'),driver_sha256=digest_set['driver.py'],
        entry_sha256=digest_set['entry.py'],physics_sha256=digest_set['physics.py'],build=str(target/'build.json'),binary=frozen['binary'],
        binary_sha256=build['sha256'],base_collector_sha256=reference['base_collector_sha256'],max_column_workers=3)

def production():
    pair=read(E/'full.json')
    if not pair.get('production_eligible'):return
    runtime=freeze();native=read(E/'native.json') if (E/'native.json').exists() else {}
    marker=POOL/'e-physics-execution-v2.json'
    previous=read(marker) if marker.exists() else {}
    if previous and previous['runtime']!=runtime:raise ValueError('Previous second-generation registration has a different content identity')
    selection=dict(training_enabled=True,curve_enabled=True,native_enabled=bool(native.get('production_eligible')),
       registered_unix=previous.get('registered_unix',time.time()),runtime=runtime,full_pair_speed=pair['wall_speedup'],
       native_speed=native.get('wall_speedup'),pair_proof=str(E/'full.json'),native_proof=str(E/'native.json') if native else None,
       admission='Select only at new job registration. Existing pairs retain their backend. A frozen head keeps its original mode. Additional solver workers follow real cgroup CPU headroom inside each physical group.')
    save(marker,selection);save(E/'production.json',selection)
    print('registered',runtime['name'],selection['native_enabled'],flush=True)

def watch():
    while not (E/'full.json').is_file():time.sleep(4)
    if not read(E/'full.json').get('production_eligible'):return
    production()
    while not (E/'native.json').is_file():time.sleep(5)
    production()
if __name__=='__main__':watch()
