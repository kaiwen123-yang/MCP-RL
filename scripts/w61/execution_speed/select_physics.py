"""Retain the fastest independently qualified implementation per real training or frozen job."""
import hashlib,json,os,time
from pathlib import Path
from column_build import ROOT,HERE,W,digest
from register import E,POOL,read,save,freeze

def vector_freeze(v1):
    d=W/'vector';meta=read(d/'identity.json')
    if digest(d/'physics.py')!=meta['physics_sha256'] or digest(meta['binary'])!=meta['sha256']:
        raise ValueError('Vector build or captured science hook changed')
    base=Path(v1['driver'])
    if digest(base)!=v1['driver_sha256']:raise ValueError('Invalid base driver identity')
    source=base.read_text().replace("name='W61 exact CPU packet reuse'","name='W61 exact vectorized world and support'")
    source=source.replace("registered_build=str(source),base_collector_sha256=", "registered_build=str(source),physics_sha256=build['physics_sha256'],base_collector_sha256=")
    source=source.replace("binary_sha256=build['sha256']))","binary_sha256=build['sha256'],physics_sha256=build['physics_sha256']))")
    source=source.replace("+'+CPU-exact-'+build['sha256'][:12]","+'+CPU-exact-'+build['sha256'][:12]+'-world-'+build['physics_sha256'][:12]")
    pieces={'entry.py':(d/'entry.py').read_bytes(),'driver.py':source.encode(),'physics.py':(d/'physics.py').read_bytes(),'exact-vector.so':Path(meta['binary']).read_bytes()}
    h={n:hashlib.sha256(v).hexdigest() for n,v in pieces.items()};tag=hashlib.sha256(json.dumps(h,sort_keys=True).encode()).hexdigest()[:16]
    folder=W/('runtime-'+tag);folder.mkdir(exist_ok=True)
    for n,v in pieces.items():
        f=folder/n
        if f.exists() and digest(f)!=h[n]:raise ValueError('Registered content mismatch')
        if not f.exists():f.write_bytes(v)
    frozen=dict(meta,binary=str(folder/'exact-vector.so'),original_build=str(d/'identity.json'))
    save(folder/'build.json',frozen)
    return dict(root=str(ROOT),name='exact-vector-'+tag,driver=str(folder/'driver.py'),driver_sha256=h['driver.py'],
        entry_sha256=h['entry.py'],physics_sha256=h['physics.py'],build=str(folder/'build.json'),binary=frozen['binary'],
        binary_sha256=meta['sha256'],base_collector_sha256=v1['base_collector_sha256'],max_column_workers=1)

def select():
    vp=read(E/'vector/full.json') if (E/'vector/full.json').exists() else {}
    mp=read(E/'full.json') if (E/'full.json').exists() else {}
    vn=read(E/'vector/native.json') if (E/'vector/native.json').exists() else {}
    mn=read(E/'native.json') if (E/'native.json').exists() else {}
    v1=read(POOL/'e-cpu-execution.json')['runtime']
    record={}
    for role,tests in [('training',(mp,vp)),('curve',(mp,vp)),('native',(mn,vn))]:
        modes=[(1.,'v1',v1)]
        for name,test in zip(('parallel','vector'),tests):
            if test.get('production_eligible'):
                ratio=test['wall_speedup']
                if role!='native' and name=='vector' and test.get('incumbent')=='v2':ratio*=mp['wall_speedup']
                modes.append((ratio,name,vector_freeze(v1) if name=='vector' else freeze()))
        ratio,name,runtime=max(modes,key=lambda x:x[0]);record[role]=dict(name=name,speed_vs_v1=ratio,runtime=runtime)
    out=POOL/'e-physics-execution-v2.json'
    if any(v['name']!='v1' for v in record.values()):
        previous=read(out) if out.exists() else {}
        train=record['training']
        index=dict(runtime=train['runtime'],role_runtimes={k:v['runtime'] for k,v in record.items()},
            registered_unix=previous.get('registered_unix',time.time()),selected_physics=record,full_pair_speed=train['speed_vs_v1'],
            native_speed=record['native']['speed_vs_v1'],training_enabled=train['name']!='v1',
            curve_enabled=record['curve']['name']!='v1',native_enabled=record['native']['name']!='v1')
        save(out,index)
    summary=dict(selections=record,observed_unix=time.time(),parallel_train=mp.get('production_eligible'),
        parallel_native=mn.get('production_eligible'),vector_train=vp.get('production_eligible'),vector_native=vn.get('production_eligible'))
    save(E/'selected-physics.json',summary);print({r:(v['name'],v['speed_vs_v1']) for r,v in record.items()},flush=True)

def watch():
    previous=None
    while True:
        files=[E/'full.json',E/'native.json',E/'vector/full.json',E/'vector/native.json']
        key=tuple(p.is_file() for p in files)
        if key!=previous and key[0]:select();previous=key
        if key[0] and key[1] and key[2] and (not read(files[2]).get('production_eligible') or key[3]):return
        time.sleep(5)
if __name__=='__main__':watch()
