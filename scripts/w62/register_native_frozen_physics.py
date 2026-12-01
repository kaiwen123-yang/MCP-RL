"""Pin independent execution acceleration on future eligible frozen legacy and original evaluations."""
import ast
from hashlib import sha256
import fcntl
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from w62.register_m1_sampling import POOL,ROOT,SCIENCE,read,stamp,write

REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations')
BASE=REL/'formal-m1-cache'
SOURCES=('scripts/s1_go2_joint_material.py','src/tm02/s1_contact.py','scripts/s1_w60_cpu_observer.py',
         'scripts/s1_go2_r11_policy.py','scripts/s1_w57_material.py','work/w57-m/material.so')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    code=subprocess.check_output(['git','show',commit+':scripts/w62/native_frozen_physics.py'],cwd=ROOT)
    world=read(ROOT/BASE/'ordered-world-registration.json')['implementation']
    m1=read(ROOT/BASE/'registration.json')['implementation']
    physics=dict(binary=m1['binary'],binary_sha256=m1['binary_sha256'],m1_loader=m1['launcher'],
                 m1_loader_sha256=m1['launcher_sha256'],
                 **{k:world[k] for k in ('ordered_world','ordered_world_sha256','ordered_world_loader','ordered_world_loader_sha256')})
    for key in ('binary','m1_loader','ordered_world','ordered_world_loader'):
        if digest(Path(physics[key]))!=physics[key+'_sha256']:
            raise ValueError('Frozen execution component changed: '+key)
    shared={s:digest(SCIENCE/s) for s in SOURCES}
    routes={}
    for marker in ('w62-e-original-staged-route.json','w62-e-legacy-public-goal.json'):
        route=read(POOL/marker);runtime=Path(route['evaluator_runtime'])
        if {s:digest(runtime/s) for s in SOURCES}!=shared or digest(Path(route['entry']))!=route['entry_sha256']:
            raise ValueError('Frozen evaluator does not match the measured W62 physical sources')
        routes[route['entry']]=dict(runtime=str(runtime),evaluator_commit=route['evaluator'],entry_sha256=route['entry_sha256'],
            final_sha256=digest(runtime/'scripts/w62/learning/final.py'),native_runtime_sha256=digest(runtime/'scripts/s1_go2_r11_runtime.py'))
    delivery=read(ROOT/REL/'formal-gpu-material'/'native-delivery.json')
    gpu_root=Path(delivery['runtime_file']).parent
    gpu=read(gpu_root/'implementation.json')
    if digest(gpu_root/'material_deflate.so')!=delivery['runtime_sha256'] or digest(Path(gpu['gpu_material_writer']))!=gpu['writer_sha256']:
        raise ValueError('Native material archive must match the delivered batched codec and writer')
    archived={k:gpu[k] for k in ('id','gpu_material_writer','writer_sha256','nvcomp_path','nvcomp_version','deflate_components')}
    archived['native_delivery']=str(REL/'formal-gpu-material'/'native-delivery.json')
    foot_patch=subprocess.check_output(['git','show',commit+':scripts/w62/native_foot_recording.patch'],cwd=ROOT)
    loader=subprocess.check_output(['git','show',commit+':scripts/w62/material_recording.py'],cwd=ROOT)
    foot_source=SCIENCE/'scripts/s1_go2_joint_material.py'
    foot=subprocess.check_output(['patch','--silent','--fuzz=0','--output=-',str(foot_source)],input=foot_patch)
    contact_source=subprocess.check_output(['git','show',commit+':scripts/w62/contact_classification.py'],cwd=ROOT)
    def contact_digest(root):
        source=(root/'scripts/s1_go2_r11_runtime.py').read_text()
        function=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='contact_state')
        return sha256(ast.get_source_segment(source,function).encode()).hexdigest()
    original_contact=contact_digest(SCIENCE)
    frozen_worlds=[ROOT.parent/'MCP-RL-w61-learning',*(Path(v['runtime']) for v in routes.values())]
    if any(contact_digest(rt)!=original_contact for rt in frozen_worlds):
        raise ValueError('Frozen contact classification source differs between physical runtimes')
    map_source=subprocess.check_output(['git','show',commit+':scripts/w62/reference_intermediates.py'],cwd=ROOT)
    def reference_digest(root):
        source=(root/'src/tm02/s1_material.py').read_text()
        cls=next(node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name=='ReferenceColumns')
        method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='step')
        return sha256(ast.get_source_segment(source,method).encode()).hexdigest()
    original_reference=reference_digest(SCIENCE)
    if any(reference_digest(rt)!=original_reference for rt in frozen_worlds):
        raise ValueError('Original ReferenceColumns.step differs across measured and selected physical runtimes')
    from json import dumps
    identity='native-frozen-e-'+sha256(code+foot+loader+contact_source+map_source+dumps([routes,physics,archived],sort_keys=True).encode()).hexdigest()[:20]
    folder=ROOT/'work/w62/production'/identity
    impl=dict(id=identity,source_commit=commit,entry=str(folder/'native_frozen_physics.py'),
              entry_sha256=sha256(code).hexdigest(),routes=routes,physics=physics,material_archive=archived,shared_original_sha256=shared)
    impl['reference_intermediates']=dict(source=str(folder/'reference_intermediates.py'),sha256=sha256(map_source).hexdigest(),
        original_function_sha256=original_reference,scope='Only maps, origin and derivative from the five original NumPy statements. Retain one byte-exact successful input per uniform boundary mode per law; each Newton solve, line search and domain check remains native.')
    impl['contact_classification']=dict(source=str(folder/'contact_classification.py'),sha256=sha256(contact_source).hexdigest(),
        original_function_sha256=original_contact,case_identity='Object identity of MjModel, four foot geometries and allowed bodies. Live contacts, contact forces and summation order are read from MuJoCo on every call.')
    impl['foot_recording']=dict(loader=str(folder/'material_recording.py'),loader_sha256=sha256(loader).hexdigest(),source=str(folder/'buffered_joint_material.py'),sha256=sha256(foot).hexdigest(),
        patch_sha256=sha256(foot_patch).hexdigest(),original_sha256=digest(foot_source),dtype='float64',width=48,rows_per_buffer=5000,
        fields='Original foot.npy order. One row at each native before_physics recording; unchanged success, domain-exit and final partial flush boundaries.',
        cells=dict(rate_hz=500,width=13,dtype='float64',keys='Original dict insertion order. Refresh on mapping replacement or width growth.',chunks='Same completed frames plus partial tail. Reuse a contiguous high-water buffer after synchronous ZIP sealing.'),
        host_lifetime='Small ZIPs finish synchronously. For large cell archives the writer seals foot, cells and rates in the source NPZ before releasing this buffer.')
    if not folder.exists():
        with TemporaryDirectory(dir=folder.parent) as scratch:
            stage=Path(scratch)/'bundle';stage.mkdir()
            (stage/'native_frozen_physics.py').write_bytes(code)
            (stage/'buffered_joint_material.py').write_bytes(foot)
            (stage/'material_recording.py').write_bytes(loader)
            (stage/'contact_classification.py').write_bytes(contact_source)
            (stage/'reference_intermediates.py').write_bytes(map_source)
            write(stage/'implementation.json',impl);stage.rename(folder)
    with (POOL/'admission.lock').open() as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        active=POOL/'w62-frozen-e-physics.json'
        already=[j for p in (POOL/'jobs').glob('w62-e-final-*-v032-*.json') if (j:=read(p))['state'] in ('running','waiting')]
        fixed=dict(registered=stamp(),**impl,existing_ticket_names=[j['job'] for j in already],
                   scope='Newly registered earned learned v032 original stages and U1/U2 short/recovered windows. Original prerequisite, checkpoint and evaluation worker count reside in the frozen evaluator.',
                   source_proofs=[str(BASE/'first-credited-batch.json'),str(BASE/'ordered-world-native.json'),
                        'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/w61-e-execution-speed-v2/vector/native.json'])
        fixed['material_recording']=dict(
            scope='Original cells.npy members from JointMaterial.flush above 1 MiB, including native long windows. Iteration prefix, material-final, physical and trajectory writers retain their native formats.',
            finish='Drain the previous interval on finish entry, drain the terminal flush before the native material manifest is built, then join and drain at evaluator exit.',
            measured_on_prior_native_files=dict(attempt='w62-e-final-fixed-b0-s6201-continuous-v2-v000-b-e600-nominal',
                material_npz_including_final=601,material_disk_bytes=6107213090,physical_npz=20,physical_disk_bytes=1197938476,
                trajectory_disk_bytes=289758603,example='material-0461.npz',example_cells_npy_bytes=50856128),
            writer_evidence=str(REL/'formal-gpu-material'/'first-batched-archive.json'))
        if active.exists() and read(active)['id']==identity:fixed=read(active)
        write(active,fixed)
        destination=ROOT/REL/'native-frozen-physics'/'registration.json'
        destination.parent.mkdir(parents=True,exist_ok=True)
        write(destination,fixed)
    print(fixed['registered'],identity,'previous active tickets',len(fixed['existing_ticket_names']),flush=True)

if __name__=='__main__':
    main()
