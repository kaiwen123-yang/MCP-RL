"""Qualify the vector implementation on the same original E30 and its recorded v1 arrays."""
import os,sys,time,subprocess,importlib.util
from pathlib import Path
import native
from column_build import ROOT,W,HERE
from register import E,save,read
ID='w61-e-vector-physics-native-a-e30';OUT=E/'vector';WORK=W/'vector-run'
def bind():
    descriptor=importlib.util.spec_from_file_location('w61_vector_entry',W/'vector/entry.py')
    mod=importlib.util.module_from_spec(descriptor);descriptor.loader.exec_module(mod)
    # Module loading occurs before the original evaluator constructs its true and observed materials.
    physics=importlib.util.spec_from_file_location('physics',W/'vector/physics.py')
    hook=importlib.util.module_from_spec(physics);physics.loader.exec_module(hook);sys.modules['physics']=hook
    native.entry=mod;native.HERE=W/'vector';native.W=WORK;native.OUT=OUT;native.ID=ID;native.IMPLEMENTATION='W61 exact vectorized world and support'
    (WORK/'build').mkdir(parents=True,exist_ok=True)
    d=WORK/'build/identity.json'
    if not d.exists():d.symlink_to((W/'vector/identity.json').resolve())
def watch():
    while not (OUT/'full.json').exists():time.sleep(4)
    if not read(OUT/'full.json').get('production_eligible'):return
    env=dict(os.environ,W61_EXACT_ROOT=str(ROOT),W61_EXACT_BUILD=str(W/'vector/identity.json'),W61_COLUMN_WORKERS='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    cmd=[sys.executable,str(native.LEASE),'--runtime',str(ROOT),'--job',ID,'--slots','1','--cores','1',
         '--ram-gib','3','--gpu-mib','800','--scratch-gib','1.5','--',sys.executable,'-u',str(Path(__file__).resolve()),'physical']
    subprocess.run(cmd,check=True,env=env);bind();native.grade()
if __name__=='__main__':
    if sys.argv[1:]==['physical']:bind();native.physical()
    else:watch()
