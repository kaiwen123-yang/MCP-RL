"""Run the original collector with a separately identified, measured performance runtime."""
import ctypes as ct
import hashlib,json,os,runpy,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('W61_EXACT_ROOT',str(HERE.parents[2]))).resolve()
SCIENCE=ROOT/'scripts/w61/learning'
FIXED=ROOT/'work/w61/learning/execution-speed-v2'
SOURCE=SCIENCE/'collect.py'
sys.path[:0]=[str(HERE),str(SCIENCE),str(ROOT/'scripts'),str(ROOT/'src')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def install(runtime):
    from s1_go2_r11_policy import PolicyMaterial
    from s1_w60_cpu_observer import CPUColumns
    import physics
    info_path=Path(runtime.get('registered_build',os.environ.get('W61_EXACT_BUILD',str(FIXED/'build/identity.json'))))
    build=json.loads(info_path.read_bytes())
    hooks=sha(HERE/'physics.py')
    if hooks!=build['physics_sha256']:raise ValueError('Unregistered world-column implementation')
    workers=int(os.environ.get('W61_COLUMN_WORKERS',build.get('column_workers',1)))
    if not 1<=workers<=min(3,len(os.sched_getaffinity(0))):raise ValueError('Column team outside granted CPU group')
    lib=ct.CDLL(runtime['binary'])
    lib.w61_column_workers.argtypes=[ct.c_int];lib.w61_column_workers(workers)
    base_init=CPUColumns.__init__;base_attach=PolicyMaterial.attach
    def init(self,*args,**kwargs):
        base_init(self,*args,**kwargs)
        for name in ('w60_step','w60_recovery','w60_packet'):
            f=getattr(lib,name);old=getattr(self.lib,name);f.argtypes=old.argtypes;f.restype=old.restype
        self.lib=lib
    def attach(self,*args,**kwargs):
        v=base_attach(self,*args,**kwargs)
        lib.w57_packet.argtypes=self.observer.native.w57_packet.argtypes;lib.w57_packet.restype=self.observer.native.w57_packet.restype
        self.observer.native=lib
        binding=dict(runtime,physics_sha256=hooks,column_workers=workers,cpu_allocation=sorted(os.sched_getaffinity(0)))
        (self.out/'cpu-implementation.json').write_text(json.dumps(binding,indent=2)+'\n')
        return v
    CPUColumns.__init__=init;PolicyMaterial.attach=attach
    physics.install()
def main():
    p=Path(os.environ.get('W61_EXACT_BUILD',str(FIXED/'build/identity.json')))
    m=json.loads(p.read_bytes())
    if sha(m['binary'])!=m['sha256']:raise ValueError('Material image mismatch')
    install(dict(name='W61 exact parallel columns and shared support inversion',binary=m['binary'],sha256=m['sha256'],
                 registered_build=str(p),source_wrapper_sha256=sha(__file__),base_collector_sha256=sha(SOURCE)))
    sys.argv[0]=str(SOURCE);runpy.run_path(str(SOURCE),run_name='__main__')
if __name__=='__main__':main()
