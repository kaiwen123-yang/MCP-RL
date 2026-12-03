"""Representative E30 profile on the native D2 queue controller and its original full 5 kHz output."""
from pathlib import Path
import json,os,sys,time
from w63 import cd_qualify as native
from w63 import reorient_perf_profile as prof

ROOT=Path(__file__).resolve().parents[2]
BASELINE='perf-reorient-e30-queue-nominal-a-profile'
def jobs(root):
    return [dict(id=BASELINE,slots=1,cores=1,ram_gib=3,scratch_gib=3.,lane='perf',deps=[],
                 argv=[sys.executable,'-u','-m','w63.reorient_perf','baseline'])]

def original(job,backend,extra):
    inputs=['scripts/w63/'+n+'.py' for n in ['reorient_perf','reorient_perf_profile','reorient_perf_backend','cd_control',*extra]]
    read=native.read
    def with_sources(path):
        r=read(path)
        if Path(path).name=='execution-contract.json' and 'w57_execution_sources' in r:
            r['w57_execution_sources']={**r['w57_execution_sources'],**{f:native.sha(ROOT/f) for f in inputs}}
        return r
    native.read=with_sources
    native.BACKEND=backend
    native.job_id=lambda method,dist,case,level:job
    out=ROOT/'work/w63/jobs'/job
    out.mkdir(parents=True,exist_ok=True)
    prof.setup(out);start=time.perf_counter();cpu=time.process_time()
    native.run('queue','nominal','A','E30')
    r=read(out/'receipt.json')
    elapsed=time.perf_counter()-start
    if r.get('physical_s',0)>0:
        r['measured_profile']=prof.finish(r['physical_s'],elapsed,time.process_time()-cpu)
    r.update(profile_role='new frozen representative 30s qualification',formal_learning_used=0,source_commit=os.environ['W63_SOURCE_COMMIT'])
    native.save(out/'receipt.json',r)

if __name__=='__main__':
    original(BASELINE,'scripts/w63/reorient_perf_backend.py',[])
