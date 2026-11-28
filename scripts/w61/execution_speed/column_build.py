"""Build the threaded W61 column ABI against the exact, already published v1 inputs."""
import json,subprocess,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2];W=ROOT/'work/w61/learning/execution-speed-v2';OUT=W/'build'
OLD=ROOT/'work/w61/learning/cpu-exact-v1/build'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    name='s1_w60_columns.cc'
    cols=(OLD/name).read_text()
    for k in ('w60_step','w60_packet'):
        original='extern "C" int '+k+'('
        if cols.count(original)!=1:raise ValueError(k)
        cols=cols.replace(original,'static int serial_'+k+'(')
    (OUT/name).write_text(cols+'\n#include "parallel.hh"\n')
    for f in ('s1_w55_c_column.cu','s1_w57_material_columns.cc'):(OUT/f).write_bytes((OLD/f).read_bytes())
    lib=OUT/'exact-material-v2.so'
    cmd=['g++','-O3','-std=c++17','-fPIC','-fopenmp','-shared','-I'+str(HERE),'-I'+str(ROOT/'scripts/w61/cpu_sampling'),str(OUT/'s1_w57_material_columns.cc'),'-o',str(lib)]
    subprocess.run(cmd,check=True)
    obj=dict(binary=str(lib),sha256=digest(lib),command=cmd,original_binary_sha256=digest(OLD/'exact-material.so'),
             sources={str(p.relative_to(ROOT)):digest(p) for p in (HERE/'parallel.hh',Path(__file__),ROOT/'scripts/w61/cpu_sampling/exact_packet.hh',*(OLD/f for f in ('s1_w55_c_column.cu','s1_w60_columns.cc','s1_w57_material_columns.cc')))})
    (OUT/'identity.json').write_text(json.dumps(obj,indent=2)+'\n');print(obj['sha256'])
if __name__=='__main__':run()
