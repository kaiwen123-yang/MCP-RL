"""Build a separate memoized M1 ABI; preserve every original shared library."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
OLD=Path('/root/autodl-tmp/MCP-RL-w61-learning/work/w61/learning/cpu-exact-v1/build')
OUT=ROOT/'work/w62/control-performance/m1-build'
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    OUT.mkdir(exist_ok=True,parents=True)
    source=OLD/'s1_w55_c_column.cu'
    (OUT/source.name).write_bytes(source.read_bytes())
    x=(OLD/'s1_w60_columns.cc').read_text()
    x=x.replace('#include "exact_packet.hh"','#include "persistent_mixed.hh"')
    for name,first in [('w60_step','    for(int i=0;i<n;i++){'),('w60_packet','    for(int k=0;k<ticks;k++){')]:
        start=x.index('extern "C" int '+name+'(');at=x.index(first,start)
        x=x[:at]+'    w62_memo::Scope scope(*m);\n'+x[at:]
    (OUT/'s1_w60_columns.cc').write_text(x)
    v=(OLD/'s1_w57_material_columns.cc').read_text()
    if v.count('w61_exact::Scope scope;')!=1:raise ValueError('Unexpected frozen ABI')
    (OUT/'s1_w57_material_columns.cc').write_text(v.replace('w61_exact::Scope scope;','w62_memo::Scope scope(*model);'))
    cmd=['g++','-O3','-std=c++17','-fPIC','-shared','-I'+str(HERE),str(OUT/'s1_w57_material_columns.cc'),'-o',str(OUT/'persistent.so')]
    subprocess.run(cmd,check=True)
    sources=[source,OLD/'s1_w60_columns.cc',OLD/'s1_w57_material_columns.cc',HERE/'persistent_mixed.hh',Path(__file__)]
    d=dict(schema='w62_persistent_exact_mixed_v1',command=cmd,compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
        binary=str(OUT/'persistent.so'),sha256=sha(OUT/'persistent.so'),frozen_source_sha256={str(p):sha(p) for p in sources},
        W61_reference_build=json.loads((OLD/'identity.json').read_text()),
        arithmetic='Frozen original_mixed; cache only for exact FP64 bytes and complete immutable model in a native call. Same column ordering, force reductions, Newton and observation corrections.',
        active_training_activated=False)
    (OUT/'identity.json').write_text(json.dumps(d,indent=2)+'\n');return d
if __name__=='__main__':print(build()['sha256'])
