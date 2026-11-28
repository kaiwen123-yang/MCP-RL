"""Build the single-region column-history candidate without altering an active binary."""
import json,subprocess
from column_build import ROOT,HERE,W,OLD,digest
ZONE=W/'history';BUILD=ZONE/'build'
def main():
    BUILD.mkdir(exist_ok=True,parents=True)
    for f in ('s1_w55_c_column.cu','s1_w60_columns.cc'):
        s=(OLD/f).read_text()
        if f.endswith('.cc'):s=s.replace('extern "C" int w60_step(', 'static int original_step(')
        (BUILD/f).write_text(s)
    name='s1_w57_material_columns.cc';old=(OLD/name).read_text()
    anchor='        if (k==ticks-1) {'
    if old.count(anchor)!=1:raise ValueError('Changed final-tick correction boundary')
    (BUILD/'ordered_correction.inc').write_text(old[old.index(anchor):])
    (BUILD/name).write_text(old.replace('extern "C" int w57_packet(','static int original_packet(')+'\n#include "history_packet.hh"\n')
    lib=BUILD/'exact-history.so'
    cmd=['g++','-O3','-std=c++17','-fPIC','-fopenmp','-shared','-I'+str(HERE),'-I'+str(ROOT/'scripts/w61/cpu_sampling'),'-I'+str(BUILD),str(BUILD/name),'-o',str(lib)]
    subprocess.run(cmd,check=True)
    # Freeze the Python path separately so the outstanding first experiment retains its code.
    for f in ('entry.py','physics.py'):(ZONE/f).write_bytes((HERE/f).read_bytes())
    source=(HERE/'grouped_world.py').read_text()
    hook=(ZONE/'physics.py').read_text()
    hook=hook.replace('    ReferenceColumns.step=reference_step','    ReferenceColumns.step=grouped_step')
    (ZONE/'physics.py').write_text(hook+'\n'+source)
    (ZONE/'build/identity.json').write_text(json.dumps(dict(binary=str(lib),sha256=digest(lib),command=cmd,physics_sha256=digest(ZONE/'physics.py'),
        entry_sha256=digest(ZONE/'entry.py'),column_workers=3,source_files={str(p.relative_to(ROOT)):digest(p) for p in (HERE/'history_packet.hh',HERE/'grouped_world.py',HERE/'physics.py',HERE/'entry.py',HERE/'history_build.py',OLD/'s1_w57_material_columns.cc',OLD/'s1_w60_columns.cc',OLD/'s1_w55_c_column.cu')}),indent=2)+'\n')
    print(digest(lib),flush=True)
if __name__=='__main__':main()
