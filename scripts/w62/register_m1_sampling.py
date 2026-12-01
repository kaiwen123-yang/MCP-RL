"""Bind the published exact observer to newly registered formal E physical batches."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from w61.lease import POOL,stamp,write

ROOT=Path(__file__).resolve().parents[2]
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
DEST=ROOT/REL/'operations/formal-m1-cache'
SCIENCE=ROOT.parent/'MCP-RL-w62-learning/work/w62/snapshots/93c793039076'
CONTROL=ROOT.parent/'MCP-RL-w62-control'
SOURCE=ROOT/'scripts/w62/m1_execution.py'
ROLLOUT=POOL/'w62-production-execution.json'


def read(p):
    return json.loads(p.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    selected=read(POOL/'e-cpu-execution.json')['runtime']
    source_path=Path(selected['binary'])
    binary=source_path.read_bytes()
    evidence=read(CONTROL/REL/'control/performance/M1-recorded-cpu.json')
    if digest(binary)!=selected['binary_sha256'] or digest(binary)!=evidence['implementations']['W61']:
        raise ValueError('Published exact M1 identity does not match the selected native file')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    launcher=subprocess.check_output(['git','show',commit+':scripts/w62/m1_execution.py'],cwd=ROOT)
    impl_id='w62-m1-exact-'+digest(binary)[:12]+'-'+digest(launcher)[:12]
    bundle=ROOT/'work/w62/production'/impl_id
    bundle.mkdir(parents=True,exist_ok=True)
    tool=bundle/'m1_execution.py'; lib=bundle/'exact-material.so'
    if not tool.exists():tool.write_bytes(launcher);tool.chmod(0o755)
    if not lib.exists():lib.write_bytes(binary);lib.chmod(0o755)
    implementation=dict(id=impl_id,launcher=str(tool),launcher_sha256=digest(launcher),
        binary=str(lib),binary_sha256=digest(binary),source_commit=commit,source_build=selected['build'],
        original_registered_binary=str(source_path))
    if not (bundle/'implementation.json').exists():write(bundle/'implementation.json',implementation)
    write(bundle/'native-build.json',read(Path(selected['build'])))
    with (POOL/'admission.lock').open('r') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if ROLLOUT.is_file():
            registration=read(ROLLOUT)
        else:
            jobs=[read(p) for p in (POOL/'jobs').glob('w62-e-streams-*.json')]
            first={}
            running=[];waiting=[]
            for j in jobs:
                m,seed,v=j['command'][-3:]
                key=m.lower()+'-s'+seed
                first[key]=max(first.get(key,0),int(v)+1)
                if j['state']=='running':
                    running.append({k:j.get(k) for k in ('job','pid','owner_pid','slots','started')})
                elif j['state']=='waiting':waiting.append(j['job'])
            registration=dict(activated=stamp(),scope='New paired W62 E training collections and the registered response of their own collected version.',
                runtime=str(SCIENCE),first_new_training_version=first,implementation=implementation,
                already_running_at_registration=running,already_queued_at_registration=sorted(waiting),
                sample_budget_per_pair=256,atomic_slots=2,formal_weights_or_rng_migration=False,
                earlier_material_evidence=(REL/'control/performance/M1-recorded-cpu.json').as_posix(),
                selection='Exact FP64 within-packet reuse in the original mixed-boundary solver; each new native collector records the first actual cache hit.',
                new_comparison_runs=0,new_test_jobs=0)
            write(ROLLOUT,registration)
        write(DEST/'registration.json',registration)
    print(registration['activated'],registration['implementation']['id'],registration['first_new_training_version'],flush=True)


if __name__=='__main__':main()
