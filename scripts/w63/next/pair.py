"""Run the eligible pair within a single atomic two-slot D57 lease."""
import os, subprocess, sys, json
from pathlib import Path
from w63.next.registry import read,sha,ROOT,OUT,CFG,write,now
from concurrent.futures import ThreadPoolExecutor

def branch(case,cpus,dist):
    job='next-b2-bias-'+dist+'-'+case.lower()+'-e30'
    folder=ROOT/'work/w63/jobs'/job
    folder.mkdir(parents=True, exist_ok=True)
    cmd=['taskset','-c',','.join(map(str,cpus)),sys.executable,'-B','-u','-m','w63.next.execution_run',dist,case]
    with (folder/'worker.log').open('x') as log:
        code=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT)
    receipt=folder/'receipt.json'
    row=dict(job=job,wall_end=now(),exit_code=code,receipt=receipt.exists())
    if receipt.exists():
        r=read(receipt)
        row.update({k:r[k] for k in ('stage_status','passed','reason','physics_steps','physical_s','source_commit')})
    write(folder/'worker-exit.json',row)
    print(json.dumps(row),flush=True)
    return row

def run_case(item):
    case,cpus=item
    r=branch(case,cpus,'delay-bias')
    if case=='A' and r.get('passed') and r['exit_code']==0:
        branch(case,cpus,'combined')

def main():
    groups=json.loads(os.environ['W61_PAIR_CPUS'])
    contract=read(OUT/'r6-registration.json')
    assert len(groups)==2 and contract['B2']['gate_sha256']==sha(OUT/'r2-gate.json')
    assert contract['configuration_sha256']==sha(CFG/'next-evidence-v2.json')
    assert {r['id'] for r in contract['B2']['conditional']}=={'next-b2-bias-'+x+'-e30' for x in ['delay-bias-a','delay-bias-b','combined-a']}
    root=ROOT/'work/w63'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'pair-issued.json').open('x') as f:
        json.dump(dict(source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          time=now(),groups=groups,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,
          registration=sha(OUT/'r6-registration.json'),eligible=['delay-bias-A','delay-bias-B'],conditional=['combined-A']),f)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(run_case,zip('AB',groups)))
if __name__=='__main__':main()
