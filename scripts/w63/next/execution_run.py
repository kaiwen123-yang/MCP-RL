"""Issue one newly eligible W63 B2 E30 in its own tree. This module never schedules itself."""
from pathlib import Path
import argparse, json, subprocess, sys
from w63 import cd_qualify as native

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation-next'
REG=ROOT/'experiments/terrain_memory/w63/reorientation/next-evidence-v2.json'
BACKEND='scripts/w63/next/execution_limited.py'
EXTRA=['scripts/w63/cd_control.py','scripts/w63/next/execution_bias.py','scripts/w63/next/execution_run.py',BACKEND]
def name(dist,case):
    return f'next-b2-bias-{dist}-{case.lower()}-e30'

def run(dist,case):
    gate=OUT/'r2-gate.json'
    g=native.read(gate);reg=native.read(REG)
    if reg['schema']!=g['protocol'] or reg['budget_caps_not_quotas']['B2_D_E30']!=12:
        raise ValueError('Incorrect B2 registration')
    if 'delay-bias-'+case not in g['eligible_first_pair']:
        raise ValueError('Independent same-input gate not passed')
    for f,h in g['controller_hashes'].items():
        if native.sha(HERE/f)!=h:raise ValueError('Candidate differs from assessed implementation')
    if (ROOT/'work/w63').resolve()!=ROOT/'work/w63':
        raise ValueError('The historical w63 tree must not receive new jobs')
    if dist=='combined':
        if case!='A':raise ValueError('Original load-B predecessor failed')
        source=native.read(native.JOBS/name('delay-bias',case)/'receipt.json')
        rpt=g['independent_delay_only_carrier'][case][dist]
        if not source['passed'] or source['r2_gate_sha256']!=native.sha(gate) or min(
            rpt['issued_slack_rad'],rpt['applied_slack_rad'],rpt['unclipped_PD_slack_Nm'])<0:
            raise ValueError('Combined-A requires its same-version delay-bias E30 and input checks')
    source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sys.path.insert(0,str(HERE))  # Original R11 runtime imports a backend by its file stem.
    read=native.read
    def with_sources(path):
        doc=read(path)
        if Path(path).name=='execution-contract.json' and 'w57_execution_sources' in doc:
            doc['w57_execution_sources'].update({f:native.sha(ROOT/f) for f in EXTRA})
        return doc
    native.read=with_sources
    native.BACKEND=BACKEND
    native.job_id=lambda method,dist,case,level:name(dist,case)
    out=native.JOBS/name(dist,case);out.mkdir(parents=True,exist_ok=True)
    identity=dict(job=out.name,source_commit=source_sha,stage='B2',disturbance=dist,case=case,
        r2_gate_sha256=native.sha(gate),registration_sha256=native.sha(REG),controller=g['candidate'],
        stage_limit_s=30,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    with (out/'dispatch.json').open('x') as f:json.dump(identity,f,indent=2)
    print(json.dumps(identity),flush=True)
    native.run('bias-port-v2',dist,case,'E30')
    p=out/'receipt.json'
    result=read(p)
    result.update(source_commit=source_sha,r2_gate_sha256=identity['r2_gate_sha256'],
        limited_candidate=g['candidate'],training_updates=0,formal_training=False,hardware=False)
    native.save(p,result)
    print(json.dumps({k:result[k] for k in ('job','passed','stage_status','reason','physics_steps','physical_s')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('disturbance',choices=['delay-bias','combined'])
    p.add_argument('case',choices=['A','B'])
    a=p.parse_args()
    run(a.disturbance,a.case)
