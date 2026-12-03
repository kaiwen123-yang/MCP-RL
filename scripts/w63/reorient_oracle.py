"""W63 bounded material-state intervention and restricted contact-choice experiment."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'experiments/terrain_memory/w63/reorientation-oracle-v1.json'
STORE=ROOT/'work/w63/jobs'
AUTHORITY='rv3-authority'
NAMES=('quick_reload','protect','wait','detour')


def read(path):
    return json.loads(Path(path).read_bytes())


def jobs(root):
    selected=read(CONFIG)
    def ticket(name,args,deps,scratch):
        return dict(id=name,argv=[sys.executable,'-u','-m','w63.reorient_oracle',*args],
                    lane='restricted-material-value',deps=deps,slots=1,gpu_mib=0,scratch_gib=scratch)
    result=[ticket(AUTHORITY,['authority'],[],.02)]
    for row in selected['parents']:
        name=row['job']
        result.append(ticket(name,['paired',name],[AUTHORITY],3.6))
    return result


def authority():
    """Source-registered actual A runs only; all four classes must have reached a real support commit."""
    from w62.motion.world import save
    reg=read(CONFIG)
    commits=[0]*4
    samples=[];files=[]
    for parent in reg['parents']:
        for arm in ('A0C0','A0C1','A1C0','A1C1'):
            p=STORE/parent['registered_job']/arm/'result.json'
            if not p.is_file():
                files.append(dict(parent=parent['registered_job'],arm=arm,closed=False));continue
            r=read(p)
            assert r['source_prefix_sha256']==parent['native_prefix_sha256']
            files.append(dict(parent=parent['registered_job'],arm=arm,closed=True,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                              reason=r['reason'],real_steps=r['query_steps']))
            for e in r['events']:
                if e['event']=='support_commit':
                    mode=e['option'];commits[mode]+=1
                    if mode not in [x['option'] for x in samples]:
                        samples.append(dict(parent=parent['registered_job'],arm=arm,**e))
    reference=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/development/source-stance/evidence-26fa0cd984d763d2.json'
    orig=read(reference)
    measured=[x for x in orig['matched_pairs'] if x.get('usable') and x.get('case')=='A']
    rec=dict(id=AUTHORITY,registered_parents=len(reg['parents']),original_A_P2_arm_denominator=4*len(reg['parents']),
             closed_A_P2_arms=sum(x['closed'] for x in files),input_cases=files,committed_modes=commits,example_commits=samples,
             matched_pre_drop_evidence=str(reference),matched_pre_drop_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
             matched_A_rows=measured,reference_measurable_cases=orig['pre_drop_authority_cases'],
             released=all(n>0 for n in commits) and 'A' in orig['pre_drop_authority_cases'],
             scope='Published physical actuator and torque evidence establishes some pre-drop discrete authority. Four genuinely different commands on each new parent require own paired execution checks.',
             reused_material_diagnostics='docs/research/20261203-w63-reorientation/material_diagnostic.json',
             physics_steps=0,formal_used=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(STORE/AUTHORITY/'receipt.json',rec)


if __name__=='__main__':
    if sys.argv[1]=='authority':authority()
    elif sys.argv[1]=='paired':
        from w63.reorient_oracle_physics import execute
        execute(sys.argv[2])
