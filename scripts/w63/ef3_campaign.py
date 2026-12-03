"""Same W63 scientific units, explicit E3/F3 physical identities under the original shared D57 pool."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

from w63.ef import jobs as old_jobs
from w63.ef_generation import EPOCH,GENERATION,JOBS_ROOT,ROOT,activate,physical

WORK=JOBS_ROOT.parent
REGISTRATION=ROOT/'experiments/terrain_memory/w63/source-stance-v3/registration.json'
AUTH=WORK/'ef3/dispatch.json'
FORMAL={'train','eval','qualification','pair','final','statistics'}

def read(path):return json.loads(Path(path).read_text())
def digest(path):
    with Path(path).open('rb') as body:return hashlib.file_digest(body,'sha256').hexdigest()
def head():
    return subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
def receipted(p,obj):
    from w63.ef_cost import write
    p.parent.mkdir(parents=True,exist_ok=True);write(p,obj)

def units():
    # The original queue registration remains the single experimental design. Change the physical
    # path, never the case/material/seed order or a scientific denominator.
    return [r for r in old_jobs(ROOT) if r['argv'][5] in FORMAL]

def scientific_dependencies(name):
    if name=='registration-frozen':return 'EF3-registered'
    if name=='E-interface-ready':return 'E3-interface-ready'
    if name=='F-interface-ready':return 'F3-interface-ready'
    return physical(name)

def specs():
    rows=[];parents=units()
    names={r['id'] for r in parents}
    for n,dep in [('EF3-registered',[]),('E3-interface-ready',['EF3-registered']),('F3-interface-ready',['EF3-registered'])]:
        rows.append(dict(id=n,slots=1,lane='registration',deps=dep,scratch_gib=.005,release_gate=True,
                         argv=[sys.executable,'-m','w63.ef3_campaign','gate',n]))
    for row in parents:
        logical=row['id'];name=physical(logical);cmd=row['argv'][5:]
        pre=[scientific_dependencies(d) for d in row['deps']]
        terms=[physical(x) for x in row.get('after_terminal',[]) if x in names]
        r=dict(row,id=name,deps=pre,lane=logical[0],logical_unit=logical,generation=GENERATION,
               argv=[sys.executable,'-u','-m','w63.ef3_campaign','work',name,*cmd])
        if terms:r['after_terminal']=terms
        rows.append(r)
        if cmd[0]!='statistics':
            rows.append(dict(id='video-'+name,lane='video',slots=1,cores=1.3,ram_gib=3.,gpu_mib=1250,
                    scratch_gib=3. if cmd[0] in ('qualification','train','final') else 1.,
                    deps=[name],logical_unit=logical,generation=GENERATION,
                    argv=[sys.executable,'-u','-m','w63.media',name]))
    return rows

def check_authority():
    r=read(REGISTRATION);a=read(AUTH)
    if (a['generation'],a['registration_sha256'],a['source_commit'])!=(GENERATION,digest(REGISTRATION),head()):
        raise ValueError('E3/F3 execution has no dispatch for this exact frozen registration and runtime')
    # A local file alone cannot trigger execution. The launcher checked all H/D57 identities;
    # each detached worker checks the same immutable aggregate digest and protocol release.
    if r.get('generation')!=GENERATION or r.get('phase')!='frozen_pre_training_and_heldout' or digest(r['archive']['path'])!=r['archive']['sha256']:
        raise ValueError('Frozen archive or scientific registration identity differs')
    return r,a

def jobs(root):
    check_authority()
    return specs()

def gate(name):
    r,a=check_authority()
    if name=='EF3-registered':released=r['development']['common_ready']
    else:released=r['development']['lane_ready'][name[0]]
    rec=dict(id=name,generation=GENERATION,released=bool(released),registration_sha256=a['registration_sha256'],
             source_commit=a['source_commit'],physics_steps=0,formal_used=0,
             deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    if name=='EF3-registered' and released:
        # Keep canonical registration and native-development evidence in the ordinary direct-to-GitHub delivery path.
        from w63.ef3_registration import DATA,EVIDENCE_BASENAME
        dest=JOBS_ROOT/name/'registration-evidence'
        dest.mkdir(parents=True,exist_ok=True)
        for file,required in ((REGISTRATION,a['registration_sha256']),(DATA/EVIDENCE_BASENAME,r['development']['source_evidence']['clock_sha256']),
                              (DATA/'lane-causal-observations.json',r['development']['source_evidence']['lane_sha256'])):
            if digest(file)!=required:raise ValueError('Frozen scientific evidence changed: '+str(file))
            shutil.copyfile(file,dest/file.name)
        rec['archived_evidence']=[x.name for x in sorted(dest.iterdir())]
    receipted(JOBS_ROOT/name/'receipt.json',rec)
    # Even an older manager missing the generic release_gate rule cannot release a negative gate.
    return 0 if released else 3

def worker(name,cmd,params):
    r,a=check_authority()
    if os.environ.get('W63_JOB')!=name:raise ValueError('The registered shared scheduler must own this E3/F3 ticket')
    logical=name[0]+'-'+name.split('-',1)[1]
    if physical(logical)!=name or name[0] not in r['development']['lane_ready']:raise ValueError('Invalid physical run identity')
    if not r['development']['common_ready'] or not r['development']['lane_ready'][name[0]]:
        raise ValueError('The registered development path did not release this lane')
    activate()
    os.environ['W63_EF_REGISTRATION_SHA256']=a['registration_sha256']
    from w63.ef import run
    from w63.ef_cost import write
    rec=run(name,cmd,params)
    rec.update(id=name,logical_unit=logical,generation=GENERATION,source_epoch=EPOCH,pid=os.getpid(),source_commit=a['source_commit'],
               registration_sha256=a['registration_sha256'],deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    if cmd in ('train','pair'):
        rec['can_continue_training']=((JOBS_ROOT/name/'checkpoint.pt').is_file() if cmd=='train' else 'theta_after' in rec)
    write(JOBS_ROOT/name/'receipt.json',rec)
    return 0

def audit_counts():
    from collections import Counter
    rows=units();counts=Counter()
    issue_ids=set();design=[]
    for row in rows:
        logical=row['id'];spec=physical(logical)
        if spec in issue_ids:raise ValueError('Duplicate physical ID '+spec)
        issue_ids.add(spec)
        category='-'.join(logical.split('-')[:2]);counts[category]+=1
        design.append([logical,spec,row['argv'][5:],row['slots']])
    # F-final shares a prefix with its single summary. Count summaries independently.
    if len(rows)!=3072 or len(issue_ids)!=3072 or dict(counts)!=dict({'E-train':800,'E-curve':150,'E-greedy':600,'E-stochastic':200,
             'E-qualify':200,'F-pair':480,'F-final':481,'F-autonomous':160,'E-final':1}):
        raise ValueError(str(counts))
    allrows=specs();k={r['id'] for r in allrows}
    if len(k)!=len(allrows) or any(d not in k for r in allrows for d in r.get('deps',[])+r.get('after_terminal',[])):
        raise ValueError('Duplicate ID or missing predecessor in namespaced plan')
    return dict(logical_scientific_units=len(rows)-2,terminal_analyses=2,physical_render_tickets=len(rows)-2,release_tickets=3,
                unique_queue_ids=len(k),mapping_sha256=hashlib.sha256(json.dumps(design,separators=(',',':')).encode()).hexdigest(),
                E=dict(heads=25,paired_batches=800,used_per_batch=256,planned_real_used=204800,greedy_curve=150,greedy_heldout=600,
                       stochastic_development=200,maximum_own_native_qualification=200),
                F=dict(heads=20,planned_signed_pairs=480,planned_real_training_queries=960,primary_heldout=480,autonomous_development=160,
                       factorial_logical=480,additional_factorial=360,visibility_logical=960,unique_visibility=840,
                       additional_visibility=720,reused_shared=120))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('audit','freeze','launch','gate','work'));p.add_argument('arguments',nargs='*');a=p.parse_args()
    if a.action=='gate':return gate(a.arguments[0])
    if a.action=='work':return worker(a.arguments[0],a.arguments[1],a.arguments[2:])
    from w63.ef3_registration import audit,freeze,launch
    fn={'audit':audit,'freeze':freeze,'launch':launch}[a.action]
    fn();return 0
if __name__=='__main__':sys.exit(main())
