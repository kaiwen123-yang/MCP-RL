"""Reconcile the issued child 004 and execute only 005 through 007."""
from pathlib import Path
from collections import Counter
import json,sys,os
import numpy as np
from .resident import ROOT,DATA,PLAN,POOL,read,put,head,FLAGS
from .ladder import sha
from .storage import check,now
from .step_repair import STABLE
from .field import registered_samples,worker
from .design import PAIRS
from .revisit_measure import observe

WIDE='L5_noiseWide_fresh'
PAIR='630803-63092'
PARENT=STABLE/'artifacts'/WIDE/PAIR
RECOUNT=ROOT.parent/'MCP-RL-p02x-476dc3bcb768/work/p02x'
TAIL='L5T_noiseWide_fresh'
FIRST=ROOT.parent/'MCP-RL-p02x-d8dd077a5008/work/p02x'
PREVIOUS=FIRST/'artifacts/L5F_noiseWide_fresh'/PAIR
CHILD=PREVIOUS/'attempt-004'
def child_ready():
    return (CHILD/'result.json').exists() or CHILD.with_suffix('.error').exists()
CFG=read(PLAN/'tail6-repair.json')
HOLD=['L5R_noiseWide_fresh','L5R_summary_noiseWide']

def ownership():
    check(sha(FIRST/'L5F_noiseWide_fresh.1.exit')==CFG['exit'] and
        read(FIRST/'state.json')['tasks']['L5F_noiseWide_fresh']['state']=='issue','first parent')
    check(sha(CHILD.with_suffix('.issued'))==CFG['child'] and read(PREVIOUS/'prefix.json')['prefix']==read(PARENT/'prefix.json')['prefix'],'child 4')
    check(all((RECOUNT/('HOLD_'+k)).read_text().strip()==CFG['first'] for k in HOLD),'recount handoff')
    check([p.stem for p in PREVIOUS.glob('*.issued')]==['attempt-004'],'unexpected child')
    check(sorted(int(p.stem[-3:]) for p in PARENT.glob('*.issued'))==[0,1,2,3],'source ownership')
    check(sha(PARENT/'prefix.json')==CFG['parent'],'source prefix')
    return dict(ok=True,passed=True,unissued=CFG['unissued'],issued_elsewhere=[0,1,2,3,4],
            prefix=read(PARENT/'prefix.json')['prefix'],physics_steps=0)

def capture():
    ownership()
    check(child_ready(),'active child')
    d=DATA/'artifacts/L5T_capture4';d.mkdir(parents=True,exist_ok=False)
    f=CHILD/'result.json'
    if f.is_file():
        a=read(f);check(a['id']==4 and a['prefix']==read(PARENT/'prefix.json')['prefix'],'wrong 004')
        item=dict(id=4,source=CFG['first'],sha256=sha(f),status=a['reason'],sample_count=a['samples'],
                  experimental_success=a['passed'],executed_elsewhere=True)
    else:
        item=dict(id=4,source=CFG['first'],sha256=sha(CHILD.with_suffix('.error')),status='technical_interruption',
                  experimental_success=False,executed_elsewhere=True)
    put(d/'binding.json',item)
    return dict(ok=True,**item,physics_steps=0)

def interruption():
    p=PARENT/'attempt-003'
    check(sha(p.with_suffix('.issued'))==CFG['issued'] and sha(p.with_suffix('.error'))==CFG['error'] and
          sha(p.with_suffix('.failed'))==CFG['failed'],'changed attempt 003')
    packets=list(zip(sorted(p.glob('material-*.npz')),sorted(p.glob('actuation-*.npz')),strict=True))
    applied=orphan=0
    for i,(m,a) in enumerate(packets):
        with np.load(m) as x,np.load(a) as y:
            ft=x['foot'];act=y['signal']
            t,n=registered_samples(ft,act,i==len(packets)-1)
            check(round(t[0,1]*5000)==31001+applied,'missing tick')
            applied+=len(t);orphan+=n
    check(orphan==1 and sha(m)==CFG['material'] and sha(a)==CFG['actuation'],'unexpected end')
    return dict(ok=True,passed=True,pair=PAIR,id=3,experimental_passed=False,reason='technical_interruption',
             end_s=(31000+applied)/5000,unpaired_terminal_s=float(ft[-1,1]),executed_query_steps=applied,
             unexecuted_tail=orphan,unissued=CFG['unissued'],failure_penalty_mm=32.,new_physics_steps=0,
             cause='last material tick has no actuation; retain raw packet and original failure')

def fill():
    ownership()
    for k in ['L4_inverse','L5_width']:
        check(sha(STABLE/(k+'.json'))==read(STABLE/'state.json')['tasks'][k]['sha256'],'source input')
    parent=read(PARENT/'prefix.json')
    dest=DATA/'artifacts'/TAIL/PAIR;dest.mkdir(parents=True,exist_ok=False)
    worker('noiseWide',PAIR,'fresh',dest,dict(inputs=STABLE,prior_roots=(PARENT,PREVIOUS),source=parent['source'],
         prefix=parent['prefix'],original_sha256=parent['source_sha256'],unissued=CFG['unissued']))
    results=[read(f) for f in sorted(dest.glob('attempt-*/result.json'))]
    ids=sorted(r['id'] for r in results)
    return dict(ok=True,passed=ids==CFG['unissued'],ids=ids,closed=len(ids),issued=len(list(dest.glob('*.issued'))),
      denominator=len(CFG['unissued']),prefix=parent['prefix'],new_prefix_steps=31000,physics_steps=31000+sum(r['samples'] for r in results),
      hits=sum(r['passed'] for r in results),reasons=dict(Counter(r['reason'] for r in results)),reissued=0)

def join():
    ownership()
    prior=read(STABLE/'state.json')['tasks'][WIDE]
    check(prior['state']=='done' and sha(STABLE/(WIDE+'.json'))==prior['sha256'],'original simulation')
    loaded=read(RECOUNT/'L5R_noiseWide_loaded.json');w=loaded['width_m']
    check(sha(RECOUNT/'L5R_noiseWide_loaded.json')==read(RECOUNT/'state.json')['tasks']['L5R_noiseWide_loaded']['sha256'],'loaded')
    rows=[]
    for pair in PAIRS:
        for i in range(8):
            d=DATA/'artifacts'/TAIL if pair==PAIR and i in CFG['unissued'] else STABLE/'artifacts'/WIDE
            p=CHILD if pair==PAIR and i==4 else d/pair/f'attempt-{i:03d}'
            check(read(p.with_suffix('.issued'))['id']==i,'missing or changed ID')
            if pair==PAIR and i==3:
                rows.append(dict(parent=pair,id=i,qualified=False,returned=False,primary_status='technical_interruption',
                                 evidence=interruption(),common_sinkage_mm=None))
            elif p.with_suffix('.error').exists():
                rows.append(dict(parent=pair,id=i,qualified=False,returned=False,primary_status='technical_interruption',
                                 evidence_sha256=sha(p.with_suffix('.error')),common_sinkage_mm=None))
            elif read(p/'result.json').get('unpaired_terminal_rows'):
                r=read(p/'result.json')
                check(not r['passed'],'unpaired end')
                rows.append(dict(parent=pair,id=i,qualified=False,returned=r['returned'],primary_status=r['reason'],
                                 evidence_sha256=sha(p/'result.json'),common_sinkage_mm=None))
            else:rows.append(observe(p,w))
    both=loaded['rows']+rows
    return dict(ok=True,passed=False,scope='0.65 m control only; no substitution for narrow G3',width_m=w,
         fresh_closed=len(rows),denominator=len(both),eligible=sum(r['qualified'] for r in both),
         returned=sum(r['returned'] for r in both),noise_sd_mm=None,noise_estimable=False,
         reasons=dict(Counter(r['primary_status'] for r in both)),fresh=rows,loaded_sha256=sha(RECOUNT/'L5R_noiseWide_loaded.json'),
         new_physics_steps=0)

if __name__=='__main__':
    print(json.dumps({'ownership':ownership,'capture':capture,'fill':fill,'join':join}[sys.argv[1]](),allow_nan=False))
