"""Surgical follow-up for two sealed P02 failures and four unissued descendants."""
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
PRIOR=ROOT.parent/'MCP-RL-p02x-56b10016f8de/work/w63/jobs/p02x-bothmirror-e30'
TAIL='L5F_noiseWide_fresh'
CFG=read(PLAN/'focus6-repair.json')
HOLD=['L5R_noiseWide_fresh','L5R_summary_noiseWide']

def refused():
    check(sha(PRIOR/'receipt.json')==CFG['prior_receipt'],'rejection receipt')
    r=read(PRIOR/'receipt.json')
    check(r['stage_status']=='technical_interruption' and sha(r['native_result'])==r['native_sha256']
          and sha(PRIOR/'execution-contract.json')==r['contract_sha256'],'old native source')
    return PRIOR

def witness():
    from .port import inward_torque
    import mujoco
    d=Path(read(refused()/'receipt.json')['raw'])
    m=mujoco.MjModel.from_binary_path(str(d/'model.mjb'))
    f=d/'w55-f/rejected-bias-command.npz'
    check(sha(f)==CFG['rejection'],'rejected command')
    with np.load(f) as a:
        u,b,box=a['issued'],a['bias_estimate'],a['input_box'];t=float(a['time_s'])
    j=int(np.argmax(u-box[:,1]));excess=u[j]-box[j,1]
    with np.load(sorted((d/'w55-f').glob('control-*.npz'))[-1]) as a:
        q,v=a['q_joint'][-1],a['v_joint'][-1]
        lo,hi=inward_torque(q,v,box,m.actuator_forcerange,b)
        converted=q+(hi+5*v)/60.-b
        check(abs(t-a['time'][-1])<1.e-8 and m.actuator(j).name=='RR_calf' and
              excess==np.spacing(abs(box[j,1])) and np.all(converted<=box[:,1]),'rejection not reproduced')
        return dict(ok=True,passed=True,at_s=t,actuator=m.actuator(j).name,index=j,
            input_upper_rad=box[j,1],requested_rad=u[j],excess_rad=excess,
            old_torque_upper_Nm=a['torque_upper'][-1,j],proposed_upper_Nm=hi[j],original_sha256=sha(f),
            new_physics_steps=0,original_passed=False)

def at_rejection(candidate):
    w=witness();j=w['index'];d=Path(candidate['raw'])/'w55-f'
    old=Path(read(refused()/'receipt.json')['raw'])/'w55-f/rejected-bias-command.npz'
    with np.load(old) as a:box=a['input_box']
    count=0;bad=0;matched=[]
    for f in sorted(d.glob('w63-port-*.npz')):
        with np.load(f) as a:
            u=a['issued'];count+=len(u)
            bad+=int(np.any((u<box[:,0])|(u>box[:,1]),axis=1).sum())
            ix=np.flatnonzero(abs(a['time']-w['at_s'])<1e-8)
            matched.extend(u[ix,j].tolist())
    check(len(matched)==1,'rejected tick')
    return dict(changed=bool(matched[0]!=w['requested_rad']),in_bounds=bad==0,bad_ticks=bad,ticks=count,
          original=w['requested_rad'],candidate=matched[0],accepted_past_rejection=candidate['physical_s']>w['at_s'])

def claim():
    g=read(RECOUNT/'graph.json');state=read(RECOUNT/'state.json')
    check(g['sha']==CFG['recount'] and g['hash']==state['hash'],'recount owner')
    for key in HOLD:
        check(key in g['tasks'] and key not in state['tasks'] and not (RECOUNT/('HOLD_'+key)).exists() and
              not list((POOL/'jobs').glob('p02x-'+g['hash'][:12]+'-'+key+'-*.json')),'claimed recount')
    check(sha(PARENT/'attempt-003.failed')==CFG['failed'] and sha(PARENT/'prefix.json')==CFG['parent'],'closed child')
    check(sorted(int(p.stem[-3:]) for p in PARENT.glob('*.issued'))==[0,1,2,3],'unissued cohort')
    for k in HOLD:
        with (RECOUNT/('HOLD_'+k)).open('x') as f:f.write(head()+'\n')
    put(DATA/'owned.json',dict(source=head(),at=now(),replaces=HOLD,only_unissued=CFG['unissued'],**FLAGS))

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
    check(read(DATA/'owned.json')['source']==head(),'owner')
    for k in ['L4_inverse','L5_width']:
        check(sha(STABLE/(k+'.json'))==read(STABLE/'state.json')['tasks'][k]['sha256'],'source input')
    parent=read(PARENT/'prefix.json')
    dest=DATA/'artifacts'/TAIL/PAIR;dest.mkdir(parents=True,exist_ok=False)
    worker('noiseWide',PAIR,'fresh',dest,dict(inputs=STABLE,prior_roots=(PARENT,),source=parent['source'],
         prefix=parent['prefix'],original_sha256=parent['source_sha256'],unissued=CFG['unissued']))
    results=[read(f) for f in sorted(dest.glob('attempt-*/result.json'))]
    ids=sorted(r['id'] for r in results)
    return dict(ok=True,passed=ids==CFG['unissued'],ids=ids,closed=len(ids),issued=len(list(dest.glob('*.issued'))),
      denominator=4,prefix=parent['prefix'],new_prefix_steps=31000,physics_steps=31000+sum(r['samples'] for r in results),
      hits=sum(r['passed'] for r in results),reasons=dict(Counter(r['reason'] for r in results)),reissued=0)

def join():
    check(all((RECOUNT/('HOLD_'+k)).read_text().strip()==head() for k in HOLD),'parallel recount')
    prior=read(STABLE/'state.json')['tasks'][WIDE]
    check(prior['state']=='done' and sha(STABLE/(WIDE+'.json'))==prior['sha256'],'original simulation')
    loaded=read(RECOUNT/'L5R_noiseWide_loaded.json');w=loaded['width_m']
    check(sha(RECOUNT/'L5R_noiseWide_loaded.json')==read(RECOUNT/'state.json')['tasks']['L5R_noiseWide_loaded']['sha256'],'loaded')
    rows=[]
    for pair in PAIRS:
        for i in range(8):
            d=DATA/'artifacts'/TAIL if pair==PAIR and i in CFG['unissued'] else STABLE/'artifacts'/WIDE
            p=d/pair/f'attempt-{i:03d}'
            check(read(p.with_suffix('.issued'))['id']==i,'missing or changed ID')
            if pair==PAIR and i==3:
                rows.append(dict(parent=pair,id=i,qualified=False,returned=False,primary_status='technical_interruption',
                                 evidence=interruption(),common_sinkage_mm=None))
            else:rows.append(observe(p,w))
    both=loaded['rows']+rows
    return dict(ok=True,passed=False,scope='0.65 m control only; no substitution for narrow G3',width_m=w,
         fresh_closed=len(rows),denominator=len(both),eligible=sum(r['qualified'] for r in both),
         returned=sum(r['returned'] for r in both),noise_sd_mm=None,noise_estimable=False,
         reasons=dict(Counter(r['primary_status'] for r in both)),fresh=rows,loaded_sha256=sha(RECOUNT/'L5R_noiseWide_loaded.json'),
         new_physics_steps=0)

if __name__=='__main__':
    if sys.argv[1]=='claim':claim()
    else:print(json.dumps({'witness':witness,'interruption':interruption,'fill':fill,'join':join}[sys.argv[1]](),allow_nan=False))
