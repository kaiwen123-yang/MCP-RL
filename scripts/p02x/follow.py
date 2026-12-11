"""Immutable handoff for D57. No pre-existing physical ID can be issued a second time."""
import json, os, sys, hashlib, subprocess
from pathlib import Path
from .resident import ROOT,DATA,PLAN,POOL,put,read,head,digest,LIVE,FLAGS
from .storage import check
from .ladder import sha,diagnostics
CFG=read(PLAN/'rigid.json')
FIRST=ROOT.parent/CFG['reference_runtime']
V1=FIRST/'work/p02x'
DEV=ROOT.parent/'MCP-RL-p02x-develop/work/p02x'
HELD=set(read(PLAN/'follow.json')['adopt'])

def provenance():
    graph=read(V1/'graph.json')
    state=read(V1/'state.json')
    check(graph['sha']==CFG['base'] and state['hash']==graph['hash']==CFG['graph'],'reference graph')
    check(subprocess.check_output(['git','rev-parse','HEAD'],cwd=FIRST,text=True).strip()==graph['sha'],'base runtime')
    check(sha(V1/'integration-resume.json')==read(PLAN/'follow.json')['source_hold_sha256'],'transfer hash')
    for k in HELD:
        check(k not in state['tasks'] and (V1/('HOLD_'+k)).exists(),'prior ownership: '+k)
    return state['tasks']

def selected(original):
    chosen={k:v for k,v in original.items() if k in HELD}
    check(chosen.keys()==HELD,'unbound transfer')
    def add(key,lane,mod,args,wait=(),gates=(),gpu=0,cores=1,ram=4,scratch=2,priority=0):
        chosen[key]=dict(mod=mod,args=args,after=list(dict.fromkeys([*wait,*gates])),gate=list(gates),priority=priority,
            kind='science',lane=lane,cores=cores,ram=ram,gpu=gpu,scratch=scratch)
    for k in ('L4_inverse','L4_margin','L5_width','L5_cases','L2_M2'):
        add(k,int(k[1]),'follow',['prior',k],priority=-3)
    for v in ('swap','mirror','bothmirror'):
        add('L7_regress_'+v,7,'ladder',['regress',v],['L7_'+v+'_E30'],priority=-1)
    add('L7_last_hold',7,'follow',['prior','L7_last_hold'],priority=-3)
    add('L6_rigid_admission',6,'follow',['admit'],priority=-5)
    add('L6_rigid_baseline',6,'rigid_train',['baseline'],gates=['L6_rigid_admission'],
           gpu=40,cores=2,ram=12,scratch=3,priority=-4)
    for n in (40,80):
        add('L7_closed_brake'+str(n),8,'follow',['reconcile',str(n)],priority=-4)
    for ms in ('40','80'):
        version='assist'+ms
        first='L7_'+version+'_E30'; gate='L7_regress_'+version
        add(first,7,'ladder',[version,'E30'],wait=['L7_closed_brake'+ms],priority=0,ram=6,scratch=5)
        add(gate,7,'ladder',['regress',version],wait=[first],priority=-1)
        add('L7_'+version+'_E60',7,'ladder',[version,'E60'],gates=[gate],priority=3,ram=6,scratch=6)
    add('L8_empty',8,'follow',['empty'])
    add('L4_original',4,'follow',['prior','L4_rigid_loaded'])
    add('L5_original',5,'follow',['prior','L5_noise_loaded'])
    add('L5_G3',5,'gates',['G3'],['L5_original','L5_noise_fresh','L5_width'])
    add('L4_G2',4,'gates',['G2'],['L4_original',*[k for k in chosen if k.startswith('L4_') and chosen[k]['mod']=='field']])
    for d in (4,2):
        for depth in (6,8):
            add(f'L1_deep_{d}_{depth}',1,'mpm',['--device','cuda:0','--dx-mm',str(d),'--width-d','6',
                    '--depth-d',str(depth)],gpu=40,cores=2,ram=12)
    add('L1_depth_review',1,'follow',['deep'],[k for k in chosen if k.startswith('L1_deep_')])
    import graphlib
    check(all(set(t['gate'])<=set(t['after'])<=chosen.keys() for t in chosen.values()),'handoff dependencies')
    list(graphlib.TopologicalSorter({k:t['after'] for k,t in chosen.items()}).static_order())
    return chosen

def available(key,t,source):
    if t['mod']=='follow' and t['args'][0]=='prior':
        p=source.get(t['args'][1],{})
        if t['args'][1]=='L2_M2' and source['L2_registry'].get('passed') is False:return True
        return p.get('state')=='done'
    if key in HELD and (key in source or not (V1/('HOLD_'+key)).exists()):return False
    if t['lane']==1:
        return source.get('L1_M1',{}).get('state') in ('done','issue')
    if t['mod']=='field':
        previous='L4_rigid_loaded' if t['lane']==4 else 'L5_noise_loaded'
        if source.get(previous,{}).get('state') in LIVE:return False
    if t['lane']==7 and t['mod']=='ladder':
        # The original version retains one frozen long-case inference slot.
        if source.get('L7_B3',{}).get('state') in LIVE:return False
    return True

def old(k):
    tab=provenance()
    if k=='L2_M2' and tab['L2_registry']['passed'] is False:
        return dict(ok=True,passed=False,reason='unchanged material registration blocked',ref=tab['L2_registry']['sha256'])
    row=tab[k];p=V1/(k+'.json')
    check(row['state']=='done' and sha(p)==row['sha256'],'changed prior')
    return dict(read(p),inherited_from=CFG['graph'],prior_sha256=row['sha256'],new_physics_steps=0)

def recover(preview):
    key=f'L7_brake{preview}_E30';name=f'p02x-brake{preview}-e30'
    row=provenance()[key];exit=read(V1/(key+'.1.exit'))
    lease=POOL/'jobs'/(exit['job']+'.json')
    check(row['state']=='issue' and sha(lease)==exit['lease_sha256'] and read(lease)['state']=='ended'
          and b'Out of range float values are not JSON compliant: inf' in (V1/(key+'.1.log')).read_bytes(),
          'must be the known post-physics serialization failure')
    job=FIRST/'work/w63/jobs'/name
    r=read(job/'receipt.json');ref=read(ROOT.parent/'MCP-RL-w63/work/w63/jobs/d2-both-combined-b-e30/receipt.json')
    check(r['job']==name and r['case']=='B' and r['stage']=='E30' and sha(r['native_result'])==r['native_sha256']
          and sha(job/'execution-contract.json')==r['contract_sha256'] and r['physics_steps']==15350,'native identity')
    details=diagnostics(Path(r['raw']),ref['raw'])
    import numpy as np
    with np.load(Path(r['raw'])/'trajectory.npz') as a,np.load(Path(ref['raw'])/'trajectory.npz') as b:
        diff={k:float(np.max(abs(a[k]-b[k]))) for k in ('q_target','qpos','actual_grf','qvel','command_velocity')}
    return dict(ok=True,passed=False,job=name,series='brake'+preview,stage='E30',source=CFG['base'],source_graph=CFG['graph'],
        first_exit_sha256=sha(V1/(key+'.1.exit')),receipt_sha256=sha(job/'receipt.json'),new_physics_steps=0,
        physical_s=r['physical_s'],original_physics_steps=r['physics_steps'],reason=r['reason'],max_abs_delta=diff,
        original_failure_preserved=True,**details)

def empty():
    q=old('L8_signals_plan')
    x=json.loads((V1/'reconciled-empty2.log').read_text().strip().splitlines()[-1])
    check(q['sha256']==x['plan_sha256'] and q['candidates']==x['unlinked']==0,
          'unexpected additional deletion')
    return dict(ok=True,**x)

def admit():
    from .rigid_train import qualification
    a=qualification()
    for name in ('integration','restore'):
        d=DEV/'training'/name
        result=read(d/'receipt.json');ck=result['checkpoint']
        check(result['passed'] and sha(d/ck['name'])==ck['sha256'] and result['actor_delta']>0,'optimizer test')
        if name=='restore':
            check(result['restored_from']==a['integration']['checkpoint']['sha256'] and
                result['optimizer_end']>result['optimizer_start']>0,'restored optimizer')
        a[name]=result
    return a

def depth_ratios(x,y):
    from .m1 import errors
    import numpy as np
    fields=('raw_peak_N','peak_N','impulse_Ns','curve_N')
    values=errors({k:np.asarray(x[k]) for k in fields},{k:np.asarray(y[k]) for k in fields})
    ok=bool(x['loaded'] and y['loaded'] and all(v is not None and v<=.05 for pair in values.values() for v in pair))
    return dict(relative=values,passed=ok,reference_unloaded=[i+1 for i,q in enumerate(y['impulse_Ns']) if q<=1.e-5])

def deep(folder=DATA):
    cases=[]
    for dx in (4,2):
        z=[old(f'L1_sensitivity_dx{dx}_depth4_ppc1_phi30')]
        state=read(folder/'state.json')['tasks']
        for h in (6,8):
            k=f'L1_deep_{dx}_{h}'
            f=folder/(k+'.json')
            check(state[k]['state']=='done' and sha(f)==state[k]['sha256'],'coupled depth source')
            z.append(read(f))
        for x,y in zip(z,z[1:]):
            cases.append(dict(dx=dx,depths=[x['depth_d'],y['depth_d']],**depth_ratios(x,y)))
    return dict(ok=True,passed=all(r['passed'] for r in cases),comparisons=cases,original_M1_unchanged=True)

if __name__=='__main__':
    methods={'prior':old,'reconcile':recover,'empty':empty,'admit':admit,'deep':deep}
    print(json.dumps(methods[sys.argv[1]](*sys.argv[2:]),allow_nan=False))
