"""Register W63 E/F finite work with immutable predecessor receipts and shared leases."""
import argparse
import os
import sys
from pathlib import Path
from w63.ef_cost import CONFIG, JOBS, write

METHODS=('PPO','SPO','E_Fisher','E_nominal','E_exec')
ARMS=('independent','A_then_C','alternating','simultaneous')
LEVELS=('E30','E60','E300','E600')
FREEZE='registration-frozen'

def entry(name,argv,slots,deps,scratch,ram=None):
    return dict(id=name,slots=slots,deps=list(deps),scratch_gib=scratch,lane=name.split('-')[0],
                gpu_mib=1100 if name=='EF-option-clock-originals' else 0,ram_gib=ram or 3.*slots,
                argv=[sys.executable,'-u','-m','w63.ef',name,*map(str,argv)])

def jobs(root):
    rows=[entry('EF-option-clock-originals',('replay',),1,[],.01)]
    for case in 'AB':
        rows.append(entry('E-reward-development-'+case,('rewarddev',case),1,
                          ['EF-option-clock-originals'],3))
    for case in 'AB':
        rows.append(entry('E-reward-settlement-'+case,('settlement',case),1,['E-reward-development-'+case],.05))
    for case in 'AB':
        rows.append(entry('F-scope-development-'+case,('scopedev',case),1,[f'w63-b-task-m630801-s63091-{case}'],.05))
    for seed in range(6301,6306):
        for m in METHODS:
            prev=[FREEZE,'E-interface-ready']
            for version in range(1,33):
                name=f'E-train-{m}-{seed}-{version:02d}'
                rows.append(entry(name,('train',m,seed,version),2,prev,12.,7.))
                prev=[name]
                if version in (8,16,32):
                    for case in 'AB':
                        rows.append(entry(f'E-curve-{m}-{seed}-{version:02d}-{case}',
                                          ('eval',m,seed,version,case,630801,0),1,[name],1.5))
            for case in 'AB':
                for split,materials,stoch in [('greedy',range(630901,630913),0),('stochastic',range(630801,630805),1)]:
                    for mat in materials:
                        rows.append(entry(f'E-{split}-{m}-{seed}-{case}-{mat}',('eval',m,seed,32,case,mat,stoch),1,prev,1.5))
                own=prev
                for level,space in zip(LEVELS,(2.,4.,15.,30.)):
                    name=f'E-qualify-{m}-{seed}-{case}-{level}'
                    rows.append(entry(name,('qualification',m,seed,case,level),1,own,space))
                    own=[name]
    for seed in range(6381,6386):
        for arm in ARMS:
            prev=[FREEZE,'F-interface-ready']
            for i in range(24):
                name=f'F-pair-{arm}-{seed}-{i:02d}'
                rows.append(entry(name,('pair',arm,seed,i),1,prev,3.))
                prev=[name]
            for case in 'AB':
                for split,mats,aut in [('final',range(630901,630913),0),('autonomous',range(630801,630805),1)]:
                    for mat in mats:
                        name=f'F-{split}-{arm}-{seed}-{case}-{mat}'
                        rows.append(entry(name,('final',arm,seed,case,mat,aut),1,prev,10. if arm=='simultaneous' and not aut else 1.5))
    for lane in ('E','F'):
        terminal=[r['id'] for r in rows if r['id'].startswith(lane+'-')]
        result=entry(lane+'-final-statistics',('statistics',lane),1,[],.09)
        result['after_terminal']=terminal
        rows.append(result)
    return rows

def run(job,cmd,a):
    if cmd=='statistics':
        from w63.ef_summary import learning,joint
        return (learning if a[0]=='E' else joint)(job)
    if cmd=='replay':
        from w63.ef_replay import run
        return run(job)
    if cmd=='settlement':
        from w63.ef_develop import settlement
        return settlement(job,a[0])
    if cmd in ('rewarddev','scopedev'):
        from w63.ef_develop import reward,scope
        return (reward if cmd=='rewarddev' else scope)(job,a[0])
    if cmd=='train':
        from w63.ef_learning import train
        return train(job,a[0],int(a[1]),int(a[2]))
    if cmd=='eval':
        from w63.ef_learning import evaluate
        return evaluate(job,a[0],int(a[1]),int(a[2]),a[3],int(a[4]),bool(int(a[5])))
    if cmd=='pair':
        from w63.ef_joint import train
        return train(job,a[0],int(a[1]),int(a[2]))
    if cmd=='final':
        from w63.ef_joint import evaluate
        return evaluate(job,a[0],int(a[1]),a[2],int(a[3]),bool(int(a[4])))
    if cmd=='qualification':
        from w63.ef_qualify import run
        return run(job,a[0],int(a[1]),a[2],a[3])
    raise ValueError(cmd)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('job');ap.add_argument('cmd',nargs='?',default='replay')
    ap.add_argument('args',nargs='*');a=ap.parse_args()
    (JOBS/a.job).mkdir(parents=True,exist_ok=True)
    write(JOBS/a.job/'receipt.json',dict(run(a.job,a.cmd,a.args),id=a.job,pid=os.getpid(),deadline=None,
                                        wall_deadline_enabled=False,kill_on_conversation_end=False))
