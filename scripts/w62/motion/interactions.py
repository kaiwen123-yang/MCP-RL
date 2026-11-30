"""Matched common-publication action differences and 2x2 contrasts from released physics."""
import json
from pathlib import Path
import subprocess
import time
import numpy as np

from compare import COMPACT,OWNER,read


def first_projection(root):
    path=Path(root)/'query'
    calls=path/'c-candidates.json'
    if not calls.is_file():return None
    plans=read(calls)
    if not plans or not plans[0].get('candidates'):return None
    first=plans[0];t=first['absolute_time_s']
    files=list((path/'w55-f').glob('c-force-map-*.npz'))
    if not files:return None
    sample=None
    for f in sorted(files):
        with np.load(f) as z:
            ix=np.flatnonzero(z['decision']==1)
            if len(ix):
                k=int(ix[0])
                sample={field:z[field][k].copy() for field in ('time','force_intent','force_MPC',
                          'force_redistributed','force_WBC','command','measured_force')};break
    if sample is None:return None
    with np.load(path/'trajectory.npz') as z:
        tr=z['control']
    idx=int(np.argmin(abs(tr[:,0]-t)))
    if abs(float(tr[idx,0])-t)>.0001:raise ValueError('Decision publication not in measured pose archive')
    sample.update(t=t,robot_state=tr[idx,1:38].astype(float),end=int(idx),winner=first['mode'])
    return sample


def same_start_pair(left,right):
    a=first_projection(left['raw']);b=first_projection(right['raw'])
    if a is None or b is None:return dict(status='no_matched_planner_publication')
    dt=abs(a['t']-b['t'])
    difference=float(np.max(abs(a['robot_state']-b['robot_state'])))
    if dt>1e-7 or difference>1e-6:
        return dict(status='different_initial_publication',clock_difference_s=dt,max_state_difference=difference)
    out=dict(status='measured_same_initial_publication',time_s=a['t'],winner=[a['winner'],b['winner']])
    for name in ('force_intent','force_MPC','force_redistributed','force_WBC','command','measured_force'):
        out[name+'_difference_norm']=float(np.linalg.norm(a[name]-b[name]))
    # Query trajectories diverge after distinct actions. Present complete real
    # elapsed outcomes, never call later states the same-state projection.
    for horizon in (.020,.100,.350):
        forces=[]
        for d in (left,right):
            p=Path(d['raw'])/'query'/'trajectory.npz'
            with np.load(p) as z:x=z['control']
            j=int(np.argmin(abs(x[:,0]-(a['t']+horizon))))
            if abs(float(x[j,0])-a['t']-horizon)<1e-4:
                forces.append(x[j,74:86])
        if len(forces)==2:out[f'measured_force_difference_after_{round(1000*horizon)}ms_N']=float(np.linalg.norm(forces[0]-forces[1]))
    return out


def factorial(cells):
    if any(x is None for x in cells):return dict(status='awaiting_cells',present=[x is not None for x in cells])
    runs=[r['run'] for r in cells]
    if not all(r.get('window_complete') for r in cells):
        return dict(status='unequal_exposure',runs=runs,statuses=[r['status'] for r in cells])
    contrast={}
    for k in ('progress_m','home_error_m','absolute_work_J','slip_m'):
        a,b,c,d=[r[k] for r in cells];contrast[k]=d-b-c+a
    return dict(status='four_complete_windows',cells_00_10_01_11=runs,task_outcomes=[r['status'] for r in cells],
                cellwise_11_minus_10_minus_01_plus_00=contrast)


def build(rows):
    records={'initial_projection':{},'A_by_C':{},'B_by_D':{}}
    for case in 'ab':
        prefix='w62-motion-708cc48c16-'
        def lookup(lane,m,vis='shared',budget='candidate',a='response',d='base'):
            return rows.get(prefix+'-'.join((lane,m,case,vis,budget,a,d)))
        method=lookup('c','hybrid')
        if method:
            for tag,item in rows.items():
                same=f'-{case}-' in tag and '-c-' in tag
                if same and item is not method:
                    records['initial_projection'][case+'/'+tag]=same_start_pair(method,item)
        records['B_by_D'][case]=factorial([lookup('b','library'),lookup('b','b1'),
                             lookup('b','library',d='geometry_phase'),lookup('b','b1',d='geometry_phase')])
        records['A_by_C'][case]=factorial([lookup('c','cpu_qp',a='frozen'),lookup('c','cpu_qp'),
                            lookup('c','hybrid',a='frozen'),lookup('c','hybrid')])
    return records


def main():
    src=COMPACT/'measured-comparisons.json';target=COMPACT/'component-interactions.json'
    known=None
    while True:
        if src.is_file():
            data=read(src)['attempts']
            n=sum('-c-' in k or '-b-' in k for k in data)
            if n and n!=known:
                out=build(data);out['released_matrix_windows']=n
                tmp=target.with_suffix('.writing');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(target)
                path=str(target.relative_to(OWNER))
                subprocess.run(['git','add','--',path],cwd=OWNER,check=True)
                if subprocess.run(['git','diff','--quiet','HEAD','--',path],cwd=OWNER).returncode:
                    subprocess.run(['git','commit','--only','-m','Measure original component interactions and matched first actions','--',path],
                                    cwd=OWNER,check=True)
                known=n
        time.sleep(30)


if __name__=='__main__':main()
