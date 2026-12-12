"""Retain the incomplete QP tick separately; read the shared prefix only."""
import numpy as np
import os,json
from p03.paired_action_settle import RUN
from p03.f_clock import sha
from p02x.resident import read
def check():
    p=RUN/'work/p03/F07/parent-3/plant-external500-lateral'
    r=read(p/'adjudicated.json')
    assert r['stop']=='numerical_iteration_failure' and not r['valid']
    assert r['clock_sha256']==sha(p/'clock.npz') and r['trace_sha256']==sha(p/'external-clock.npz')
    gate=np.load(p/'clock.npz')['gate']
    trace=np.load(p/'external-clock.npz')['samples']
    ctrl=np.concatenate([np.load(x)['time'] for x in sorted((p/'w55-f').glob('control-*.npz'))])
    n=len(ctrl)
    t=trace[:,0].astype(int)
    assert len(gate)==len(t)==n+1 and np.array_equal(t,np.rint(gate[:,0]*500))
    assert np.array_equal(t[:n],np.rint(ctrl*500)) and np.all(np.diff(t)==1)
    assert r['physics_steps']==n*10 and n>375
    m=r['clock_audit'];a,b=m['start_abs_tick'],m['end_abs_tick']
    assert np.array_equal(trace[:n,1].astype(bool),(t[:n]>=a)&(t[:n]<b))
    assert b-a==250
    return dict(stop=r['stop'],header_sha=sha(p/'adjudicated.json'),common_ticks=n,
        recorded_gate_ticks=len(gate),last_completed_abs_tick=int(t[-2]),first_unsolved_tick=int(t[-1]),
        first_unsolved_s=float(t[-1]/500),in_window=int(trace[:n,1].sum()),port_commands=m['choice_abs_ticks'],
        lift_ticks=m['lift_abs_ticks'],command_after_window=sum(i>=b for i in m['choice_abs_ticks']),
        lifts_after_window=sum(i>=b for i in m['lift_abs_ticks']),new_physics=0,valid=False,
        scope='Only the common completed prefix. No imputation of the interrupted WBC sample.')
if __name__=='__main__':
    assert os.getenv('CODEX_HOOK')=='0'
    print(json.dumps(check()))
