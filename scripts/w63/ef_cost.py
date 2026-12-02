"""W63 signed route potential and event-time physical settlement in SI units."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
JOBS=ROOT/'work/w63/jobs'
CONFIG=dict(discount_per_half_second=.99,duration_s=24.,work_J=400.,slip_m=.5,
            sinkage_m_s=.024,recovery_m=.001,progress_m=.7,home_radius_m=.12,
            recovery_definition="negative target-minus-source sole height at the two measured 1N loading crossings, >=20% same footprint after release, zero credited if unavailable with explicit missingness",
            task_failure=-1.,terminal_potential=0.,entropy_coefficient=.01)
def write(path,data):
    path=Path(path)
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)

def settle(prev,cur,terminal,success=False):
    t=cur['t']-prev['t']
    if t<=0: raise ValueError('Nonpositive executed option duration')
    disc=CONFIG['discount_per_half_second']**(t/.5)
    old=prev['potential']
    new=0. if terminal else cur['potential']
    return dict(elapsed=-t/CONFIG['duration_s'],work=-(cur['work']-prev['work'])/CONFIG['work_J'],
                loaded_slip=-(cur['slip']-prev['slip'])/CONFIG['slip_m'],
                sinkage=-(cur['sink']-prev['sink'])/CONFIG['sinkage_m_s'],
                observed_recovery=(cur['recovery']-prev['recovery'])/CONFIG['recovery_m'],
                task_failure=CONFIG['task_failure']*int(terminal and not success),
                route_progress=(cur['route']-prev['route'])/CONFIG['progress_m'],
                shaping=disc*new-old)
