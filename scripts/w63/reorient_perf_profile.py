"""Process-local timing of the measured native S1 route. No instrumented object is pickled."""
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
from time import perf_counter_ns,process_time_ns
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=defaultdict(list)
WRAPPED=set()
STACK=[]
PID=os.getpid()
TICK=-1
LAST=None
SAVED=set()
NATIVE_NPZ=np.savez_compressed
OUTPUT=None
RECORD_BYTES=0

def emit(name,elapsed,cpu):
    if os.getpid()==PID:
        DATA[name].append((TICK,elapsed,cpu))

@contextmanager
def timed(name):
    t,c=perf_counter_ns(),process_time_ns()
    try:yield
    finally:emit(name,perf_counter_ns()-t,process_time_ns()-c)

def wrap(obj,method,name):
    if (obj,method) in WRAPPED:return
    old=getattr(obj,method)
    @wraps(old)
    def measured(*args,**kwargs):
        with timed(name):return old(*args,**kwargs)
    setattr(obj,method,measured);WRAPPED.add((obj,method))

def tick(clock):
    global TICK,LAST
    wall,cpu=perf_counter_ns(),process_time_ns()
    if LAST is not None:
        last_tick,w,c=LAST
        DATA['consecutive_controller_tick_interval'].append((last_tick,wall-w,cpu-c))
    TICK=round(clock/.002);LAST=TICK,wall,cpu

@contextmanager
def qp_scope(kind):
    STACK.append(kind)
    try:yield
    finally:STACK.pop()

def native_stage(owner,method,label):
    old=getattr(owner,method)
    @wraps(old)
    def measured(*a,**kw):
        with timed((STACK[-1] if STACK else 'other')+'.'+label):return old(*a,**kw)
    setattr(owner,method,measured)

def setup(out):
    global OUTPUT
    OUTPUT=out
    import mujoco,osqp
    import w62_reduced as red
    import w62_common as common
    from s1_go2_r11_policy import PolicyMaterial
    wrap(mujoco,'mj_step','physics.mj_step')
    for m in ('setup','update','warm_start','solve'):
        native_stage(osqp.OSQP,m,'osqp_'+m)
    native_stage(np.linalg,'svd','dense_svd')
    native_stage(np.linalg,'lstsq','least_squares')
    wrap(common,'assemble_force_horizon','mpc.horizon_assembly')
    wrap(common,'assemble_centroidal','mpc.stage_dynamics')
    # Attach the timers to the concrete law and observer selected by the frozen runtime.
    before=PolicyMaterial.before_physics
    attached=False
    @wraps(before)
    def pre(joint,*a,**kw):
        nonlocal attached
        if not attached:
            wrap(type(joint.ground),'step','material.plant_step')
            for m in ('observe','completed'):
                wrap(type(joint.observer),m,'observer.'+m)
            attached=True
        with timed('physics.before_substep_inclusive'):return before(joint,*a,**kw)
    PolicyMaterial.before_physics=pre
    wrap(PolicyMaterial,'after_physics','physics.after_substep_inclusive')
    for name in ('savez','savez_compressed'):
        old=getattr(np,name)
        def archive(path,*a,_old=old,_name=name,**kw):
            global RECORD_BYTES
            with timed('record.'+_name):v=_old(path,*a,**kw)
            if isinstance(path,(str,Path)) and Path(path).is_file():RECORD_BYTES+=Path(path).stat().st_size
            return v
        setattr(np,name,archive)
    wrap(os,'fork','child.fork')
    wrap(os,'waitpid','child.waitpid')
    native=red.solve_reduced
    def traced(P,q,A,low,high,settings,previous=None,row_keys=None,whiten=False):
        with timed('wbc.reduced_inclusive'):
            answer=native(P,q,A,low,high,settings,previous,row_keys,whiten)
        x,duals,stats=answer
        for key in ('equality_transform_s','setup_time_s','solve_time_s','map_verify_s'):
            emit('wbc.native_'+key,int(stats[key]*1e9),float('nan'))
        if TICK>=0 and TICK%125 in (0,1) and TICK not in SAVED:
            SAVED.add(TICK);dest=OUTPUT/'wbc-inputs';dest.mkdir(exist_ok=True)
            keys=row_keys or []
            px,py=previous if previous is not None else (np.empty(0),{})
            with timed('profile.matrix_capture'):
                NATIVE_NPZ(dest/f'{TICK:07d}.npz',P=P,q=q,A=A,low=low,high=high,reference_x=x,
                    previous_x=px,previous_y=[py.get(k,0.) for k in keys],keys=json.dumps(keys,default=lambda v:v.item()),
                    settings=json.dumps(settings),reference_status=stats['status_val'],
                    primal_tolerance=stats['original_primal_tolerance'],stationarity=stats['original_stationarity_inf'])
        return answer
    red.solve_reduced=traced

def finish(sim_s,wall,cpu):
    arrays={name:np.asarray(v,dtype=np.float64) for name,v in DATA.items()}
    NATIVE_NPZ(OUTPUT/'timings.npz',**arrays)
    def summary(a):
        return dict(samples=len(a),wall_percentiles_ms=np.percentile(a[:,1],[50,95,99]).tolist(),
                    wall_seconds=float(a[:,1].sum()/1000),seconds_per_sim_s=float(a[:,1].sum()/1000/sim_s),
                    cpu_seconds=float(a[:,2].sum()/1000) if np.isfinite(a[:,2]).all() else None)
    metrics={k:summary(a*np.array([1,1e-6,1e-6])) for k,a in arrays.items()}
    return dict(stages=metrics,interval_columns=['control_tick','wall_ns','process_cpu_ns'],percentiles=[50,95,99],
        elapsed_task_wall_s=wall,elapsed_process_cpu_s=cpu,task_wall_s_per_sim_s=wall/sim_s,
        saved_wbc_input_count=len(SAVED),native_npz_bytes_emitted=RECORD_BYTES,
        candidate_fork_count=len(DATA.get('child.fork',[])),candidate_wait_count=len(DATA.get('child.waitpid',[])),
        instrumentation='Nested stage timings, raw call/tick clock retained; never sum inclusive stages. Baseline and matched candidate use identical timer and matrix-capture schedule.')
