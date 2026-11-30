"""Quantify the real B0 footprint and post-planner force/torque execution over released W62 windows."""
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from force_map import blocks

OWNER=Path('/root/autodl-tmp/MCP-RL-w62-motion')
COMPACT=OWNER/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/motion'


def read(p):return json.loads(p.read_text())


def stats(x):
    a=np.asarray(x,dtype=float)
    return dict(n=len(a),p50=float(np.median(a)),p95=float(np.percentile(a,95)),
                maximum=float(np.max(a))) if len(a) else dict(n=0)


def offsets(q,query_start):
    swings=read(q/'b0-swings.json')
    confirmed=[]
    path=q/'w55-f/contact-events.jsonl'
    if path.is_file():
        for line in path.open():
            r=json.loads(line)
            if r['kind']=='actual_touchdown':confirmed.append(r)
    legs=('FL','FR','RL','RR');errors=[];timing=[];guided_errors=[];guided=[]
    for s in swings:
        if s['time_s']<query_start-1e-8:continue
        leg=legs[s['leg']]
        touch=next((x for x in confirmed if x['legs']==[leg] and x['time_s']>=s['time_s'] and
                    x['time_s']<=s['planned_touchdown_s']+.2),None)
        if s['guided']:guided.append(s)
        if touch is None:continue
        xy_error=float(np.linalg.norm(np.asarray(touch['anchor'][:2])-s['landing'][:2]))
        errors.append(xy_error);timing.append(float(touch['time_s']-s['planned_touchdown_s']))
        if s['guided']:guided_errors.append(float(np.linalg.norm(np.asarray(touch['anchor'][:2])-s['target_xy'])))
    return dict(issued=sum(s['time_s']>=query_start-1e-8 for s in swings),guided_issued=len(guided),
                xy_touch_error_m=stats(errors),touch_timing_error_s=stats(timing),
                guided_touch_world_target_error_m=stats(guided_errors))


def mapping(q):
    rows={}
    def record(key,v):rows.setdefault(key,[]).extend(v)
    for z in blocks(q):
        for name,left,right in [('intent_to_mpc_N','force_intent','force_MPC'),
                ('mpc_to_wrench_allocation_N','force_MPC','force_redistributed'),
                ('allocation_to_WBC_N','force_redistributed','force_WBC'),
                ('WBC_to_measured_N','force_WBC','measured_force')]:
            record(name,np.linalg.norm(z[left]-z[right],axis=(1,2)))
    for f in sorted((q/'w55-f').glob('control-*.npz')):
        with np.load(f) as z:
            record('requested_to_achieved_wrench_N',np.linalg.norm(z['w62_wrench_slack'][:,:3],axis=1))
            record('absolute_held_torque_mean_error_Nm',np.linalg.norm(z['hold_torque_mean_error'],axis=-1).reshape(-1))
            record('mapped_command_actuator_limit_hits',np.any(
                np.isclose(z['tau_total'],z['torque_upper'],atol=.005)|
                np.isclose(z['tau_total'],z['torque_lower'],atol=.005),axis=-1))
    return {k:stats(v) for k,v in rows.items()}


def derive(o):
    d=read(o);result=d['result'];q=Path(d['originals'])/'query'
    out=dict(run=o.stem,status=result['reason'],query_steps=result['query_steps'],raw=d['originals'])
    if 'query_start_s' not in result:return out
    out['progress_m']=result['progress_m'];out['home_error_m']=result['home_error_m']
    out['window_complete']=result['completed_query_window'];out['absolute_work_J']=result['absolute_work_J']
    out['slip_m']=result['slip_m'];out['opportunity']=d['paired_scores_same_physical_window']
    out['footprint_execution']=offsets(q,result['query_start_s'])
    out['force_mapping']=mapping(q)
    if (q/'c-candidates.json').is_file():
        calls=read(q/'c-candidates.json')
        out['decisions']=len(calls)
        out['force_map_source']='native_all_ticks'
        out['mapping_inputs']='Latest issued 14x25ms force sequence at each absolute native WBC time, with original mpc_force, redistributed_force_target, solved force and measured GRF'
        out['real_candidate_evaluations']=sum(c['candidates'] for c in calls)
        out['decisions_with_foreign_prospective_area']=sum(c.get('foreign_area_in_sole_units',0)>1e-8 for c in calls)
        lat=[c['update_e2e_ms'] for c in calls if 'update_e2e_ms' in c]
        out['e2e_controller_ms']=stats(lat);out['calculation_budget_overruns']=sum(v>120 for v in lat)
        out['first_decision']=None if not calls else {k:v for k,v in calls[0].items() if k!='force_sequence'}
    return out


def main():
    target=COMPACT/'measured-comparisons.json'
    table=read(target) if target.exists() else dict(attempts={},comparison_unit='one physical window; short/recovered score the same data',
        force_unit='Euclidean norm over four xyz force vectors unless explicitly a wrench or Nm; matched-time projections are measured on that arm',
        closed_loop_utility='Compare actual route success first, then progress, home tolerance, impact, slip, mechanical work and overhead on matched windows.')
    while True:
        new=[p for p in sorted((COMPACT/'observations').glob('*.json')) if p.stem not in table['attempts']
             or (table['attempts'][p.stem].get('decisions',0)>0 and table['attempts'][p.stem].get('force_map_source')!='native_all_ticks')]
        if new:
            for p in new:table['attempts'][p.stem]=derive(p)
            temp=target.with_suffix('.writing');temp.write_text(json.dumps(table,indent=2)+'\n');temp.replace(target)
            path=str(target.relative_to(OWNER))
            subprocess.run(['git','add','--',path],cwd=OWNER,check=True)
            subprocess.run(['git','commit','--only','-m','Measure W62 footprint, actuator and force execution on newly closed cases',
                            '--',path],cwd=OWNER,check=True)
        time.sleep(30)


if __name__=='__main__':main()
