"""Independent early R1 checkpoint. Lock the tenets and the actual closed-arm denominator."""
from pathlib import Path
import os,json,time
import numpy as np
from p03.iros_events import SCHEDULE,inspect as event_inspect,scan
from p03.iros_outcome import inspect as direct_inspect,differences
from p03.iros_native import ROOT,ARMS
from p03.paired_action_review import store,load
from p03.f_clock import sha
from p02x.resident import FLAGS,head
OUT=ROOT/'work/p03/P03-dev-IROS-paired-01'
def run():
    assert os.environ.get('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False)
    stamp=load(SCHEDULE)
    snapshot=scan(stamp)
    arms={}; issues={};ids=[];data={}
    for i,p,parent,r in snapshot:
        ids.append(dict(i=i,key=p.name,summary=r,path=str(p)))
    store(OUT/'roster.json',ids)
    for i,p,parent,r in snapshot:
        if r.get('technical_error'):issues[p.as_posix()]='unusable branch';continue
        try:
            s=parent['spec']; start=s['phase_tick'];end=start+s['pause_ticks']
            t=parent['stamp']['ticks']
            evt=event_inspect(p,parent,r)
            ref,signals=direct_inspect(p,sha(p.parent/'parent.json'),[t+start,t+end])
            assert evt['available'] and bool(r['success'])==bool(ref['success'])
            out={k:ref.get(k) for k in ('move','arm','steps','completed','stop','success','safety_complete','first_recommit_ms',
                  'first_lift_ms','lift_by_old_1650ms','post_lifts','yaw_end_of_pause_deg','prior_progress_m',
                  'additional_after_first_m','peak_lateral_m','work_J','net_progress_m','peak_force_N','slip_m',
                  'solver_status_non1','requested_deferrals','used_fallback','pause_prefix','parent_sha256')}
            out.update(event_check=evt,route=s['route'],start=start,end=end)
            arms.setdefault(i,{})[p.name]=out
            data[i,p.name]=signals
        except Exception as exc:issues[p.as_posix()]=repr(exc)
    entries=[]
    for i,d in arms.items():
        for name,x in d.items():
            if x['arm']=='original':continue
            label=x['move']+'-original'
            y=d.get(label)
            if not y:continue
            if y['pause_prefix']!=x['pause_prefix'] or y['parent_sha256']!=x['parent_sha256']:
                issues[f'{i}-{name}']='unmatched';continue
            v=differences(data[i,label],data[i,name],x['start'],x['end'])
            entries.append(dict(parent=i,route=x['route'],action=x['move'],method=x['arm'],
               native=[y['success'],x['success']],fresh_command_unload_load=[a['event_check'].get('verified_command_and_load') for a in (y,x)],
               signed_speed_ok=[a['event_check'].get('additional_diagnostic_success') for a in (y,x)],
               same_horizon=all(a['completed'] for a in (y,x)),
               first_difference_ms={k:z['first_since_resume_ms'] for k,z in v.items()},
               pre_pause_max={k:z['pre_pause_delta'] for k,z in v.items()},
               lift_ms=[a['first_lift_ms'] for a in (y,x)],progress_after_lift_m=[a['additional_after_first_m'] for a in (y,x)],
               work_J=[a['work_J'] for a in (y,x)],stops=[a['stop'] for a in (y,x)]))
    store(OUT/'records.json',arms);store(OUT/'paired.json',entries)
    quick=[x for x in entries if x['action']=='quick' and x['method']=='clock']
    groups={}
    for r in ('return','forward','reverse','all'):
        a=[x for x in quick if r=='all' or x['route']==r]
        groups[r]=dict(n=len(a),parents=[x['parent'] for x in a],original=sum(x['native'][0] for x in a),
            clock=sum(x['native'][1] for x in a),clock_verified_pairs=sum(bool(x['fresh_command_unload_load'][1]) for x in a),
            clock_signed_speed=sum(bool(x['signed_speed_ok'][1]) for x in a),common_uninterrupted=sum(x['same_horizon'] for x in a))
    obj=dict(source=head(),schedule=stamp['source'],closed=len(snapshot),observed_at=stamp['updated'],planned=648,
        observed_physics=sum(x['summary'].get('steps',0) for x in ids),new_physics=0,paired=groups,issues=issues,
        retained_failures=True,scope='Interim snapshot by availability. Clock vs original for quick, not pooled across later actions.',
        hashes={f:sha(OUT/f) for f in ('paired.json','roster.json','records.json')},passed=False,**FLAGS)
    store(OUT/'summary.json',obj);print(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False))
if __name__=='__main__':run()
