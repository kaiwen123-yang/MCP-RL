"""G2/G3 and pre-registered stop rules. Missing outcomes always stay in the denominator."""
from .resident import DATA,read,PLAN,ROOT,put,head
from .design import PAIRS,SOILS,block
from .storage import check
from .ladder import sha
import json,sys,os
from pathlib import Path
from collections import Counter
import numpy as np

def records(pattern):
    roots=[DATA]
    if os.getenv('P02_SERIES')=='follow':
        from .follow import V1
        roots.append(V1)
    return [read(p) for root in roots for p in sorted((root/'artifacts').glob(pattern+'/*/attempt-*/result.json'))]
def g2():
    rows=records('L4_*')
    same=[r for r in rows if r['target']=='centre']
    valid=[r for r in rows if r.get('xy_error_mm') is not None and r.get('commit') and r['commit']['legal']]
    errors=[np.percentile([r[name] for r in valid],95) if valid else None for name in ('xy_error_mm','time_error_ms')]
    violations=sum(r['hard']['bad_ticks'] for r in rows if r.get('hard'))
    hits=sum(r['passed'] for r in same)
    complete=len(rows)==1440 and len(same)==360 and all(r.get('hard') for r in rows)
    return dict(ok=True,passed=bool(complete and valid and hits>=324 and violations==0 and errors[0]<=10 and errors[1]<=30),
        n=len(rows),denominator=1440,center_denominator=360,center_hits=hits,violation_ticks=violations,
        errors_xy_mm_clock_ms=errors,reasons=dict(Counter(r['reason'] for r in rows)),
        hits_by_target=dict(Counter(r['target'] for r in rows if r['passed'])))

def g3():
    rows=records('L5_noise_*')
    spec=read(PLAN/'endpoints.json')
    scores=[];miss=0
    for j in rows:
        if not j['passed'] or not j.get('returned') or not j['clocks']['common']:
            miss+=1
            scores.append(spec['failure_mm'])
        else:scores.append(j['clocks']['common']['sinkage_mm'])
    sd=float(np.sqrt(np.mean(np.var(np.reshape(scores,(-1,8)),axis=1,ddof=1)))) if len(rows)==64 and not miss else None
    return dict(ok=True,passed=bool(sd is not None and not miss and sd<=spec['minimum_mm']/3
             and read(DATA/'L5_width.json')['passed']),n=len(rows),denominator=64,failed=miss,sd_mm=sd,
             failure_mm=spec['failure_mm'],min_effect_mm=spec['minimum_mm'],scope='TM02 noise floor only')

def route():
    # Archive short window repeated exactly once per candidate. Never attach a
    # future accepted trajectory to a different, rejected counterfactual.
    old=read(ROOT/'results/terrain_memory/p02/offline-20261210/route.json')
    return dict(ok=True,source_sha256=sha(ROOT/'results/terrain_memory/p02/offline-20261210/route.json'),
        old=old['summary'],passed=True,extensions_require_live_fork=True)

def b3():
    from w63.repair.route_event import EventArm
    from w63.cd_projection import CurrentChartProjection
    from w63.ab_physics import acquire,fork_query
    root=DATA/'artifacts/L7_B3';root.mkdir(exist_ok=False,parents=True)
    w=acquire(root/'prefix','A',630801,63091,mixins=(CurrentChartProjection,))
    if w.stop or w.registry.geometry is None:
        return dict(ok=True,passed=False,reason=w.stop or 'no physical source',physics_steps=w.joint.physics_steps)
    result=fork_query(w,root/'event',EventArm('mppi_cpu','hold_last',63091),task='choice',target='dynamic',horizon=24.)
    decisions=[read(p) for p in sorted((root/'event').rglob('decision.json'))]
    from w63.next.route import RouteState,directed
    scored=[]
    for f in sorted((root/'event').rglob('event-result.json')):
        r=read(f)
        a=RouteState(**r['start']);home=w.mission.home
        contrasts={}
        for name,key in [('fixed','short_350ms'),('handover','end')]:
            if not r[key] or (key=='end' and not r['complete']):
                contrasts[name]=None
                continue
            b=RouteState(**r[key])
            # Matched path terms only. Do not impute endpoint work in a short window.
            legacy=(np.linalg.norm(np.asarray(b.xy)-home)-np.linalg.norm(np.asarray(a.xy)-home))/.70
            contrasts[name]=dict(legacy_distance=float(legacy),directed=directed(a,b,home,0.))
        scored.append(dict(id=str(f.parent.relative_to(root)),scores=contrasts,sha256=sha(f)))
    put(root/'event-clocks.json',dict(rows=scored))
    return dict(ok=True,passed=result['success'],physics_steps=w.joint.physics_steps+result['query_steps'],
           decisions=len(decisions),selected=sum(d.get('selected') is not None for d in decisions),
           censored=sum(r.get('masked_or_censored',0) for r in decisions),
           prediction_steps=sum(r['predicted_steps'] for r in decisions),reason=result['reason'],prefix=w.prefix_sha)

def evaluate(soil,index):
    from .shadow import run_quartet
    keys=block(soil,index);out=DATA/'artifacts'/f'L5_{soil}_b{index}'
    out.mkdir(parents=True,exist_ok=False); observations=[]
    for j in range(8):
        quartet=[k for k in keys if k['scenario']==j]
        observations+=run_quartet(quartet[j%4:]+quartet[:j%4],out)
    # A negative physical result is a measurement. Do not stop on a nominal CI.
    complete=len(observations)==32 and all(r['status'] in ('physical_failure','complete') for r in observations)
    return dict(ok=True,passed=complete,n=len(observations),paired_scenarios=len(observations)//4,
                soil=soil,block=index,rows=observations,physics_steps=sum(r['steps'] for r in observations))
if __name__=='__main__':
    if sys.argv[1]=='evaluate': x=evaluate(sys.argv[2],int(sys.argv[4]))
    else:x={'G2':g2,'G3':g3,'B3':b3,'route':route}[sys.argv[1]]()
    print(json.dumps(x,allow_nan=False))
