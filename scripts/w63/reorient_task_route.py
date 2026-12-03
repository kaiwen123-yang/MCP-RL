"""Two predeclared complete A/B shuttles under a new directed-route controller."""
from pathlib import Path
import json
import os
import sys
import traceback
import numpy as np

from w62.motion.world import read,save
from w63.ab_physics import acquire, fork_query, run_one
from w63.cd_projection import CurrentChartProjection
from w63.fr_causal_epoch import FlightFootprint,VERSION
from w63.reorient_task import DirectedRoute,fixed_option,NAMES

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'work/w63/jobs'
HORIZON=.35


def model_response(w,out,mode,c,route):
    child=os.fork()
    if child==0:
        try:
            start=float(w.data.time)
            current=np.asarray(c['body_xy']).copy()
            attained=float(c['progress_m'])
            incoming=c['phase']=='return'
            observer=w.joint.observer
            if observer.time<start-1e-10:
                observer.observe(start,w.joint.force_boundary_bottom,w.joint.velocity)
            w.joint.ground=observer.ground.clone()
            w.joint.ground.prediction_steps=None
            w.joint.full_recording=False
            w.joint.ground.domain_exit=None
            w.data.qacc_warmstart[:]=0.
            w.data.qfrc_applied[:]=0.
            w.data.xfrc_applied[:]=0.
            r=run_one(w,out,fixed_option(mode),horizon=HORIZON)
            remaining0=route.remaining(current,incoming,attained)
            remaining1=route.remaining(w.data.qpos[:2],w.mission.phase=='return',max(attained,r['progress_m']))
            elapsed=r['query_end_s']-r['query_start_s']
            terms=dict(work=r['absolute_work_J']/400.,slip=r['slip_m']/.5,
                       time=elapsed/24.,route=(remaining1-remaining0)/route.length)
            save(out/'directed-prediction.json',dict(mode=mode,score=sum(terms.values()),terms=terms,
                begin_xy_m=current,end_xy_m=w.data.qpos[:2].copy(),begin_remaining_m=remaining0,
                end_remaining_m=remaining1,phase_begin=c['phase'],phase_end=w.mission.phase,
                simulated_steps=r['query_steps'],reason=r['reason'],hard_stop=r.get('physical_termination'),
                completed_horizon=r.get('completed_query_window',False),source='causal published M1 observer clone'))
            os._exit(0)
        except BaseException:
            (out.parent/(out.name+'-error.txt')).write_text(traceback.format_exc())
            os._exit(1)
    _,status=os.waitpid(child,0)
    if os.waitstatus_to_exitcode(status):raise RuntimeError(f'Candidate model failed; see {out}-error.txt')
    return read(out/'directed-prediction.json')


class TwoPhasePlanner:
    """At the first issued decision in each phase compare all currently legal options."""
    def bind(self,w):
        self.w=w;self.route=DirectedRoute(w.mission.home,w.protocol['far_progress_min_m'])
        self.phases={};self.pending=None;self.start_index=0
        self.folder=w.out/'route-choices';self.folder.mkdir()

    def __call__(self,c):
        returning=c['phase']=='return'
        phase='return' if returning else 'outbound'
        events=self.w.ctl.w63_runner.events
        if phase not in self.phases:
            d=self.folder/phase;d.mkdir()
            predictors=[]
            for m in np.flatnonzero(c['mask']):
                predictors.append(model_response(self.w,d/NAMES[m],int(m),c,self.route))
            valid=[r for r in predictors if r['completed_horizon'] and not r['hard_stop']]
            chosen=min(valid,key=lambda r:(r['score'],r['mode']))['mode'] if valid else 0
            self.phases[phase]=dict(at=c['t'],initial_legal=np.asarray(c['mask']).tolist(),
                                    chosen=chosen,model=predictors,all_incomplete=not valid)
            save(d/'choice.json',self.phases[phase])
            self.pending=fixed_option(chosen);self.pending.bind(self.w)
        return self.pending(c)

    def finish(self,r):
        r['directed_route']=dict(phase_choices=self.phases,route_m=self.route.length,
                  terminal_remaining_m=self.route.remaining(self.w.data.qpos[:2],self.w.mission.phase=='return',r['progress_m']),
                  final_home_error_m=r['home_error_m'],model_steps=sum(v['simulated_steps'] for row in self.phases.values() for v in row['model']))


def jobs(root):
    return [dict(id='reorient-C-directed-shuttle-'+case,lane='C',slots=1,scratch_gib=2.,ram_gib=2.5,
              deps=['reorient-BC-geometry-and-route-v1'],argv=[sys.executable,'-u','-m','w63.reorient_task_route',case])
            for case in 'AB']


def main(case):
    name='reorient-C-directed-shuttle-'+case
    out=STORE/name;out.mkdir(exist_ok=True,parents=True)
    w=acquire(out/'support',case,630801,63091,mixins=(CurrentChartProjection,),registry_factory=FlightFootprint,
              source_epoch_version=VERSION+'-directed-route-2phase-v1')
    # The same live source physically supplies both branches; restore its COW parent on every return.
    evidence={}
    for label,policy in [('nominal',fixed_option(0)),('directed',TwoPhasePlanner())]:
        r=fork_query(w,out/label,policy)
        evidence[label]={k:r.get(k) for k in ['query_steps','query_start_s','query_end_s','success','reason','source_missing',
                        'physical_termination','progress_m','home_error_m','absolute_work_J','slip_m','directed_route']}
        save(out/'running.json',dict(prefix=w.prefix_sha,branches=evidence))
    save(out/'receipt.json',dict(id=name,material=630801,seed=63091,case=case,source_prefix=w.prefix_sha,
          registration='first A and B registered P2 development scene, all outcomes retained',
          status='development_complete',assigned=2,real_queries=sum(row['query_steps']>0 for row in evidence.values()),
          physical_steps=w.joint.physics_steps+sum(row['query_steps'] for row in evidence.values()),branches=evidence,
          prediction_steps=(evidence['directed'].get('directed_route') or {}).get('model_steps',0),
          formal_used=0,formal_pairs=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
if __name__=='__main__':main(sys.argv[1])
