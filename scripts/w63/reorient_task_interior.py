"""One predetermined B shuttle with a causal interior FR source and existing RR landing authority."""
from pathlib import Path
import sys
import numpy as np

from w62.material.revisit_data import soft_mask
from w62.motion.b0 import RADIUS,resolved_offset
from w62.motion.world import read,save
from w63.ab_physics import acquire,run_one
from w63.ab_target import HALF,SOURCE,TARGET,LOAD_N
from w63.fr_causal_epoch import FlightFootprint
from w63.cd_projection import CurrentChartProjection
from w63.reorient_task import fixed_option
from w63.reorient_task_soft_contact import SOFT_LO,SOFT_HI,soft_witness

ID='reorient-B-interior-source-RR-m630801-s63091-v1'
ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'work/w63/jobs'
WIDTH=2*HALF
INNER_LO=SOFT_LO+WIDTH;INNER_HI=SOFT_HI-WIDTH


class InteriorSource(FlightFootprint):
    """Reject boundary-loaded *candidate sources* without altering any measured force or world body."""
    def __init__(self):
        super().__init__()
        self.excluded=[]
        self.rejecting=False
    def measure(self,t,xyz,fz,yaw,fixed=False):
        xy=np.asarray(xyz)[SOURCE,:2]
        if self.geometry is None and not self.closed:
            inside=bool(np.all(xy>=INNER_LO) and np.all(xy<=INNER_HI))
            if not inside:
                self.source_samples.clear()
                self.previous_t=t
                loaded=bool(soft_mask(xy[None,:])[0] and fz[SOURCE]>=LOAD_N)
                if loaded and not self.rejecting:
                    self.excluded.append(dict(first_s=t,last_s=t,first_xy_m=xy.tolist(),peak_Fz_N=float(fz[SOURCE]),
                                         cause='FR sole centre outside predeclared interior acquisition strip'))
                if loaded:
                    self.excluded[-1]['last_s']=t
                    self.excluded[-1]['peak_Fz_N']=max(self.excluded[-1]['peak_Fz_N'],float(fz[SOURCE]))
                self.rejecting=loaded
                return
            self.rejecting=False
        super().measure(t,xyz,fz,yaw,fixed)
    def public(self,fixed=False):
        target=super().public(fixed)
        if target is not None:target['registration']='native-40ms-interior-sole-union-v1'
        return target
    def score(self):
        result=super().score()
        result['rejected_edge_stances']=list(self.excluded)
        return result


class SoftTargetControl:
    """Issue the enclosed soft-target witness only on an uncommitted RR swing."""
    def _foot_shift(self,t,leg,nominal,mq):
        runner=getattr(self,'w63_runner',None)
        self.reorient_last_witness=None
        if leg!=TARGET or self.w62_mode!=2 or runner is None or self.w62_target_xy is None:
            return super()._foot_shift(t,leg,nominal,mq)
        target=runner.w.registry.public(runner.fixed)
        if target is None:return super()._foot_shift(t,leg,nominal,mq)
        forward=np.array(mq['R'][:2,0],dtype=float,copy=True);forward/=np.linalg.norm(forward)
        frame=np.column_stack((forward,[-forward[1],forward[0]]))
        rectangle=np.asarray(target['rectangles'])
        hit,frac,world=soft_witness(nominal[:2],frame,rectangle,np.asarray(target['xy']))
        self.reorient_last_witness=dict(t=t,nominal_xyz=nominal.tolist(),world_target=target['xy'],
                 positive_chart_and_soft=bool(hit),fraction=float(frac),issued_target=False,
                 allowed_radius_m=RADIUS[:2].tolist())
        if world is not None and frac>=.20:
            self.reorient_last_witness['issued_target']=True
            self.reorient_last_witness['world_targeted_centre']=world.tolist()
            return np.r_[world-nominal[:2],0.],float(self.w62_action[2]),True
        # The choice task explicitly permits the ordinary route. Log a missed
        # targeted swing rather than substituting a different target/extra reach.
        self.reorient_last_witness['reason']='empty_positive_soft_chart' if not hit else 'no_witness_at_20pct'
        return resolved_offset(leg,nominal,mq['R'],0,self.w62_action,None)

    def _start_swing(self,t,leg,data,mq,mission,soft,material_info):
        super()._start_swing(t,leg,data,mq,mission,soft,material_info)
        if self.reorient_last_witness is not None:
            self.applied_trajectories[-1]['soft_command_witness']=self.reorient_last_witness


def jobs(root):
    return [dict(id=ID,lane='B',slots=1,scratch_gib=1.2,ram_gib=2.5,deps=['reorient-BC-geometry-and-route-v1'],
                 argv=[sys.executable,'-m','w63.reorient_task_interior']),
            dict(id='video-'+ID,lane='video',slots=1,cores=1.3,ram_gib=3,gpu_mib=1250,scratch_gib=.15,deps=[ID],
                 argv=[sys.executable,'-m','w63.media',ID])]

def main():
    out=STORE/ID;out.mkdir(exist_ok=True,parents=True)
    # The interior margin is the full planar sole width. A later equal square can
    # overlap a registered source only if their centre difference along both axes
    # is less than a sole width, so positive overlap implies the destination toe is
    # eligible for the same soft strip. This criterion never uses a future RR pose.
    w=acquire(out/'support','B',630801,63091,mixins=(SoftTargetControl,CurrentChartProjection),
              registry_factory=InteriorSource,source_epoch_version='source-flight-interior-v1')
    support=w.joint.physics_steps;prior=w.prefix_sha
    r=run_one(w,out/'query',fixed_option(0),task='choice')
    swings=read(out/'query/b0-swings.json') if (out/'query/b0-swings.json').is_file() else []
    rr=[s for s in swings if s['leg']==TARGET and s['time_s']>=r['query_start_s']-1.e-8]
    actions=[s['soft_command_witness'] for s in rr if 'soft_command_witness' in s]
    save(out/'receipt.json',dict(id=ID,status='development_complete',case='B',specimen=630801,seed=63091,
          assigned_queries=1,source_missing=r['source_missing'],prefix_sha=prior,physical_steps=support+r['query_steps'],
          query_steps=r['query_steps'],query_s=r['query_end_s']-r['query_start_s'],reason=r['reason'],
          causal_interior_bounds_m=[INNER_LO,INNER_HI],qualification='first FR >=1N for 40ms native and all observed sole centres in interior',
          source=r.get('registered_target'),edge_rejections=r['history'].get('rejected_edge_stances'),
          RR_begun=len(rr),RR_target_chart_checks=len(actions),legal_soft_targets_committed=sum(a['issued_target'] for a in actions),
          success=r['success'],route_returned=r.get('route_returned'),home_error_m=r['home_error_m'],
          measured_soft_revisit=r['history'].get('sustained'),achieved_gap_s=r['history'].get('achieved_gap_s'),
          work_J=r['absolute_work_J'],untouched_original_denominator=8,formal_used=0,
          deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))
if __name__=='__main__':main()
