"""Paired study of legally forming the history, then using it in the remaining control interval."""
import numpy as np

from w61.mpc.proposal import finite_proposal
from w62.motion.b0 import TRANSFER,action_map,resolved_offset


class RevisitProposal:
    def __init__(self,theta,bank,seed,confidence,trial_start,case,regime,protocol):
        self.weights=np.asarray(theta).reshape(4,4)
        self.bank=bank
        self.rng=np.random.default_rng(seed)
        self.cal=confidence if confidence is not None else 40.
        self.log=[]
        self.armed=False
        self.trial_start=trial_start
        self.case,self.regime=case,regime
        self.key=tuple(protocol['world_key'])
        self.source=protocol['source_leg']
        self.target=protocol['target_leg']
        self.gap=protocol['predeclared_gap_s'][regime]

    def __call__(self,ctl,t,mission,mq,grf,mask):
        bank=self.bank
        h=ctl.w62_observer.history(self.key)
        source_t=h['source_load_time_s']
        released=h['release_time_s']
        available=(h['last_owner']==self.source and not h['loaded'] and source_t is not None
                   and source_t>=self.trial_start-1.e-8 and released is not None and released>=source_t
                   and self.gap[0] <= t-released < self.gap[1])
        switched=bool(available and not self.armed)
        self.armed=self.armed or available
        common=dict(time_s=float(t),regime=self.regime,case=self.case,key=list(self.key),
            measured_source_t=source_t,measured_release_t=released,last_owner=h['last_owner'],
            source_record=h['source_load_event_id'],release_record=h['release_event_id'],
            planner_enabled=bool(self.armed),new_activation=switched)
        if not self.armed:
            self.log.append(dict(**common,mode=2,action=TRANSFER.tolist(),source='fixed B0 acquisition',evaluated_candidates=0))
            return 2,TRANSFER.copy()

        pair=np.asarray(ctl.next_pair,dtype=int)
        target_leg=self.target if self.target in pair else int(pair[0])
        def endpoint(leg,delay):
            nominal=ctl.model_data_root+mq['R']@ctl.nominal_feet_body[leg]
            nominal[:2]+=(.35+delay)*mission.v[:2]+.04*(mq['com_velocity'][:2]-mission.v[:2])
            nominal[2]=ctl.radius[leg]
            return nominal
        reference=endpoint(target_leg,TRANSFER[3])
        prior=bank.response(reference[:2],.0006,.06,target_leg,at=bank.time+.15)
        weight=grf[:,2].sum()/4
        cond=np.array([1.,float(mission.v[0])/.25,prior['residual_m']/.001,
                       np.clip((prior['force_N']-weight)/40.,-2.,2.)])
        modes=np.flatnonzero(mask)
        means=np.broadcast_to(.55*np.tanh(self.weights@cond),(len(modes),4)).copy()
        def residual(z):
            response=np.zeros((*z.shape[:2],14))
            velocity=float(mission.v[0])
            for m,mode in enumerate(modes):
                for j,raw in enumerate(z[m]):
                    a=action_map(int(mode),raw)
                    for idx,leg in enumerate(pair):
                        nominal=endpoint(leg,a[3])
                        if mode==1:
                            shift=np.zeros(3);apex=0.;xy=mq['feet'][leg,:2]
                        else:
                            shift,apex,_=resolved_offset(leg,nominal,mq['R'],int(mode),a,ctl.w62_target_xy)
                            xy=nominal[:2]+shift[:2]
                        view=bank.response(xy,.0006,a[3],leg,at=bank.time+.15)
                        later=bank.response(xy,.0006,a[3],leg,at=bank.time+.35)
                        is_target=(leg==self.target and np.linalg.norm(nominal[:2]-ctl.w62_target_xy)<.065)
                        response[m,j,idx*7:(idx+1)*7]=[(shift[0]-.065*velocity)/.022,
                            .22*shift[1]/.015,.15*apex/.004,.4*(view['force_N']-weight)/max(40.,self.cal),
                            .22*(view['residual_m']-later['residual_m'])/.0002,
                            .35*abs(velocity)/.25 if mode==1 else 0.,
                            .45*np.linalg.norm(xy-ctl.w62_target_xy)/.022 if is_target else 0.]
            return response/np.sqrt(2.)
        noise=self.rng.normal(size=(2,len(modes),6,4))
        sol=finite_proposal(means,residual,noise)
        best=int(modes[sol['mode']]);action=action_map(best,sol['z'])
        self.log.append(dict(**common,source='adapted A/C',mode=best,mode_ids=modes.tolist(),action=action.tolist(),
            planned_pair=pair.tolist(),candidate_cost=sol['per_mode_cost'].tolist(),
            evaluated_candidates=sol['evaluated_candidates'],belief=prior))
        return best,action
