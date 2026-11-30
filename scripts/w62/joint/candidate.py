"""Use support-only c and world-cell z in B0 topology proposals; execute each through common X."""
import numpy as np

from w61.mpc.proposal import finite_proposal
from w62.material.belief import SpectrumPrior, fit, replay
from w62.motion.b0 import action_map, resolved_offset


class CausalUpdates:
    def update(self,t,data,mission,contact,grf,soft,material_info,replan=False):
        bank=getattr(self,'query_belief',None)
        if bank is not None and t+1e-8>=self.next_belief_sample:
            bottom=material_info['force_boundary_bottom']
            bank.observe(dict(dt=.008,soft=np.array(soft),xy=bottom[:,:2],bottom=bottom[:,2],fz=grf[:,2]))
            self.next_belief_sample+=.008
        return super().update(t,data,mission,contact,grf,soft,material_info,replan)


def adapt(weights,theta,raw):
    rows=[dict(row,dt=.008) for row in raw[3::4]]
    first=next((i for i,r in enumerate(rows) if np.any(r['soft']&(r['fz']>1))),None)
    prior=SpectrumPrior(weights,6111)
    if first is not None:
        split=first+max(1,2*(len(rows)-first)//3)
        bank,idn=fit(prior,rows[:split],theta=theta,steps=2)
        pred=[];actual=[]
        for r in rows[split:]:
            f,_,_=bank.observe(r);pred.extend(f[r['soft']]);actual.extend(r['fz'][r['soft']])
        rmse=float(np.sqrt(np.mean((np.asarray(pred)-actual)**2))) if actual else None
        idn.update(calibration_samples=len(actual),calibration_rmse_N=rmse,fit_frames=split)
    else:
        c=prior.normal_spectrum(.6*np.tanh(theta[:3]))
        _,_,_,bank=replay(c,prior.tau,rows)
        idn=dict(coefficients_MPa=c.tolist(),calibration_samples=0,calibration_rmse_N=None,fit_frames=0)
    return bank,idn


class Proposal:
    def __init__(self,theta,bank,seed,confidence):
        self.weights=theta.reshape(4,4)
        self.bank=bank
        self.rng=np.random.default_rng(seed)
        self.log=[]
        self.cal=confidence if confidence is not None else 40.

    def __call__(self,ctl,t,mission,mq,grf,mask):
        bank=self.bank
        # Project the nominal hind foot at the committed speed; earlier realized cells are the only material input.
        foot=3
        xy=mq['feet'][foot].copy()
        xy[:2]+=.20*mission.v[:2]
        base=bank.response(xy[:2],.0006,.06,foot,at=bank.time+.15)
        cond=np.array([1.,float(mission.v[0])/.25,base['residual_m']/.001,
                       np.clip((base['force_N']-grf[:,2].sum()/4)/40.,-2.,2.)])
        modes=np.flatnonzero(mask)
        means=np.broadcast_to(.55*np.tanh(self.weights@cond),(len(modes),4)).copy()
        def residual(z):
            out=np.zeros((*z.shape[:2],7))
            for m,mode in enumerate(modes):
                for j,raw in enumerate(z[m]):
                    a=action_map(int(mode),raw)
                    if mode!=1:
                        shift,apex,_=resolved_offset(foot,xy,mq['R'],int(mode),a,ctl.w62_target_xy)
                        duration=a[3];pos=xy[:2]+shift[:2]
                    else:
                        shift=np.zeros(3);apex=0.;duration=a[0];pos=xy[:2]
                    h=bank.response(pos,.0006,max(.002,duration),foot,at=bank.time+.15)
                    # Both a delayed reload and subsequent recovery enter the model under the same candidate.
                    later=bank.response(pos,.0006,max(.002,duration),foot,at=bank.time+.35)
                    risk=(h['force_N']-grf[:,2].sum()/4)/max(40.,self.cal)
                    velocity=float(mission.v[0])
                    out[m,j]=[(shift[0]-.065*velocity)/.022,
                        .22*shift[1]/.015,.15*apex/.004,.4*risk,
                        .22*(h['residual_m']-later['residual_m'])/.0002,
                        .35*abs(velocity)/.25 if mode==1 else 0.,
                        .22*np.linalg.norm(pos-ctl.w62_target_xy)/.1 if h['cross_fraction'] else 0.]
            return out
        noise=self.rng.normal(size=(2,len(modes),6,4))
        solve=finite_proposal(means,residual,noise)
        best=int(modes[solve['mode']]);a=action_map(best,solve['z'])
        self.log.append(dict(time_s=t,mode=best,action=a.tolist(),mode_ids=modes.tolist(),
            per_mode_cost=solve['per_mode_cost'].tolist(),candidates=solve['evaluated_candidates'],
            c_MPa=bank.c.tolist(),observed_cells=len(bank.cells),cross_fraction=base['cross_fraction'],
            residual_m=base['residual_m'],predicted_force_N=base['force_N'],confidence_rmse_N=self.cal))
        return best,a
