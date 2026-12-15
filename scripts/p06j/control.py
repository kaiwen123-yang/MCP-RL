"""New force reader in the original legal high-level policy and WBC pathway."""
import numpy as np
from p04 import closed_permission as permit,closed_joint as joint,closed_transfer as split,closed_native as cl
from p04 import xdr_world as x
from p03.f_clock import require
from .plan import ARMS
from . import reader

class Combined(permit.Permission):
    def _update_schedule(self,t,*args):
        old=self.last_liftoff
        result=super()._update_schedule(t,*args)
        if self.feedback_active and not self.r2_blocked and old!=self.last_liftoff:
            self.j6_lifts+=1
        return result

    def _redistribute(self,forces,mq,active,required=None):
        f,wrench=super()._redistribute(forces,mq,active,required)
        if (not self.feedback_active or self.r2_blocked or not self.j6_later or
            self.j6_lifts<2 or self.w62_mode not in (0,2) or not self.w59_pair_applicable or
            self.transfer_start is None or not self.ready):
            return f,wrench
        pair=np.array([i for i in range(4) if i not in self.next_pair],int)
        if not (np.array_equal(pair,self.preference_pair) and tuple(pair) in ((0,3),(1,2)) and
                (active&self.measured&self.confirmed&self.load_bearing)[pair].all()):return f,wrench
        k=self.start_tick-self.origin
        require(self.ready_mask[k] and self.engine.last['forecast_tick']==self.start_tick,'stale transfer')
        pred=self.outputs['median'][k].astype(float)
        bw=self.mass*9.81;floor=self.cfg['contact_events']['load_on_bodyweight_fraction']*bw
        changed,details=split.targets(f,pair,pred,self.w62_upper,self.cfg['force_pyramid_slope'],bw,floor)
        raw,low,high,delta=details
        # Retain the original preload, cone and all upper limits. Only tighten the correction.
        if not delta:return f,wrench
        low=max(low,-.01*bw);high=min(high,.01*bw);delta=min(high,max(low,raw))
        if hasattr(self,'j6_cap'):
            cap=self.j6_cap(pair,delta)
            require(0.<cap<=.01*bw,'only tighten transfer')
            low=max(low,-cap);high=min(high,cap);delta=min(high,max(low,raw))
        new=f.copy();new[pair,2]+=[delta,-delta]
        base=np.maximum(floor,np.max(abs(new[pair,:2]),axis=1)/self.cfg['force_pyramid_slope'])
        if np.any(new[pair,2]<base) or np.any(new[pair,2]>np.asarray(self.w62_upper)[pair]):return f,wrench
        require(abs(new[pair,2].sum()-f[pair,2].sum())<1e-10,'late resultant')
        for key in ('eligible','fresh','nonzero'):self.transfer_counts[key]+=1
        self.transfer_pending=dict(tick=self.start_tick,pair=pair,estimated=pred[pair].copy(),
            old=f[pair,2].copy(),new=new[pair,2].copy(),details=(raw,low,high,delta))
        self.j6_late_rows.append([self.start_tick,self.j6_lifts,self.w62_mode,*pair,delta])
        return new,wrench

def configure(w,spec,card,arm,tr,a,b):
    from .strict import accept
    w.p06j_accept=accept
    method,profile,later=ARMS[arm]
    joint.ARMS[arm]=('ppo','median_z',method,True,False)
    w.p06j_method=method;w.p06j_profile=profile;w.p06j_parent=spec['parent']
    w.p06j_reader=reader.create
    c=w.ctl;c.j6_lifts=0;c.j6_later=later;c.j6_late_rows=[]
    joint.configure(w,spec,card,arm,tr,a,b)
    c.live_permission=True;c.permissions=[]
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    c=w.ctl
    summary=c.engine.finish(w.out)
    result=x.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    from .strict import verify
    result['prewrite_refusal']=verify(w.out,doc,w.model,ctrl)
    if result['prewrite_refusal']:
        require(not result['success'] and not doc['completed'] and result['hard_verified'],'invalid refusal classification')
    from .audit import verify_inputs
    evidence=verify_inputs(w,doc)
    result.update(clock_audit=evidence,online=summary,late_rule='bounded-j6' if c.j6_later else None,late_rows=c.j6_late_rows,
        late_count=len(c.j6_late_rows),release_tick=doc['window'][1])
    result['transfer']['scope']='Original hold. Only later also applies <=1% BW to the reference after two lifts while a native transfer is active.'
    return result
