"""Original W63 D queue/nominal qualification with per-stage timing only."""
import time
from w63.cd_control import FController as D
from w63 import reorient_perf_profile as p

class FController(D):
    def update(self,t,*args,**kwargs):
        p.tick(t)
        with p.timed('control.update_inclusive'):return super().update(t,*args,**kwargs)

    def model_quantities(self,*a,**kw):
        with p.timed('dynamics_and_jacobians'):return super().model_quantities(*a,**kw)

    def replan(self,*a,**kw):
        with p.timed('mpc.replan_inclusive'):return super().replan(*a,**kw)

    def _redistribute(self,*a,**kw):
        with p.qp_scope('allocation'),p.timed('allocation.redistribute_inclusive'):
            return super()._redistribute(*a,**kw)

    def _solve(self,P,q,A,l,u,kind,t,warm=None):
        with p.qp_scope(kind),p.timed(kind+'.original_full_qp_call'):
            return super()._solve(P,q,A,l,u,kind,t,warm)

    def wbc(self,*a,**kw):
        with p.timed('wbc.total_inclusive'):return super().wbc(*a,**kw)

    def flush(self,*a,**kw):
        with p.timed('record.controller_flush_inclusive'):return super().flush(*a,**kw)

    def _time(self,key,w,c):
        p.emit('controller.'+key,int((time.perf_counter()-w)*1e9),int((time.process_time()-c)*1e9))
        return super()._time(key,w,c)
