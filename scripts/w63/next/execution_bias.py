"""S1 R2 candidate. Causal bias correction only, on the original D2 base WBC."""
import numpy as np
from w63.cd_control import FController as D2, QueuedPort
from s1_w54_f_r52_backend import ControllerNumericalFailure


def bias_command(mapped, estimate, initial):
    return mapped if initial else mapped-estimate


def estimate_bias(applied_previous, committed_previous):
    return applied_previous-committed_previous


class FController(D2):
    """The command delay is still applied by the plant. Only prior telemetry informs issue."""
    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        initial=mission.phase=='initial_stand'
        perturb=self.cfg['w62']['perturbation']
        self.pending_prediction=not initial and bool(perturb.get('command_delay_ticks',0))
        if self.previous_nominal is not None:
            sensed=estimate_bias(data.ctrl,self.previous_nominal)
            self.bias_uncertainty=np.maximum(abs(sensed-self.bias_hat),.95*self.bias_uncertainty)
            self.bias_hat=sensed.copy()
        # Skip only the coupled D2 port, keeping Ahead's recording and the native
        # base settings queue=False, transient=False (no prediction or brake).
        mapped=super(QueuedPort,self).update(t,data,mission,contact,grf,soft,material_info,replan)
        issued=bias_command(mapped,self.bias_hat,initial)
        committed=self.pending_command if self.pending_prediction else issued
        self.pending_command=issued.copy()
        self.previous_nominal=committed.copy()
        applied=committed+(0. if initial else np.asarray(perturb.get('position_bias_rad',np.zeros(12))))
        self.port_records.append((t,mapped.copy(),issued.copy(),committed.copy(),applied.copy(),self.bias_hat.copy()))
        return applied

    def _redistribute(self,forces,mq,active,required=None):
        try:
            return super()._redistribute(forces,mq,active,required)
        except ControllerNumericalFailure as exc:
            # Preserve the actual failed allocation before unwinding. Do not solve it again.
            frame=exc.__traceback__
            while frame.tb_next:
                frame=frame.tb_next
            if frame.tb_frame.f_code.co_name=='allocate':
                v=frame.tb_frame.f_locals
                save={k:v[k] for k in ('P','q','lo','hi','G','desired','weights','preference','lower','upper','weight_N','mu')}
                np.savez_compressed(self.record_dir/'failed-allocation.npz',time_s=self.observed_time,
                  A=v['A'].toarray(),iterations=v['sol'].info.iter,status=v['sol'].info.status,**save)
            raise
