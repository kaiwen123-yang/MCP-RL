"""Reject any exact inverse command outside the actuator's original input box before dispatch."""
import numpy as np
from s1_w54_f_r52_backend import ControllerNumericalFailure
from w63.next.execution_bias import FController as BiasPort

def admissible(issued,box):
    return bool(np.all(issued>=box[:,0]) and np.all(issued<=box[:,1]))

class FController(BiasPort):
    def update(self,t,data,mission,contact,grf,soft,material_info=None,replan=False):
        action=super().update(t,data,mission,contact,grf,soft,material_info,replan)
        issued=self.pending_command
        if not admissible(issued,self.model.actuator_ctrlrange):
            _,mapped,request,committed,_,estimate=self.port_records.pop()
            np.savez_compressed(self.record_dir/'rejected-bias-command.npz',time_s=t,mapped=mapped,issued=request,
                committed=committed,bias_estimate=estimate,input_box=self.model.actuator_ctrlrange)
            raise ControllerNumericalFailure(f'Unrealizable bias-compensated command at {t:.6f} s')
        return action
