"""Install one frozen physical perturbation, outside controller estimation."""
import numpy as np


def install_perturbation(spec):
    from s1_go2_r11_policy import PolicyMaterial
    attach=PolicyMaterial.attach
    before=PolicyMaterial.before_physics
    def attach_perturbed(self,model,data,feet,allowed,out,prediction_model):
        ret=attach(self,model,data,feet,allowed,out,prediction_model)
        self.w62_floor=model.geom('floor').id
        self.w62_base=model.body('trunk').id
        self.w62_delay_command=None
        return ret
    def step(self,dt,phase):
        if not before(self,dt,phase): return False
        # Apply unmodelled vertical load and moment at its declared offset; no direct policy input.
        if phase!='initial_stand':
            if 'hanging_mass_kg' in spec:
                w=np.array([0.,0.,-9.81*spec['hanging_mass_kg']])
                lever=self.data.xmat[self.w62_base].reshape(3,3)@spec['load_offset_body_m']
                self.data.xfrc_applied[self.w62_base,:3]+=w
                self.data.xfrc_applied[self.w62_base,3:]+=np.cross(lever,w)
            if 'floor_friction' in spec:
                self.model.geom_friction[self.w62_floor,0]=spec['floor_friction']
                self.model.geom_friction[self.feet,0]=spec['floor_friction']
        return True
    PolicyMaterial.attach=attach_perturbed
    PolicyMaterial.before_physics=step


class AppliedCommand:
    def update(self,*args,**kwargs):
        command=super().update(*args,**kwargs)
        mission=args[2];spec=self.cfg['w62']['perturbation']
        if mission.phase=='initial_stand':
            self.w62_delay=command.copy()
            return command
        applied=command
        if spec.get('command_delay_ticks')==1:
            applied=self.w62_delay
            self.w62_delay=command.copy()
        return applied+np.asarray(spec.get('position_bias_rad',np.zeros(12)))
