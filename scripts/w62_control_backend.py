"""Controller entry point selected by each frozen W62 original-task identity."""
from s1_w59_f_backend import FController as B3
from w62_reduced import ReducedControl


def FController(model, data, feet, base, out, config):
    role = config['w62']['controller']
    if role == 'reduced':
        components = [ReducedControl]
    else:
        from w62_common import CommonForceControl
        components = [CommonForceControl]
    d=config['w62'].get('d_method')
    if d is not None and d!='base':
        from w62_task_dynamics import TaskDynamics
        components.insert(0,TaskDynamics)
    gait=config['w62'].get('gait')
    if gait=='library':
        from w62.motion.b0 import FootprintB0
        components.insert(0,FootprintB0)
    elif gait=='b1_material':
        from w62.motion.material_orbit import MaterialOrbit
        components.insert(0,MaterialOrbit)
    if config['w62'].get('perturbation',{}).get('command_delay_ticks'):
        from w62_perturbation import AppliedCommand
        components.insert(0,AppliedCommand)
    return type('W62FixedB3', tuple(components+[B3]), {})(model,data,feet,base,out,config)
