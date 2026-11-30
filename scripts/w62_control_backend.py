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
    return type('W62FixedB3', tuple(components+[B3]), {})(model,data,feet,base,out,config)
