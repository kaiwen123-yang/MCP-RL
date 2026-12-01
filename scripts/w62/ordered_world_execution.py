"""Three measured W61 world primitives on the identical W62 physical ground."""
import importlib.util
import json
import os
from pathlib import Path


def install(binding, out):
    from s1_go2_joint_material import JointMaterial
    from tm02.s1_contact import Ground

    spec = importlib.util.spec_from_file_location('w62_exact_world_primitives',binding['ordered_world'])
    vector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vector)
    calls = {}
    def use(cls, name, implementation):
        def first(self, *args, **kwargs):
            result = implementation(self, *args, **kwargs)
            setattr(cls,name,implementation)
            calls[cls.__name__+'.'+name]=implementation.__name__
            if len(calls)==3:
                path=out/'w62-world-vector.json'
                data=dict(lease=os.environ['W62_M1_LEASE'],pid=os.getpid(),
                          implementation=binding['id'],world_source_sha256=binding['ordered_world_sha256'],
                          collector_sha256=binding['collector_sha256'],completed_first_calls=calls)
                tmp=path.with_suffix('.writing')
                tmp.write_text(json.dumps(data,indent=2)+'\n')
                tmp.replace(path)
            return result
        setattr(cls,name,first)
    use(JointMaterial,'kinematics',vector.fast_kinematics)
    use(Ground,'footprint',vector.footprint)
    use(Ground,'step',vector.world_wrapper(Ground.step))
