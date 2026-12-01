"""Apply the three shared world primitives and exact M1 at native material attachment."""
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    directory=Path(__file__).resolve().parent
    registration=json.loads((directory/'implementation.json').read_bytes())
    lease,entry,*arguments=sys.argv[1:]
    entry=Path(entry).resolve()
    route=registration['routes'][str(entry)]
    runtime=Path(route['runtime'])
    paths=[runtime/'scripts',runtime/'scripts/w61/learning',runtime/'src',runtime/'work/upstreams/mujoco_mpc/python']
    sys.path[:0]=map(str,paths)
    os.chdir(runtime)
    os.environ['W62_M1_LEASE']=lease
    from s1_go2_r11_policy import PolicyMaterial
    binding=registration['physics']
    receipt=dict(implementation=registration['id'],binary=binding['binary'],binary_sha256=binding['binary_sha256'],
                 launcher_sha256=registration['entry_sha256'],lease=lease,frozen_runtime=str(runtime))
    runpy.run_path(binding['m1_loader'])['install'](binding,receipt)
    attach=PolicyMaterial.attach
    def attach_world(self,model,data,feet,allowed,out,native_model):
        vector=dict(binding,id=registration['id'],collector_sha256=route['native_runtime_sha256'])
        runpy.run_path(binding['ordered_world_loader'])['install'](vector,Path(out))
        result=attach(self,model,data,feet,allowed,out,native_model)
        record=dict(implementation=registration['id'],pid=os.getpid(),lease=lease,evaluator=route,
                    arguments=arguments,observer_mode=getattr(self.observer,'mode',None),
                    m1_sha256=binding['binary_sha256'],world_sha256=binding['ordered_world_sha256'])
        proof=Path(out)/'w62-frozen-physics.json'
        tmp=proof.with_suffix('.writing');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(proof)
        return result
    PolicyMaterial.attach=attach_world
    sys.argv=[str(entry),*arguments]
    runpy.run_path(str(entry),run_name='__main__')


if __name__=='__main__':
    main()
