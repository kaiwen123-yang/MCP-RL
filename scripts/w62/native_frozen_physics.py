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
    recording=registration['foot_recording']
    runpy.run_path(recording['loader'])['install'](recording['source'])
    binding=registration['physics']
    receipt=dict(implementation=registration['id'],binary=binding['binary'],binary_sha256=binding['binary_sha256'],
                 launcher_sha256=registration['entry_sha256'],lease=lease,frozen_runtime=str(runtime))
    runpy.run_path(binding['m1_loader'])['install'](binding,receipt)
    attach=PolicyMaterial.attach
    recorder=None
    def attach_world(self,model,data,feet,allowed,out,native_model):
        nonlocal recorder
        maps=registration['reference_intermediates']
        runpy.run_path(maps['source'])['install'](maps,Path(out))
        contact=registration['contact_classification']
        runpy.run_path(contact['source'])['install'](contact,Path(out))
        vector=dict(binding,id=registration['id'],collector_sha256=route['native_runtime_sha256'])
        runpy.run_path(binding['ordered_world_loader'])['install'](vector,Path(out))
        storage=registration['material_archive']
        recorder=runpy.run_path(storage['gpu_material_writer'])['install'](storage,Path(out))
        result=attach(self,model,data,feet,allowed,out,native_model)
        native_finish=self.finish
        def finish(result):
            recorder.drain()
            flush=self.flush
            def last_flush():
                flush()
                recorder.drain()
            self.flush=last_flush
            try:
                return native_finish(result)
            finally:
                self.flush=flush
        self.finish=finish
        record=dict(implementation=registration['id'],pid=os.getpid(),lease=lease,evaluator=route,
                    arguments=arguments,material_archive=storage['id'],foot_source_sha256=registration['foot_recording']['sha256'],raw_directory=str(out),observer_mode=getattr(self.observer,'mode',None),
                    m1_sha256=binding['binary_sha256'],world_sha256=binding['ordered_world_sha256'])
        proof=Path(out)/'w62-frozen-physics.json'
        tmp=proof.with_suffix('.writing');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(proof)
        return result
    PolicyMaterial.attach=attach_world
    sys.argv=[str(entry),*arguments]
    try:
        runpy.run_path(str(entry),run_name='__main__')
    finally:
        if recorder is not None:
            recorder.worker.shutdown(wait=True)
            recorder.drain()


if __name__=='__main__':
    main()
