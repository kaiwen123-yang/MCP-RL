"""Freeze the single-core comparison path; it reuses the current exact CPU image."""
import json,shutil,sys
from pathlib import Path
from column_build import ROOT,HERE,W,digest
from register import save
def make():
    directory=W/'vector';directory.mkdir(exist_ok=True)
    base=(HERE/'physics.py').read_text()
    # Source functions are combined into the one immutable imported module.
    base=base[:base.index('\ndef install():')]
    (directory/'physics.py').write_text(base+'\n'+(HERE/'grouped_world.py').read_text()+'\n'+(HERE/'ordered_world.py').read_text())
    (directory/'entry.py').write_bytes((HERE/'entry.py').read_bytes())
    old=json.loads((W/'build/identity.json').read_bytes())
    config=dict(old,physics_sha256=digest(directory/'physics.py'),entry_sha256=digest(directory/'entry.py'),column_workers=1,
        python_sources={str(p.relative_to(ROOT)):digest(p) for p in (HERE/'physics.py',HERE/'grouped_world.py',HERE/'ordered_world.py',HERE/'entry.py')})
    save(directory/'identity.json',config)
    return directory
def replay():
    v=make()
    import world_replay as test
    # Replay the real world step as well as its reference law/footprint.
    import importlib.util
    spec=importlib.util.spec_from_file_location('vector_impl',v/'physics.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    original=test.make
    from types import MethodType
    from tm02.s1_contact import Ground
    step=mod.world_wrapper(Ground.step)
    def create(rows,fast):
        ground=original(rows,False)
        if fast:
            ground.law.step=MethodType(mod.grouped_step,ground.law)
            ground.footprint=MethodType(mod.footprint,ground)
            ground.step=MethodType(step,ground)
        return ground
    test.make=create;test.WORK=v
    for case in ('A','B'):test.run(case)
if __name__=='__main__':replay()
