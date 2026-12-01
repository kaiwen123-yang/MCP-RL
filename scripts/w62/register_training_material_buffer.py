"""Use the existing exact native foot/cell recorder in newly selected E world processes."""
import fcntl
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from w62.register_m1_sampling import ROOT, ROLLOUT, POOL, read, write, digest, stamp


def main():
    ops=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations'
    registration=read(ops/'native-frozen-physics/registration.json')
    source=registration['foot_recording']
    contact=registration['contact_classification']
    maps=registration['reference_intermediates']
    if digest(Path(maps['source']).read_bytes())!=maps['sha256']:
        raise ValueError('Original constitutive map caching source changed')
    if digest(Path(contact['source']).read_bytes())!=contact['sha256']:
        raise ValueError('Registered geometry classification source changed')
    for key,hash_key in (('source','sha256'),('loader','loader_sha256')):
        if digest(Path(source[key]).read_bytes())!=source[hash_key]:
            raise ValueError('Registered material recorder source changed')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    launcher=subprocess.check_output(['git','show',commit+':scripts/w62/m1_execution.py'],cwd=ROOT)
    with (POOL/'admission.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        r=read(ROLLOUT);old=r['implementation']
        if old.get('material_recording')==source and old.get('contact_classification')==contact and old.get('reference_intermediates')==maps and old['launcher_sha256']==digest(launcher):
            print(old['id']); return
        identity=digest(json.dumps([old['id'],source,contact,maps,digest(launcher)],sort_keys=True).encode())[:20]
        folder=ROOT/'work/w62/production'/('w62-material-buffer-'+identity)
        impl=dict(old,id=folder.name,source_commit=commit,launcher=str(folder/'m1_execution.py'),
                  launcher_sha256=digest(launcher),material_recording=source,contact_classification=contact,reference_intermediates=maps)
        if not folder.exists():
            with TemporaryDirectory(dir=folder.parent) as scratch:
                stage=Path(scratch)/'bundle';stage.mkdir()
                (stage/'m1_execution.py').write_bytes(launcher);(stage/'m1_execution.py').chmod(0o755)
                write(stage/'implementation.json',impl);stage.rename(folder)
        now=stamp()
        fixed=dict(registered=now,implementation=impl,previous_implementation=old['id'],scientific_increment=0,
              scope='New E training and curve jobs. Each E-exec response executes its own paired training ticket implementation.')
        write(ops/'formal-gpu-material/buffer-registration.json',fixed)
        r.update(implementation=impl,material_buffer_registered=now);write(ROLLOUT,r)
    print(now,impl['id'],old['id'],flush=True)

if __name__=='__main__':
    main()
