"""Register the lossless GPU material recorder for newly admitted formal W62 E jobs.

Provision only its isolated D57 runtime directory with
python -m pip install --only-binary=:all: --target work/w62/production/nvcomp-6.0.0.12-cu12 nvidia-nvcomp-cu12==6.0.0.12
"""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from w62.register_m1_sampling import DEST, POOL, ROLLOUT, ROOT, digest, read, stamp, write


PACKAGE_VERSION = '6.0.0.12'
PACKAGE = ROOT/'work/w62/production'/f'nvcomp-{PACKAGE_VERSION}-cu12'
PACKAGE_FILES = (
    f'nvidia_libnvcomp_cu12-{PACKAGE_VERSION}.dist-info/RECORD',
    f'nvidia_nvcomp_cu12-{PACKAGE_VERSION}.dist-info/RECORD',
    'nvidia/libnvcomp/lib64/libnvcomp.so.6',
    'nvidia/nvcomp/nvcomp_impl.cpython-312-x86_64-linux-gnu.so',
)


def main():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources = {name: subprocess.check_output(['git', 'show', f'{commit}:scripts/w62/{name}'], cwd=ROOT)
               for name in ('m1_execution.py', 'gpu_material_writer.py')}
    package_hashes = {}
    for relative in PACKAGE_FILES:
        with (PACKAGE/relative).open('rb') as handle:
            package_hashes[relative] = hashlib.file_digest(handle, 'sha256').hexdigest()
    components = dict(launcher_sha256=digest(sources['m1_execution.py']),
                      writer_sha256=digest(sources['gpu_material_writer.py']),
                      nvcomp_path=str(PACKAGE), nvcomp_version=PACKAGE_VERSION,
                      nvcomp_file_sha256=package_hashes)
    with (POOL/'admission.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rollout = read(ROLLOUT)
        old = rollout['implementation']
        if all(old.get(key) == value for key, value in components.items()):
            print(old['id'])
            return
        content = json.dumps([old['id'], components], sort_keys=True).encode()
        bundle = ROOT/'work/w62/production'/('w62-gpu-material-'+digest(content)[:20])
        impl = old.copy()
        impl.update(components, id=bundle.name, source_commit=commit,
                    launcher=str(bundle/'m1_execution.py'),
                    gpu_material_writer=str(bundle/'gpu_material_writer.py'))
        if not bundle.exists():
            with TemporaryDirectory(dir=bundle.parent) as scratch:
                stage = Path(scratch)/'bundle'
                stage.mkdir()
                for name, code in sources.items():
                    (stage/name).write_bytes(code)
                (stage/'m1_execution.py').chmod(0o755)
                write(stage/'implementation.json', impl)
                stage.rename(bundle)
        else:
            impl = read(bundle/'implementation.json')
        now = stamp()
        registration = dict(registered=now, previous_implementation=old['id'], implementation=impl,
                            source_commit=impl['source_commit'],
                            scope='Newly selected formal E training and curve collectors. Signed E-exec '
                                  'responses inherit the implementation of their own training ticket.')
        write(DEST/'gpu-material-writer-registration.json', registration)
        rollout.update(implementation=impl, gpu_material_writer_registered=now)
        write(ROLLOUT, rollout)
    print(now, bundle.name, flush=True)


if __name__ == '__main__':
    main()
