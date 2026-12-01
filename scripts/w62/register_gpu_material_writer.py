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
               for name in ('m1_execution.py', 'gpu_material_writer.py', 'material_gpu_batch.cc', 'material_deflate_join.c')}
    nvlib = PACKAGE/'nvidia/libnvcomp'
    cuda = Path('/usr/local/cuda-12.8')
    with TemporaryDirectory(dir=ROOT/'work/w62/production') as build:
        folder = Path(build)
        for name in ('material_gpu_batch.cc', 'material_deflate_join.c'):
            (folder/name).write_bytes(sources[name])
        subprocess.run(['gcc','-O3','-fPIC','-c','material_deflate_join.c','-o','join.o'],cwd=folder,check=True)
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','material_gpu_batch.cc','join.o',
                        '-I'+str(nvlib/'include'),'-I'+str(cuda/'include'),'-L'+str(nvlib/'lib64'),'-L'+str(cuda/'lib64'),
                        f'-Wl,-rpath,{nvlib}/lib64:{cuda}/lib64','-l:libnvcomp.so.6','-lcudart','-lz',
                        '-o','material_deflate.so'],cwd=folder,check=True)
        sources['material_deflate.so'] = (folder/'material_deflate.so').read_bytes()
    package_hashes = {}
    for relative in PACKAGE_FILES:
        with (PACKAGE/relative).open('rb') as handle:
            package_hashes[relative] = hashlib.file_digest(handle, 'sha256').hexdigest()
    components = dict(launcher_sha256=digest(sources['m1_execution.py']),
                      writer_sha256=digest(sources['gpu_material_writer.py']),
                      nvcomp_path=str(PACKAGE), nvcomp_version=PACKAGE_VERSION,
                      nvcomp_file_sha256=package_hashes,
                      deflate_components={n:digest(sources[n]) for n in ('material_gpu_batch.cc','material_deflate_join.c','material_deflate.so')})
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
