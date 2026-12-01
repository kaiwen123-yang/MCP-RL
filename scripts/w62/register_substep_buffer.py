"""Install the fixed-size 5 kHz recorder for newly selected formal E collectors."""
import fcntl
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from w62.register_m1_sampling import DEST, POOL, ROLLOUT, ROOT, SCIENCE, digest, read, stamp, write

ORIGINAL_SHA = 'a60725923b949a7f6ea9b0b14bbd732085491413f65a8547aca397199a7d6882'


def main():
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    def file_at_commit(path):
        return subprocess.check_output(['git','show',commit+':scripts/w62/'+path],cwd=ROOT)
    source = SCIENCE / 'scripts/w62/learning/collect.py'
    if digest(source.read_bytes()) != ORIGINAL_SHA:
        raise ValueError('The recording patch belongs to frozen E collector 93c793039076')
    patch = file_at_commit('record_substeps.patch')
    collector = subprocess.check_output(['patch','--silent','--fuzz=0','--output=-',str(source)],input=patch)
    launcher = file_at_commit('m1_execution.py')
    with (POOL/'admission.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rollout = read(ROLLOUT)
        old = rollout['implementation']
        implementation_id = 'w62-m1-buffer-'+old['binary_sha256'][:12]+'-'+digest(collector)[:12]+'-'+digest(launcher)[:12]
        if old['id'] == implementation_id:
            print(implementation_id)
            return
        bundle = ROOT / 'work/w62/production' / implementation_id
        impl = dict(old,id=implementation_id,launcher=str(bundle/'m1_execution.py'),
                    launcher_sha256=digest(launcher),collector=str(bundle/'collect.py'),
                    collector_sha256=digest(collector),record_patch_sha256=digest(patch),
                    frozen_collector_sha256=ORIGINAL_SHA,source_commit=commit)
        if not bundle.exists():
            with TemporaryDirectory(dir=bundle.parent) as scratch:
                staged = Path(scratch)/'bundle'
                staged.mkdir()
                (staged/'m1_execution.py').write_bytes(launcher)
                (staged/'m1_execution.py').chmod(0o755)
                (staged/'collect.py').write_bytes(collector)
                # The collector records the hashes of its own source and these frozen peers.
                for name in ('session.py','actions.py','policy.py'):
                    (staged/name).symlink_to(source.with_name(name))
                write(staged/'implementation.json',impl)
                staged.rename(bundle)
        at = stamp()
        rollout['implementation'] = impl
        rollout['substep_recording_registered'] = at
        registration = dict(registered=at,previous_implementation=old['id'],implementation=impl,
                physical_rate_Hz=5000,storage_dtype='float32',chunk_rows=10000,columns=58,
                outputs='Original numbered NPZ chunks, fields and partial tail. One row per completed substep.',
                scope='Newly selected native E collectors. Existing leases retain their recorded implementation. Measured response inherits its own training ticket.')
        write(DEST/'substep-buffer-registration.json',registration)
        write(ROLLOUT,rollout)
    print(json.dumps(registration),flush=True)


if __name__ == '__main__':
    main()
