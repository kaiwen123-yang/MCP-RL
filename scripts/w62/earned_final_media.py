"""Render each newly finished learned native case without occupying a physics-dispatch thread."""
import fcntl
import subprocess
import sys
import time

from earned_final_physics import LEDGER, RESULT, VERSIONS, WORK, next_jobs, ready_heads, read


def run():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'media-service.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            closed = list(LEDGER.glob(f'*/*-v{VERSIONS:03d}-*-physical.json'))
            for path in sorted(closed, key=lambda p: p.stat().st_mtime):
                video = path.with_name(path.name.removesuffix('-physical.json')+'-media.json')
                if not video.exists() and read(path).get('physical_samples'):
                    subprocess.run([sys.executable, '-m', 'w62.learning.media', str(path)], check=True)
                    print('media available', path.name, flush=True)
            if (RESULT/'training-lifecycle.json').is_file() and not next_jobs(list(ready_heads())):
                # Re-read at terminality so the last producer cannot be missed between directory scans.
                final = list(LEDGER.glob(f'*/*-v{VERSIONS:03d}-*-physical.json'))
                if all(not read(p).get('physical_samples') or p.with_name(p.name.removesuffix('-physical.json')+'-media.json').is_file() for p in final):
                    return
            time.sleep(15)


if __name__ == '__main__':
    run()

