"""Send canonical W62 ZIPs that a case writer has prepared ahead of its current POST."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

from w62 import release_volumes as volumes


def send(path):
    return volumes.publish_file(path, path.name)


def run(worker, width):
    owner = volumes.WORK.parents[2]
    report = owner / 'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/completion-target/native-parts-closeout.json'
    forecast = json.loads(report.read_bytes())
    signatures = {item['name']: item['expected_source_signature']
                  for item in forecast['pending_parts'] if item['name'].endswith('.zip')}
    active = {}
    accepted = set()
    with tempfile.TemporaryDirectory(prefix='w62-prepared-', dir='/dev/shm') as directory:
        with ProcessPoolExecutor(max_workers=width, mp_context=multiprocessing.get_context('fork')) as pool:
            while signatures.keys() - accepted:
                inv = volumes.local_inventory()['assets']
                accepted.update(name for name in signatures if inv.get(name, {}).get('state') == 'uploaded')
                for source in Path('/dev/shm').glob('w59-parts-*/w62-E-*-originals-*.zip'):
                    if len(active) >= width:
                        break
                    name = source.name
                    if name not in signatures or name in accepted or name in active.values():
                        continue
                    if name in inv or (volumes.WORK/'claims'/(volumes.name_key(name)+'.json')).exists():
                        continue
                    target = Path(directory)/name
                    try:
                        record = json.loads(source.with_name(name+'.source.json').read_bytes())
                        if record['source'] != signatures[name] or record['bytes'] != source.stat().st_size:
                            continue
                        os.link(source, target)
                    except FileNotFoundError:
                        continue  # The case writer finished or its atomic source record is pending.
                    active[pool.submit(send, target)] = name
                if active:
                    done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                    for future in done:
                        name = active.pop(future)
                        try:
                            receipt = future.result()
                            accepted.add(name)
                            print('accepted',name,receipt['asset_id'],receipt['size'],flush=True)
                        except volumes.TransportFailure as error:
                            print('transport interruption',name,str(error),flush=True)
                        finally:
                            (Path(directory)/name).unlink(missing_ok=True)
                elif signatures.keys() - accepted:
                    time.sleep(2)
