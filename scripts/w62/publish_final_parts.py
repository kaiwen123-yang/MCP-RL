"""Fill idle D57 upload slots from the frozen, fully enumerated final-case source tree."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import tempfile

from s1_w57_release_parts import groups_for, prepare_part, source_signature
from w62 import release_volumes as volumes
from w62.native_upload_budget import PREFIX, OWNER, case_rows, read


def send(item):
    name, members, movie, signature = item
    inventory = volumes.local_inventory()['assets']
    if name in inventory or (volumes.WORK/'claims'/(volumes.name_key(name)+'.json')).exists():
        return
    if members is not None and source_signature(members) != signature:
        raise ValueError('Changed final ZIP membership: '+name)
    with tempfile.TemporaryDirectory(prefix='w62-final-parts-',dir='/dev/shm') as tmp:
        path = movie if members is None else prepare_part(Path(tmp),name,members)
        receipt = volumes.publish_file(path,name)
        print(receipt['asset_id'],name,receipt['size'],flush=True)


def main():
    report=next((OWNER/'results').rglob('completion-target/native-parts-closeout.json'))
    remaining={part['name']:part for part in read(report)['pending_parts']}
    tasks=[]
    for case, outcome, receipt, movie, paths in case_rows():
        if receipt.get('status')=='verified' or not movie:
            continue
        label=PREFIX+case
        groups,_=groups_for(paths,movie,512*1024**2,material_first=receipt.get('archive_order')=='material_chunks_first')
        for index,members in reversed(list(enumerate(groups,1))):
            name=f'{label}-originals-{index:03d}.zip'
            if name in remaining and remaining[name]['wire_if_prepared_B'] is None:
                tasks.append((name,members,None,remaining[name]['expected_source_signature']))
        name=label+'-full.mp4'
        if name in remaining and remaining[name]['wire_if_prepared_B']==movie.stat().st_size:
            tasks.append((name,None,movie,None))
    print('Frozen parts identified:',len(tasks),flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=min(len(tasks),16),mp_context=get_context('fork')) as pool:
            futures=[pool.submit(send,item) for item in tasks]
            for future in as_completed(futures):
                future.result()


if __name__=='__main__':
    main()
