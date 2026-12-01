"""Publish the completed A1 evidence using D57's shared W62 release-volume path."""
import hashlib
from pathlib import Path
import subprocess
import zipfile

from w62.release_volumes import publish_file
from w62.material.value_publish import published_receipt
from w62.material.revisit_results import ROOT,OUT,STORE,SPEC,read,write,checksum

LABEL="w62-A1-heldout-world-response-v1"


def main():
    receipt_path=OUT/'delivery'/(LABEL+'.json')
    existing=published_receipt(receipt_path)
    if existing:
        print(existing,flush=True)
        return
    report=OUT/'registered-revisit.json'
    metrics=read(report)
    if metrics['coverage']['six_method_replays']!=36:
        raise ValueError("Incomplete six-method/six-window comparison")
    members={'protocol.json':ROOT/'experiments/terrain_memory/w62/material/a1-revisit.json','results/registered-revisit.json':report}
    for name in ('registered-reload-events.csv','registered-revisit-materials.csv','registered-revisit-force.pdf'):
        members['results/'+name]=OUT/name
    for item in SPEC['windows']:
        root=STORE/item['id']
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix in ('.json','.npz'):
                members['physical-inputs-and-estimates/'+item['id']+'/'+p.name]=p
    for name in ('layout.json','collision.json','source.txt','text.txt','collision.txt'):
        members['figure-qa/'+name]=STORE/'figure-qa'/name
    for p in sorted((ROOT/'scripts/w62/material').glob('revisit_*.py')):
        members['scripts/'+p.name]=p
    asset=STORE/(LABEL+'.zip')
    with zipfile.ZipFile(asset,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for n,p in sorted(members.items()):
            info=zipfile.ZipInfo(n,date_time=(2026,12,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
    local_digest='sha256:'+checksum(asset)
    row=publish_file(asset)
    if row['size']!=asset.stat().st_size or row['digest']!=local_digest:
        raise ValueError("D57 and GitHub evidence identities differ")
    receipt=dict(label=LABEL,status='verified',release=row['release'],release_tag=row['release_tag'],release_id=row['release_id'],
        assets=[row],original_file_count=len(members),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        roots={'derived_inputs_and_results':str(STORE),'result':str(report)},member_sha256={n:checksum(p) for n,p in members.items()},
        shared_route='scripts/w62/release_volumes.py publish_file',scope="Legal robot sensor traces, separate diagnostic labels, per-window frozen fits, physical predictions, timing and source data. Original simulation assets retain their previous verified releases.")
    write(receipt_path,receipt)
    print(row,flush=True)


if __name__=='__main__':
    main()

