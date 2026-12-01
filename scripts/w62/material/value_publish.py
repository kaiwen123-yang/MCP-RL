"""Deliver frozen terminal-value evidence directly from D57 and verify GitHub's asset digest."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import zipfile
from w62.release_volumes import publish_file, snapshot

ROOT=Path(__file__).resolve().parents[3]
STORE=ROOT/"work/w62/value-role-v1"
OUT=ROOT/"results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material"


def read(p):return json.loads(p.read_text())


def published_receipt(path):
    """Recheck a closed asset by identity without repacking retired sources or later-added code."""
    if path.is_file():
        receipt=read(path)
    else:
        # The scientific checkout is sparse. An already committed receipt can be read from Git directly.
        stored=subprocess.run(["git","-C",str(ROOT),"show","HEAD:"+path.relative_to(ROOT).as_posix()],
                              capture_output=True)
        if stored.returncode:return None
        receipt=json.loads(stored.stdout)
    recorded=receipt["assets"][0]
    actual=snapshot(force=True)["assets"].get(recorded["name"])
    if actual is None or actual["id"]!=recorded["asset_id"] or actual["state"]!="uploaded" or (
        actual["size"],actual["digest"],actual["browser_download_url"])!=(recorded["size"],recorded["digest"],recorded["url"]):
        raise ValueError("Previously published asset and recorded scientific identity differ")
    return recorded


def package(phase):
    if phase=='primary':
        members={
            'measured/landmark-rows.npz':STORE/'landmark-rows.npz','measured/landmark-sources.json':STORE/'landmark-sources.json',
            'readout/frozen-kernel-readout.npz':STORE/'frozen-kernel-readout.npz','original-E/route-calibration-rows.json':STORE/'route-calibration-rows.json',
            'result.json':OUT/'value-role.json','protocol.json':ROOT/'experiments/terrain_memory/w62/material/value-role.json',
            'sources.json':ROOT/'experiments/terrain_memory/w62/material/value-role-sources.json',
        }
        for p in sorted((STORE/'route-events').glob('*/source.json')):
            members['original-E/sources/'+p.parent.name+'.json']=p
    else:
        members={'result.json':OUT/('value-role-fork-'+phase+'.json'),'measured/fork-rows.npz':STORE/(phase+'-fork-rows.npz'),
                 'protocol.json':ROOT/'experiments/terrain_memory/w62/material/value-role-paired-F.json',
                 'prior-readout-release.json':OUT/'delivery/w62-A2-E-value-primary.json'}
        if phase=="v4":
            members.update({"secondary/observed-effective-action.json":OUT/"value-role-effective-action.json",
                            "secondary/frozen-outputs.npz":STORE/"effective-action-outputs.npz",
                            "secondary/protocol.json":ROOT/"experiments/terrain_memory/w62/material/value-role-effective-action.json"})
    asset=STORE/('w62-A2-E-terminal-value-'+phase+'.zip')
    with zipfile.ZipFile(asset,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,p in sorted(members.items()):
            # Stable metadata lets a restarted delivery recognize the same bytes.
            info=zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
    return asset,members


def publish(phase):
    p=OUT/'delivery'/('w62-A2-E-value-'+phase+'.json')
    existing=published_receipt(p)
    if existing:
        print(json.dumps(existing),flush=True)
        return
    asset,members=package(phase);checksum='sha256:'+hashlib.sha256(asset.read_bytes()).hexdigest()
    row=publish_file(asset)
    if row is None or row['size']!=asset.stat().st_size or row['digest']!=checksum:
        raise RuntimeError('Remote file identity disagrees with D57 bytes')
    result=dict(status='verified',label='w62-A2-E-value-'+phase,release=row['release'],assets=[row],
           original_file_count=len(members),roots={k:str(p) for k,p in members.items()},
           member_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in members.items()},
           scope='Derived physical evidence and readout artifacts; existing raw trajectories and source ZIPs retain their original receipts.')
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(row),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['primary','v3','v4'])
    publish(p.parse_args().phase)

