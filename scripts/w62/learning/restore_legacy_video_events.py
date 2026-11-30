"""Read only the registered video timing tables and two physical members of an already retired native window on D57."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import zipfile

import numpy as np
import requests

from s1_w59_learner_critic import atomic_json
from w62.learning.legacy_video import measured_pts,read,snapshot
from w62.material.value_events import AssetRanges,REPO


def release_file(asset):
    api="repos/"+REPO+"/releases/assets/"+str(asset["asset_id"])
    official=json.loads(subprocess.check_output(["gh","api",api],text=True))
    if (official["state"],official["size"],official["digest"])!=("uploaded",asset["size"],asset["digest"]):
        raise ValueError("GitHub asset state, size or SHA-256 differs from its original delivery receipt")
    client=requests.Session()
    client.trust_env=False
    token=subprocess.check_output(["gh","auth","token"],text=True).strip()
    endpoint="https://api.github.com/"+api+"?registered-range="+str(time.time_ns())
    with client.get(endpoint,headers={"Accept":"application/octet-stream","Authorization":"Bearer "+token},
                    allow_redirects=False,stream=True,timeout=(15,45)) as response:
        response.raise_for_status()
        signed=response.headers["Location"]
    class SignedBlob:
        def get(self,unused,**options):
            return client.get(signed,**options)
    result=AssetRanges(asset)
    result.session=SignedBlob()
    return result


def timing_table(remote,total_bytes):
    """ffprobe reads the original stts/ctts/edit lists; the compressed video samples stay in the verified Release."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as stream:
        stream.truncate(total_bytes)
        pos=0
        while pos<total_bytes:
            remote.seek(pos);header=remote.read(8)
            size,kind=struct.unpack(">I4s",header)
            if size==1:
                extra=remote.read(8);size=struct.unpack(">Q",extra)[0];header+=extra
            if size==0:size=total_bytes-pos
            if size<len(header) or pos+size>total_bytes:raise ValueError("Invalid MP4 box length")
            stream.seek(pos);stream.write(header)
            if kind in (b"ftyp",b"moov"):
                stream.write(remote.read(size-len(header)))
            pos+=size
        stream.flush()
        return measured_pts(stream.name)


def restore(worker,path):
    r=read(path);attempt=path.name.removesuffix("-physical.json")
    original=read(path.with_name(attempt+".json"));media=read(path.with_name(attempt+"-media.json"))
    delivery=read(worker.dest/"delivery"/("w62-E-"+worker.revision+"-"+attempt+".json"))
    recorded={};ranges=[]
    source="episode/"+r["mechanism"]["ledger"]
    track="episode/trajectory.npz"
    for asset in delivery["assets"]:
        remote=release_file(asset)
        if asset["name"].endswith(".zip"):
            with zipfile.ZipFile(remote) as z:
                for n in (track,source):
                    if n in z.namelist():
                        recorded[n]=z.read(n)
        elif asset["name"].endswith(".mp4"):
            if asset["digest"]!="sha256:"+media["sha256"]:raise ValueError("Native movie digest differs")
            pts,stream=timing_table(remote,asset["size"])
        ranges.append(dict(asset=asset["name"],receipt_sha256=asset["digest"],source_size=asset["size"],
                           transferred_bytes=remote.retrieved))
    track_sha=hashlib.sha256(recorded[track]).hexdigest()
    if track_sha!=original["trajectory"]["sha256"]:raise ValueError("Recorded trajectory hash differs")
    with np.load(io.BytesIO(recorded[track])) as robot,gzip.open(io.BytesIO(recorded[source]),"rt") as events:
        out=snapshot(original,dict(media,head=r["head"]),events,robot["time"],robot["qpos"],robot["actual_grf"],pts,stream)
    out.update(case=r["case"],interval=r["stage"],entry=r["condition"],trajectory_source_sha256=track_sha,
               opportunity_ledger_sha256=hashlib.sha256(recorded[source]).hexdigest(),source_access="D57 verified GitHub ranged reads",
               release_ranges=ranges,release_bytes_read=sum(d["transferred_bytes"] for d in ranges))
    dest=worker.dest/"legacy-video-events"/(attempt+".json");atomic_json(dest,out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("revision");p.add_argument("physical_receipt",type=Path);a=p.parse_args()
    from types import SimpleNamespace
    from w62.learning.publish import ROOT,SUB
    w=SimpleNamespace(dest=ROOT/SUB/"runs"/a.revision,revision=a.revision)
    result=restore(w,a.physical_receipt)
    print(json.dumps({k:result[k] for k in ("attempt","frames","first_pts_s","last_pts_s","release_bytes_read","achieved_targets")}),flush=True)

