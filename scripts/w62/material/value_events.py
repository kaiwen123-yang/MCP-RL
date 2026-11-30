"""Read only the measured event ledgers from the eight closed E30/E60 native ZIPs on D57."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import requests

REPO = "kaiwen123-yang/MCP-RL"
RID = "tm-s1-go2-local-readiness-r12"
COMPACT = (Path("/root/autodl-tmp/MCP-RL-w62-publish/results/terrain_memory/simulation")/RID/
           "w62/learning/w62-e-b0-execution-v1/runs/93c793039076")
STORE = Path(__file__).resolve().parents[3]/"work/w62/value-role-v1"
MEMBER = "episode/events.jsonl"


class AssetRanges(io.RawIOBase):
    def __init__(self, asset):
        self.asset = asset
        self.pos = 0
        self.retrieved = 0
        self.parts = []
        self.session = requests.Session()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.asset["size"])[whence] + offset
        return self.pos

    def read(self, size=-1):
        start = self.pos
        end = self.asset["size"] if size < 0 else min(self.asset["size"], start+size)
        if end <= start:
            return b""
        for low,high,buf in self.parts:
            if low <= start and end <= high:
                self.pos=end
                return buf[start-low:end-low]
        low,high=start,min(self.asset["size"],max(end,start+65536))
        url=self.asset["url"]+f"?value-member={low}-{high}"
        with self.session.get(url,headers={"Range":f"bytes={low}-{high-1}","Accept-Encoding":"identity"},stream=True,timeout=(15,90)) as response:
            if response.status_code!=206 or response.headers.get("Content-Range") != f"bytes {low}-{high-1}/{self.asset['size']}":
                raise RuntimeError(f"Partial download unavailable for {self.asset['name']} ({response.status_code}, {response.headers.get('Content-Range')})")
            buf=response.content
        if len(buf)!=high-low:
            raise IOError("Short ZIP range")
        self.parts.append((low,high,buf));self.retrieved+=len(buf);self.pos=end
        return buf[:end-low]


def read_trial(physical):
    rec=json.loads(physical.read_text()); ident=physical.name.removesuffix("-physical.json")
    receipt=COMPACT/"delivery"/f"w62-E-93c793039076-{ident}.json"; delivery=json.loads(receipt.read_text())
    state=STORE/"route-events"/ident
    state.mkdir(parents=True,exist_ok=True)
    manifest=state/"source.json"
    if manifest.is_file():
        return json.loads(manifest.read_text())
    ranges=[];found=False
    for item in [a for a in delivery["assets"] if a["name"].endswith(".zip")]:
        api=json.loads(subprocess.check_output(["gh","api",f"repos/{REPO}/releases/assets/{item['asset_id']}"],text=True))
        if (api['size'],api['digest'])!=(item['size'],item['digest']):
            raise ValueError("Release and verified delivery receipt disagree")
        remote=AssetRanges(item)
        with zipfile.ZipFile(remote) as archive:
            if MEMBER in archive.namelist():
                info=archive.getinfo(MEMBER); data=archive.read(info)
                sha=hashlib.sha256(data).hexdigest()
                (state/"events.jsonl.gz").write_bytes(gzip.compress(data,mtime=0))
                found=True
        ranges.append(dict(asset=item['name'],url=item['url'],size=item['size'],digest=item['digest'],
                           downloaded_bytes=remote.retrieved))
        remote.session.close()
        if found:break
    if not found:raise KeyError(f"Missing {MEMBER} for {ident}")
    proof=dict(trial=ident,case=rec['case'],head=rec['head'],stage=rec['stage'],stage_status=rec['stage_status'],
               physics_s=rec['physical_s'],return_credit=rec['return_credit'],member=MEMBER,member_size=len(data),
               member_sha256=sha,member_crc32=f"{info.CRC:08x}",release_parts=ranges,
               byte_source="D57 ranged GET of public Release parts; ZIP CRC checked and selected uncompressed bytes hashed")
    manifest.write_text(json.dumps(proof,indent=2)+"\n")
    return proof


def main():
    paths=sorted(p for p in (COMPACT/"final-evaluation").glob("*/*-physical.json")
                 if any(k in p.name for k in ("-e30-nominal-","-e60-nominal-")) and
                    p.parent.name in ("fixed-b0-s6201","zero-actor-s6201"))
    if len(paths)!=8:raise ValueError(f"Expected eight closed original qualifications, found {len(paths)}")
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(read_trial,paths):
            print(row['trial'],row['member_size'],sum(r['downloaded_bytes'] for r in row['release_parts']),flush=True)


if __name__=="__main__":
    main()

