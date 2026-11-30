"""Restore complete or selected first-batch paths from the three verified W62 raw ZIP parts."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import zipfile


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def restore(receipt,parts,destination,prefixes):
    delivered=json.loads(receipt.read_text())
    parts_by_name={p.name:p for p in parts}
    target=destination.resolve()
    with ExitStack() as stack:
        objects={}
        manifest=None
        for item in delivered["assets"]:
            path=parts_by_name[item["name"]]
            if path.stat().st_size!=item["size"] or "sha256:"+digest(path)!=item["digest"]:
                raise ValueError(f"Release part digest or size differs: {path.name}")
            archive=stack.enter_context(zipfile.ZipFile(path))
            for name in archive.namelist():
                if name=="manifest.json":
                    manifest=json.loads(archive.read(name))
                elif name.startswith("objects/"):
                    objects[name.removeprefix("objects/")]=archive
        if manifest is None or manifest["schema"]!="w62_e_first_physics_path_sha256_v1":
            raise ValueError("W62 E first-physics manifest is missing")
        files=[(rel,meta) for rel,meta in manifest["files"].items()
               if not prefixes or any(rel==p or rel.startswith(p.rstrip("/")+"/") for p in prefixes)]
        if not files:
            raise ValueError("No original path matches the supplied prefix")
        created=0
        for rel,meta in files:
            out=(target/rel).resolve()
            out.relative_to(target)
            if out.exists():
                if out.stat().st_size!=meta["size"] or digest(out)!=meta["sha256"]:
                    raise ValueError(f"An existing destination has different content: {out}")
                continue
            out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_name(out.name+f".restore-{os.getpid()}")
            h=hashlib.sha256()
            obj=meta["sha256"]
            with objects[obj].open("objects/"+obj) as src,tmp.open("xb") as dst:
                while block:=src.read(1024*1024):
                    h.update(block);dst.write(block)
            if h.hexdigest()!=obj or tmp.stat().st_size!=meta["size"]:
                raise ValueError(f"Original payload digest differs: {rel}")
            tmp.chmod(meta["mode"]);os.utime(tmp,ns=(meta["mtime_ns"],meta["mtime_ns"]))
            tmp.replace(out)
            created+=1
    print(json.dumps(dict(matched_files=len(files),created_files=created,all_contents_verified=True)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt",required=True,type=Path)
    p.add_argument("--parts",required=True,type=Path,nargs="+")
    p.add_argument("--destination",required=True,type=Path)
    p.add_argument("--prefix",action="append",default=[])
    a=p.parse_args()
    restore(a.receipt,a.parts,a.destination,a.prefix)

