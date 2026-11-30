"""Publish all closed version-zero physics paths using one stored copy per identical SHA-256 file."""
import argparse
import json
from pathlib import Path

from w62.learning.publish import Publisher,read
from s1_w59_learner_critic import atomic_json,file_digest


LABEL="matched-first-physics-originals"


def publish(revision):
    worker=Publisher(revision)
    complete_delivery=worker.dest/"first-physics-delivery.json"
    if complete_delivery.exists():
        recorded=read(complete_delivery)
        receipt=worker.dest/recorded["receipt"]
        if read(receipt)["status"]=="verified" and file_digest(receipt)==recorded["receipt_sha256"]:
            print(recorded["paths_count"],recorded["unique_payload_count"],recorded["unique_payload_bytes"])
            return
    score=worker.dest/"first-real-update-matrix.json"
    complete=read(score)
    baseline=worker.dest/"delivery"/f"w62-E-{revision}-all-fifteen-matched-first-updates.json"
    if complete["updates"]!=15 or read(baseline)["status"]!="verified":
        raise ValueError("The matched batch and all checkpoint deliveries must be closed")
    staging=worker.raw/"first-matrix-physical-manifest"
    objects=staging/"objects"
    objects.mkdir(parents=True,exist_ok=True)
    members={}
    unique={}
    groups={}
    for trial in complete["trials"]:
        label=trial["method"].lower()+"-s"+str(trial["seed"])
        d=worker.raw/label
        receipt=read(worker.ledger/label/"train-000.json")
        if receipt["new_used"]!=256:
            raise ValueError(f"Unclosed update {label}")
        selected=[d/"policy-000.pt",d/"collection-000.json",d/"used-000.json",d/"train-000-A",d/"train-000-B"]
        if (d/"geometry-000").exists():
            selected.append(d/"geometry-000")
        for parent in selected:
            paths=sorted(p for p in parent.rglob("*") if p.is_file()) if parent.is_dir() else [parent]
            total=0
            for path in paths:
                pre=path.stat()
                digest=file_digest(path)
                post=path.stat()
                if (pre.st_size,pre.st_mtime_ns,pre.st_ino)!=(post.st_size,post.st_mtime_ns,post.st_ino):
                    raise RuntimeError(f"Closed source changed during hash: {path}")
                rel=path.relative_to(worker.raw).as_posix()
                members[rel]=dict(sha256=digest,size=post.st_size,mode=post.st_mode&0o777,mtime_ns=post.st_mtime_ns)
                if path.is_symlink():
                    members[rel]["source_symlink"]=str(path.readlink())
                if digest not in unique:
                    link=objects/digest
                    if not link.is_symlink():
                        link.symlink_to(path.resolve())
                    elif file_digest(link)!=digest:
                        raise RuntimeError(f"Prepared payload object changed: {digest}")
                    unique[digest]=post.st_size
                total+=post.st_size
            groups[parent.relative_to(worker.raw).as_posix()]=dict(files=len(paths),bytes=total)
    archive=dict(schema="w62_e_first_physics_path_sha256_v1",runtime=revision,sha256_is_content_identity=True,
        roots_relative_to="work/w62/learning/w62-e-b0-execution-v1",groups=groups,files=members,
        restore="Read manifest.json; for each original relative file path use the payload named objects/<sha256> across the Release ZIP parts. Compare size and SHA-256 before placing the file at its original relative path. Verified policy-001 checkpoints are indexed separately.",
        logical_bytes=sum(v["size"] for v in members.values()),unique_payload_bytes=sum(unique.values()),
        paths_count=len(members),unique_payload_count=len(unique))
    manifest=staging/"manifest.json"
    if manifest.exists():
        if read(manifest)!=archive:
            raise ValueError("Completed first-matrix sources differ from the published path manifest")
    else:atomic_json(manifest,archive)
    worker.publish(LABEL,[("objects",objects),("manifest.json",manifest),("matched-first-matrix.json",score),
                         ("policy-001-checkpoint-receipt.json",baseline)])
    release=worker.dest/"delivery"/f"w62-E-{revision}-{LABEL}.json"
    info={k:archive[k] for k in ("schema","runtime","groups","logical_bytes","unique_payload_bytes","paths_count","unique_payload_count","restore")}
    info.update(manifest_sha256=file_digest(manifest),manifest_execution_path=str(manifest),
                source_groups="All A/B trajectories, true geometry branches, closed batch receipts, initial RNG model and used-event IDs. No deletion performed.",
                receipt=str(release.relative_to(worker.dest)),receipt_sha256=file_digest(release))
    atomic_json(worker.dest/"first-physics-delivery.json",info)
    worker.commit("first fifteen complete physical path-to-content receipts")
    print(info["paths_count"],info["logical_bytes"],info["unique_payload_count"],info["unique_payload_bytes"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("revision")
    publish(p.parse_args().revision)

