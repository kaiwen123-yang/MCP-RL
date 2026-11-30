"""Offer only closed, directly published E raw directories to the separately authorized H receiver."""
from pathlib import Path
import json

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import ROOT


def read(p):
    return json.loads(p.read_text())


def extend(worker):
    dest=worker.dest
    prof=dest/"retirement-candidates.json"
    if not prof.exists():return
    catalog=read(prof)
    candidates={entry["exact_source_directory"]:entry for entry in catalog["candidates"]}
    holds={entry["exact_source_directory"]:entry for entry in catalog["explicit_holds"]}
    initial=(len(candidates),len(holds))
    def verified(label):
        q=dest/"delivery"/f"w62-E-{worker.revision}-{label}.json"
        return q if q.is_file() and read(q)["status"]=="verified" else None

    def offer(directory,receipt,label,member,completed,**data):
        path=str(directory)
        if path in candidates or path in holds or not directory.is_dir() or receipt is None:return
        contents=[f for f in directory.rglob("*") if f.is_file()]
        if not contents:return
        archive=read(receipt)
        candidates[path]=dict(exact_source_directory=path,label=label,current_source_file_count=len(contents),
             current_logical_bytes=sum(f.stat().st_size for f in contents),
             release_receipt=str(receipt.relative_to(ROOT)),release_receipt_sha256=file_digest(receipt),
             archive_member_prefix=member,assets=[{k:a[k] for k in ("name","size","digest","url")} for a in archive["assets"]],
             closed_consumers=completed,current_downstream_dependencies=[],**data)
    # The A2 owner released the A development fit inputs after the independent B evaluation and checkpoint delivery.
    project=Path("/root/autodl-tmp/MCP-RL-w62")
    material=project/"results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material"
    metric=material/"short-response.json"
    a_assets=[material/"delivery"/name for name in ("w62-A2-short-6247-fit.json","w62-A2-paired-B-development.json")]
    if metric.is_file() and all(p.is_file() and read(p)["status"]=="verified" for p in a_assets):
        result=read(metric)
        if result["heldout_status"]=="completed" and file_digest(Path(result["checkpoint"]))==result["sha256"]:
            for n,sha in result["fit_sources"].items():
                source=Path(n);directory=source.parent
                if str(directory) not in holds or not source.is_file() or file_digest(source)!=sha:continue
                if directory.parent!=worker.raw/"development":continue
                label="development-"+directory.name.split(worker.revision[:10]+"-")[-1]
                proof=verified(label)
                if proof is None:continue
                del holds[str(directory)]
                offer(directory,proof,label,"episode/ plus full video",
                      ["six matched B0 measurements and frame clocks","A2 short fit and independent B evaluation",
                       "A2 checkpoint, B originals, and this A original verified at GitHub"],
                      A2_dependency_receipts=[dict(path=str(p),sha256=file_digest(p)) for p in [metric,*a_assets]],
                      fit_trajectory_sha256=sha)
    # Every native qualification starts from its own run configuration; retain exact compact predecessor files.
    for p in dest.glob("final-evaluation/*/*-physical.json"):
        entry=read(p);d=Path(entry["raw"])
        if str(d) in candidates:continue
        media=p.with_name(d.name+"-media.json")
        if not media.is_file():continue
        retained=worker.ledger/p.parent.relative_to(dest)
        records=[retained/(d.name+".json"),retained/(d.name+"-resolved.json")]
        if not all(f.is_file() for f in records):continue
        offer(d,verified(d.name),d.name,"episode/ plus full video",
            ["native physics closed","video and PTS verified","compact stage predecessor retained","published original"],
            original_case_key=entry["case_key"],preserved_successor_inputs=[dict(path=str(f),sha256=file_digest(f)) for f in records])
    # Support is read by every branch renderer. Release its group only after all three complete videos and raw groups have receipts.
    for root in worker.ledger.glob("reachable-evaluation/*/manifest.json"):
        ev=root.parent.name
        for p in root.parent.glob("*/*.json"):
            record=read(p)
            if record.get("status")!="evaluations_closed":continue
            base=Path(record["raw"]);label=f"history-{ev}-{p.parent.name}-{p.stem}"
            proofs={arm:verified(label+"-"+arm) for arm in ("support","shared","private","reset")}
            if any(proof is None for proof in proofs.values()):continue
            if record.get("method") in ("Zero-actor","Fixed-B0"):
                if not (dest/"reachable-evaluation"/ev/"untrained-matched-controls.json").is_file():continue
            for arm,proof in proofs.items():
                offer(base/arm,proof,label+"-"+arm,"support/" if arm=="support" else "query/ plus full video",
                    ["support consumed by all three independently executed branches","complete case scored","all three movies verified at Release",
                     "compact world-cell evidence and same-state action comparisons retained"],
                    preserved_summary=str(p),archived_case_sha256=file_digest(p))
    # Matched checkpoint nodes already seal their complete on-policy stream. Do not remove policy or used-event ledgers.
    for folder in sorted(d for d in worker.ledger.iterdir() if d.is_dir() and (d/"initial.json").is_file()):
        head=folder.name
        lower=0
        for p in sorted(folder.glob("train-*.json")):
            rec=read(p);v=rec["version"]
            if rec["status"]=="updated" and rec["cumulative_used"] not in (2048,4096,8192):continue
            name=f"{head}-v{v+1:03d}-{rec['status']}"
            proof=verified(name)
            if proof is not None:
                for j in range(max(1,lower),v+1):
                    for field in (f"train-{j:03d}-A",f"train-{j:03d}-B",f"geometry-{j:03d}"):
                        offer(worker.raw/head/field,proof,name+"-"+field,field+"/",
                              ["checkpoint/optimizer receipt sealed","curve-node or terminal raw bundle verified","later collections use the retained checkpoint and RNG"])
            lower=v+1
    for p in worker.ledger.glob("*/*-curve-*.json"):
        r=read(p)
        if "raw" not in r or "version" not in r:continue
        d=Path(r["raw"])
        proof=verified(p.stem)
        if str(d) in candidates or not proof or not (d/"result.json").is_file():continue
        run=read(d/"result.json")
        if run["physical_steps"] and not (d/"video.json").exists():continue
        metrics=dest/"curve-metrics"/p.parent.name/p.name
        closed=[]
        if (d/"events.jsonl").is_file():
            closed=[json.loads(x) for x in (d/"events.jsonl").read_text().splitlines()]
        swings=read(d/"swing.json") if (d/"swing.json").is_file() else []
        atomic_json(metrics,dict(id=p.stem,method=r["method"],seed=r["seed"],case=r["case"],version=r["version"],used_training_events=0,
            deterministic_trajectory_s=run["physical_s"],physical_steps=run["physical_steps"],task_progress=run["progress"],
            task_success=run["complete"],terminal_kind=run["terminal_kind"],observed_events=len(closed),
            original_event_return=sum(item["reward"] for item in closed),issued_modes=[sum(event["mode"]==m for event in closed) for m in (0,1,2)],
            actual_swings=len(swings),actual_guided_swings=sum(bool(item["guided"]) for item in swings),
            absolute_mechanical_work_J=run["absolute_mechanical_work_J"],checkpoint_sha256=r["actor_sha256"],release_receipt_sha256=file_digest(proof)))
        offer(d,proof,p.stem,"episode/ plus full video",
            ["frozen curve completed","full trajectory video and PTS published","return, mode exposure, terminal and physical effort in compact evidence"],
            preserved_curve_metrics=str(metrics),preserved_curve_sha256=file_digest(metrics))
    deferred=worker.ledger/"release-margin-development.json"
    if deferred.exists() and verified("release-margin-development"):
        m=read(deferred)
        proof=verified("release-margin-development")
        for branch in m["branches"]:
            d=Path(branch["raw"])
            offer(d,proof,"release-margin-"+d.name,"branches/"+d.name+"/",
                  ["four prospectively registered contrasts closed","command and force differences compiled","full measured clocks and movies published"],
                  preserved_successor_inputs=[dict(path=str(p),sha256=file_digest(p)) for p in
                    (deferred,worker.ledger/"release-margin-frame-times.json",proof)],
                  closed_diagnostic_branches=len(m["branches"]))
        # This former exception is now covered by the already verified first-matrix physics path manifest.
        d=worker.raw/"e-exec-s6202/train-000-A"
        if str(d) in holds:
            table=read(dest/"first-physics-delivery.json")
            ref=dest/table["receipt"]
            rel=d.relative_to(worker.raw).as_posix();g=table["groups"][rel]
            candidates[str(d)]=dict(exact_source_directory=str(d),label=rel,current_source_file_count=g["files"],
                current_logical_bytes=g["bytes"],release_receipt=str(ref.relative_to(ROOT)),
                release_receipt_sha256=table["receipt_sha256"],archive_path_prefix=rel+"/",
                archive_member_resolution="Use manifest.json to map original relative names to objects/<sha256> across all three parts.",
                closed_consumers=["first update and first-stage comparisons","four registered release-time branches and published outcomes"],
                current_downstream_dependencies=[])
            del holds[str(d)]
    if initial!=(len(candidates),len(holds)):
        catalog["candidates"]=list(candidates.values());catalog["explicit_holds"]=list(holds.values())
        atomic_json(prof,catalog)

