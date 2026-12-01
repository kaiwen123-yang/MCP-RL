"""Extract causal inputs and timed real post-WBC labels from credited collectors and verified Release members."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import requests
from w62.learning.restore_legacy_video_events import release_file
from w62.learning.gpu_response.paths import CONFIG,DELIVERED,LEDGER,RAW,STORE,digest,read,write

OUT=STORE/"data"
SPEC=read(CONFIG)
TIMES=np.asarray(SPEC["horizons_s"])
ACTIVE=np.array([[1,1,1,1],[0,0,0,1],[1,1,1,1]],np.float32)


def files_for(receipt):
    items={case:[Path(e["raw"]) for e in receipt["episodes"][case]] for case in SPEC["cases"]}
    paths=[d/name for episodes in items.values() for d in episodes for name in ("events.jsonl","exchange.npz")]
    geometry=Path(receipt["response_receipt"]) if receipt["method"]=="E-exec" and receipt.get("response_receipt") else None
    if geometry is not None:paths.append(geometry)
    return items,paths,geometry


def batch(key,receipt,provided,source):
    items,paths,geom_path=files_for(receipt)
    payload={p:provided[p] if p in provided else p.read_bytes() for p in paths}
    geometry=json.loads(payload[geom_path]) if geom_path is not None else None
    saved=defaultdict(list);valid_episodes=[];index=0
    for case,episodes in items.items():
        for ep in episodes:
            rows=[json.loads(line) for line in payload[ep/"events.jsonl"].splitlines()]
            with np.load(io.BytesIO(payload[ep/"exchange.npz"])) as f:
                log=f["data"];columns=f["fields"].item()
            if columns!="start_s,mode,issued_action,planned_force12,redistributed_force12,solved_wbc_force12,mapped_position12,measured_grf12":
                raise ValueError("Unknown native exchange fields")
            clock=log[:,0].astype(np.float64)
            returns=np.zeros(len(rows));carry=0.
            for i in range(len(rows)-1,-1,-1):
                r=rows[i];h=r["dt_s"]/.5;gamma=.99**h;lam=.95**h
                carry=(r["reward"]-r["value"]+gamma*r["next_value"]*(not r["terminated"])+
                       gamma*lam*carry*(i+1<len(rows) and not r["truncated"] and not r["terminated"]))
                returns[i]=carry
            for j,row in enumerate(rows):
                start=row["start_s"];here=int(np.searchsorted(clock,start-.001))
                if here<1 or here>=len(clock) or abs(clock[here]-start)>.001001:
                    raise ValueError("Native control clock missing at policy event "+row["event_id"])
                pre=log[here-1];weight=row["response_context"]["weight"]/4.
                ask=here+np.rint(TIMES/.002).astype(int)
                valid=(ask<len(clock)) & (abs(clock[np.minimum(ask,len(clock)-1)]-start-TIMES)<.001001)
                future=np.full((len(TIMES),24),np.nan,np.float32)
                sel=log[ask[valid]]
                future[valid]=np.concatenate([sel[:,42:54]/.1,sel[:,30:42]/weight],1)
                past=np.r_[pre[42:54]/.1,pre[30:42]/weight,pre[54:66]/weight].astype(np.float32)
                bits=np.zeros(4,np.float32);bits[np.asarray(row["response_context"]["pair"],int)]=1.
                mode=int(row["mode"]);raw=np.asarray(row["raw"],np.float32);ob=np.asarray(row["obs"],np.float32)
                fields=dict(obs=ob,past=past,pair=bits,mode=mode,raw=raw,action=np.tanh(raw)*ACTIVE[mode],
                    baseline=past[:24],future=future,valid=valid,pre_next=(start+TIMES<row["end_s"]-.00001)&valid,
                    oldlp=row["oldlog"],oldmu=row["oldmean"],oldlogp=row["logp"],advantage=returns[j],
                    case=case,episode=ep.name,position=row["position"],start_s=start,event_id=row["event_id"],weight_quarter_N=weight)
                for name,value in fields.items():saved[name].append(value)
                if geometry and row["event_id"]==geometry["event_id"]:
                    geometry=dict(geometry,batch_position=index,causal_previous_published_tick_s=float(clock[here-1]),
                                  selected_event_context=row["response_context"])
                index+=1
            valid_episodes.append(dict(case=case,episode=ep.name,closed=len(rows),native_exchange_ticks=len(clock)))
    credited=json.loads((RAW/key[0]/f"used-{key[1]:03d}.json").read_bytes())["event_ids"]
    if saved["event_id"]!=credited:raise ValueError(f"Stored event order differs from credited stream {key}")
    if geometry and "batch_position" not in geometry:raise ValueError("Counterfactual anchor absent from credited physical batch")
    head,v=key;folder=OUT/head;folder.mkdir(parents=True,exist_ok=True);base=folder/f"v{v:03d}"
    npz=base.with_suffix(".npz");tmp=npz.with_name(npz.name+".new-"+str(os.getpid()))
    as_float={"obs","past","raw","action","baseline","future","oldlp","oldmu","oldlogp","advantage","pair","weight_quarter_N"}
    with tmp.open("wb") as f:
        np.savez_compressed(f,**{n:np.asarray(x,dtype=np.float32 if n in as_float else None) for n,x in saved.items()})
    tmp.replace(npz)
    if geometry:write(folder/f"v{v:03d}-measured.json",geometry)
    write(base.with_suffix(".json"),dict(head=head,version=v,method=receipt["method"],seed=receipt["seed"],distinct_used=receipt["new_used"],
        physics_steps_reused=receipt["new_physical_steps"],response_steps_reused=receipt["new_response_physical_steps"],
        source=source,sources={str(p.relative_to(RAW)):hashlib.sha256(v).hexdigest() for p,v in payload.items()},
        native_episodes=valid_episodes,dataset_sha256=digest(npz),real_rows=len(saved["obs"]),all_five_windows=int(np.asarray(saved["valid"]).all(1).sum()),
        counterfactual=bool(geometry),new_physical_steps=0))


def manifest():
    src=DELIVERED/"first-physics-delivery.json"
    known=read(src);p=Path(known["manifest_execution_path"])
    if digest(p)!=known["manifest_sha256"]:raise ValueError("First physical member manifest hash differs")
    return read(p)["files"],DELIVERED/known["receipt"]


def group_bundle(path,need,first):
    receipt=read(path);wanted={};where={}
    for key,record in need:
        _,paths,_=files_for(record)
        for f in paths:
            if f.is_file():continue
            if first is not None:
                meta=first[str(f.relative_to(RAW))];member="objects/"+meta["sha256"]
            else:
                prefix,root=next((k,Path(v)) for k,v in receipt["roots"].items() if f.is_relative_to(Path(v)) and k.startswith(("train-","geometry-")))
                member=prefix+"/"+f.relative_to(root).as_posix();meta=None
            wanted.setdefault(member,[]).append((f,meta));where[f]=member
    retrieved={};stats=[]
    for asset in receipt["assets"]:
        if not wanted:break
        if not asset["name"].endswith(".zip"):continue
        remote=release_file(asset)
        with zipfile.ZipFile(remote) as archive:
            for member in list(wanted.keys() & set(archive.namelist())):
                data=archive.read(member)
                for f,meta in wanted.pop(member):
                    if meta and (len(data)!=meta["size"] or hashlib.sha256(data).hexdigest()!=meta["sha256"]):
                        raise ValueError("Content-addressed first-stage object differs")
                    retrieved[f]=data
        stats.append(dict(name=asset["name"],id=asset["asset_id"],size=asset["size"],digest=asset["digest"],read_bytes=remote.retrieved))
    if wanted:raise ValueError("Verified raw archive lacks scientific members: "+repr(list(wanted)[:3]))
    for key,record in need:
        batch(key,record,retrieved,dict(release=path.name,receipt_sha256=digest(path),
            actual_range_transferred_group_B=sum(x["read_bytes"] for x in stats),assets=stats))
    return len(need)


def ingest():
    first,first_proof=manifest()
    roots={}
    for p in (DELIVERED/"delivery").glob("*-v*-*.json"):
        r=read(p)
        if r.get("status")!="verified":continue
        for prefix,root in r["roots"].items():
            if prefix.startswith(("train-","geometry-")):roots[Path(root)]=p
    remote=defaultdict(list);pending=[];local=0
    for p in sorted(LEDGER.glob("*-s620?/train-*.json")):
        r=read(p);head=p.parent.name;v=r["version"]
        if r["status"]!="updated" or (OUT/head/f"v{v:03d}.json").exists():continue
        items,paths,g=files_for(r);key=(head,v)
        if all(s.is_file() for s in paths):
            try:
                batch(key,r,{},dict(kind="D57 native signed collector",update_receipt=str(p),update_sha256=digest(p)));local+=1
                continue
            except FileNotFoundError:
                pass
        release=first_proof if v==0 else roots.get(next(iter(items["A"])).parent)
        if release is not None:remote[release].append((key,r))
        else:pending.append(key)
    errors=[]
    if remote:
        with ThreadPoolExecutor(4) as workers:
            futures={workers.submit(group_bundle,p,items,first if p==first_proof else None):p for p,items in remote.items()}
            for f in as_completed(futures):
                try:count=f.result(); print("sealed",futures[f].name,count,flush=True)
                except (requests.RequestException,zipfile.BadZipFile,OSError) as e:
                    errors.append(dict(receipt=futures[f].name,error=type(e).__name__))
    count=sum(1 for _ in OUT.glob("*/v[0-9][0-9][0-9].json"))
    write(STORE/"ingest.json",dict(completed_batches=count,local_ingest_this_pass=local,release_groups_this_pass=len(remote),not_yet_published=pending,
        transport_interruption=errors,observed_unix_s=time.time()))
    print("batches",count,"local",local,"pending",len(pending),"network",errors,flush=True)
    return count


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--once",action="store_true");a=p.parse_args()
    STORE.mkdir(parents=True,exist_ok=True)
    with (STORE/"ingest.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            count=ingest()
            life=LEDGER/"training-lifecycle.json"
            if a.once or life.is_file() and count==sum(read(p)["status"]=="updated" for p in LEDGER.glob("*-s620?/train-*.json")):break
            time.sleep(35)

