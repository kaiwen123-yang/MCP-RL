"""Leave-one-learning-seed-out physical arrays with exact duplicate and counterfactual-anchor protection."""
from collections import defaultdict
import hashlib
import json

import numpy as np

from w62.learning.gpu_response.paths import CONFIG,STORE,read

SPEC=read(CONFIG)
KEYS=("obs","past","pair","mode","raw","action","baseline","future","valid","pre_next","case","episode","start_s","weight_quarter_N","position","oldlp","oldmu","oldlogp","advantage")


def hashes(rows):
    return np.asarray([hashlib.sha256(row.tobytes()).digest() for row in np.ascontiguousarray(rows)],dtype="V32")


def load_set(caps):
    parts=defaultdict(list);anchors=[];raw_indices={};offset=0
    for head,limit in sorted(caps.items()):
        for v in range(limit):
            base=STORE/"data"/head;npz=base/f"v{v:03d}.npz"
            with np.load(npz) as f:
                for key in KEYS:parts[key].append(f[key])
                count=len(f["mode"])
            parts["seed"].append(np.full(count,int(head[-4:]),np.int32))
            parts["version"].append(np.full(count,v,np.int32));parts["head"].append(np.full(count,head))
            measured=base/f"v{v:03d}-measured.json"
            if measured.exists():
                m=read(measured);anchors.append(dict(head=head,v=v,global_index=offset+m["batch_position"],measurement=m))
            raw_indices[(head,v)]=(offset,offset+count);offset+=count
    d={k:np.concatenate(v) for k,v in parts.items()}
    d["state"]=np.ascontiguousarray(np.c_[np.arcsinh(d["obs"]),d["past"],d["pair"]],dtype=np.float32)
    d["obs_hash"]=hashes(d["obs"])
    d["action_key"]=hashes(np.c_[d["state"],d["mode"].astype(np.float32),d["action"]])
    return d,anchors,raw_indices


def fold_data(d,anchors,held_seed,unique_fit_cap=None):
    train=(d["seed"]!=held_seed)&d["valid"].all(1);test=np.flatnonzero(d["seed"]==held_seed)
    held_anchors=[a for a in anchors if d["seed"][a["global_index"]]==held_seed]
    forbidden=d["obs_hash"][[a["global_index"] for a in held_anchors]]
    excluded_obs=train&np.isin(d["obs_hash"],forbidden)
    excluded_key=train&np.isin(d["action_key"],d["action_key"][test])
    idx=np.flatnonzero(train&~excluded_obs&~excluded_key)
    _,first,inv,counts=np.unique(d["action_key"][idx],return_index=True,return_inverse=True,return_counts=True)
    unique=idx[first]
    future=d["future"][idx]-d["baseline"][idx,None,:]
    y=np.zeros((len(unique),future.shape[1],future.shape[2]),np.float64)
    np.add.at(y,inv,future);y/=counts[:,None,None]
    selection=np.arange(len(unique))
    cap=SPEC["kernel"]["unique_fit_cap"] if unique_fit_cap is None else unique_fit_cap
    if len(selection)>cap:
        buckets=defaultdict(list)
        for j,row in enumerate(unique):
            key=(d["head"][row],d["case"][row],int(d["version"][row]))
            buckets[key].append((d["action_key"][row].tobytes(),j))
        rank=[]
        for key,items in sorted(buckets.items()):
            for i,(_,j) in enumerate(sorted(items)):rank.append((i,key,j))
        selection=np.asarray([j for i,key,j in sorted(rank)[:cap]])
    source=unique[selection];state=d["state"][source]
    mean=state.mean(0,dtype=np.float64).astype(np.float32);scale=np.maximum(state.std(0,dtype=np.float64).astype(np.float32),.05)
    info=dict(heldout_seed=held_seed,real_input_rows=len(idx),valid_rows_before_exclusions=int(train.sum()),
        excluded_anchor_observation_rows=int(excluded_obs.sum()),excluded_exact_heldout_state_action_rows=int(excluded_key.sum()),
        unique_real_fit_inputs_before_cap=len(unique),actual_fit_inputs=len(source),duplicate_observations_collapsed=int(len(idx)-len(unique)),
        ordinary_heldout_events=len(test),ordinary_heldout_batches=len({(d["head"][i],int(d["version"][i])) for i in test}),
        counterfactual_anchors=len(held_anchors),training_key_sha256=hashlib.sha256(d["action_key"][source].tobytes()).hexdigest())
    return dict(X=(state-mean)/scale,A=d["action"][source],M=d["mode"][source].astype(np.int64),Y=y[selection].reshape(len(source),-1).astype(np.float32),
                mean=mean,scale=scale,source_indices=source,test=test,anchors=held_anchors,info=info)

