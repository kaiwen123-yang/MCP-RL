"""Causal landmarks from closed B0 tasks, with the actual F terminal physical payment."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from w62.joint.campaign import objective
from w62.material.belief import SpectrumPrior,WorldBelief
from w62.material.short_response import Model
from w62.motion.b0 import RADIUS,CELL,HALF_SOLE
from w62.motion.world import DT

ROOT=Path(__file__).resolve().parents[3]
STORE=ROOT/"work/w62/value-role-v1"
SPEC=json.loads((ROOT/"experiments/terrain_memory/w62/material/value-role.json").read_text())
SOURCES=json.loads((ROOT/"experiments/terrain_memory/w62/material/value-role-sources.json").read_text())
A2=Path("/root/autodl-tmp/MCP-RL-w62/work/w62/response-a2-v1/a2-6247.pt")
MATERIAL=Path("/root/autodl-tmp/MCP-RL-w61-material/work/w61/material/weights.pt")
MS=SPEC["horizons_ms"]
FAMILIES=("fixed","library","cpg_style","w61_decoder","b1","b1_material","hybrid","multistart")
SCALE_A=np.array([.022,.015,.004,.08])


def sha_file(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()


def key(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def family(name):
    if name.startswith("w62-b0-dev-"):return "library"
    return name.split("-")[1]


def motion_rows(directory):
    with np.load(directory/"trajectory.npz") as z:
        cols=str(z["fields"]).split(",")
        if cols[:4]!=["t","qpos19","qvel18","applied_ctrl12"] or cols[-1]!="ctl_wall_s":
            raise ValueError(f"Different motion recorder fields: {directory}: {cols}")
        return z["control"][:,:-1].astype(np.float32)


def legal_sole_samples(support,query):
    parts=[]
    for directory in (support,query):
        for path in sorted(directory.glob("material-*.npz")):
            with np.load(path) as z:
                foot=z["foot"]
                if len(foot)%40:
                    raise ValueError(f"Recorded chunk is not aligned to the original 8ms measurement clock: {path}")
                # The exact original A2 observer samples the end of each 40-step group.
                # Only public strip membership and measurable bottom coordinates enter the observer.
                parts.append(np.asarray(foot[39::40,1:18],np.float64))
    return np.concatenate(parts)


def task_features(trace,index,start_ix,home,target,method,mode,action):
    hist=trace[start_ix:index+1].astype(np.float64)
    row=hist[-1]
    feet=hist[:,62:74].reshape(-1,4,3);forces=hist[:,74:86].reshape(-1,4,3)
    covered=np.all(np.abs(feet[:,:,:2]-target)<HALF_SOLE+CELL/2,axis=2)
    loaded=covered & (forces[:,:,2]>1.)
    contact_stats=[]
    for leg in (1,3):
        loads=np.flatnonzero(loaded[:,leg])
        contact_stats.extend([float(len(loads)>0),(row[0]-hist[loads[-1],0]) if len(loads) else 0.,
                              float(loaded[-1,leg]),float(np.sum(loaded[:,leg])*DT)])
    past_work=np.abs(hist[:-1,26:38]*hist[:-1,50:62]).sum()*DT
    past_slip=(np.linalg.norm(np.diff(feet[:,:,:2],axis=0),axis=2)*hist[:-1,98:102]).sum()
    return np.r_[row[0]-hist[0,0],home,row[1:3]-home,np.max(hist[:,1])-home[0],
                 np.max(forces[:,:,2]),past_work,past_slip,(feet[-1,:,:2]-target).ravel(),contact_stats,
                 [float(method==m) for m in FAMILIES],mode,action]


def response_features(tr,mats,points,prior,weights,model,null):
    bank=WorldBelief(prior.normal_spectrum(np.zeros(3)),prior.tau);mi=0
    features={}; mismatch=0
    for lm,idx,t,ev in points:
        while mi<len(mats) and mats[mi,0]<=t+1e-7:
            row=mats[mi];xyz=row[5:17].reshape(4,3);xy=xyz[:,:2]
            soft=(xy[:,0]>=.8+HALF_SOLE)&(xy[:,0]<=2.2-HALF_SOLE)&(np.abs(xy[:,1])<=.6-HALF_SOLE)
            mismatch+=int(np.sum(soft!=row[1:5].astype(bool)))
            bank.observe(dict(dt=.008,soft=soft,xy=xy,bottom=xyz[:,2]))
            mi+=1
        prev=tr[idx-1].astype(float);now=tr[idx].astype(float)
        # In the W62 motion recorder qpos/qvel are pre-control. Previous command
        # and solved force are from the preceding hold of the same trajectory.
        pos,vel=now[1:20],now[20:38]
        feet=now[62:74].reshape(4,3)
        hz=[]
        for leg,xy in enumerate(feet[:,:2]):
            part=bank.response(xy,.0005,.02,leg)
            hz.extend([1000*part["residual_m"],part["cross_fraction"]])
        am=np.asarray(ev["action"])/SCALE_A;mode=int(ev["mode"])
        state=np.r_[pos[2:],vel,prev[38:50]-pos[7:],prev[86:98]/100,prev[74:86]/100,
                    (feet-pos[:3]).ravel(),hz,now[98:102],np.eye(3)[mode],am,t-ev["time_s"]]
        inp=np.asarray([np.r_[state,h/1000] for h in MS])
        xt=torch.as_tensor(inp,dtype=torch.float32)
        xt=(xt-weights["x_mean"])/weights["x_scale"]
        with torch.no_grad():
            response=(model(xt)*weights["y_scale"]+weights["y_mean"]).numpy().ravel()
            random=(null(xt)*weights["y_scale"]+weights["y_mean"]).numpy().ravel()
        # Same declared causal state in every readout. Keep family flags outside the cached response.
        features[lm]=(state,response,random)
    return features,key(mats),mismatch


def frozen_models():
    if sha_file(A2)!=SPEC["frozen_a2_sha256"]:raise ValueError("The frozen A2 weights differ")
    weights=torch.load(A2,map_location="cpu",weights_only=True)
    model=Model(weights["x_mean"].numel(),weights["y_mean"].numel())
    model.load_state_dict(weights["state"]);model.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6248);null=Model(weights["x_mean"].numel(),weights["y_mean"].numel()).eval()
    prior=SpectrumPrior(MATERIAL,SPEC["fixed_material_prior_seed"])
    return weights,model,null,prior


def extract():
    begin=time.monotonic();torch.set_num_threads(1)
    weights,model,null,prior=frozen_models()
    protocol=json.loads((ROOT/"experiments/terrain_memory/w62/motion/history-dev-v1.json").read_text())
    target=(np.asarray(protocol["world_key"])+.5)*CELL
    cohort=[];cache={};xbuf=[];fbuf=[];nbuf=[];labels=[];groups=[];landmarks=[];coverage=[]
    for nr,name in enumerate(SOURCES["episodes"]):
        parent=Path(name["source"]);result=json.loads((parent/"query/result.json").read_text())
        support=json.loads((parent/"support/support-result.json").read_text())
        if result["history"]["gap_class"]!="short":raise ValueError("Mixed terminal-payment task")
        p=motion_rows(parent/"support");q=motion_rows(parent/"query");tr=np.concatenate([p,q])
        rows=json.loads((parent/"query/b0-decisions.json").read_text())
        physical=key(tr)
        issued=hashlib.sha256(json.dumps([[r["time_s"],r["mode"],r["action"]] for r in rows],separators=(',',':')).encode()).hexdigest()
        c=objective(result,None)[0]
        item=dict(**name,physical_trace_sha256=physical,action_trace_sha256=issued,
                  support_digest=key(p),query_digest=key(q),physical_result_sha256=sha_file(parent/"query/result.json"),
                  true_physical_terminal_cost=c,terminal_return=-c,task_success=bool(result["success"]),
                  terminal_kind=result["reason"],route_returned=bool(result["route_returned"]),
                  completed_full_window=bool(result["completed_query_window"]),query_steps=result["query_steps"],
                  history_matches=int(result["history"]["matches"]),landmarks=[])
        method=family(parent.name);home=np.asarray(support["home"]);qstart=float(result['query_start_s'])
        points=[]
        for lm in SPEC["landmark_seconds_after_support"]:
            idx=int(np.searchsorted(tr[:,0].astype(float),qstart+lm-1.e-6))
            if idx>=len(tr) or idx==0:continue
            t=float(tr[idx,0])
            act_i=np.searchsorted([r["time_s"] for r in rows],t+1.e-7,side="right")-1
            if act_i>=0:points.append((lm,idx,t,rows[act_i]))
        if (physical,issued) not in cache:
            mats=legal_sole_samples(parent/'support',parent/'query')
            cache[physical,issued]=response_features(tr,mats,points,prior,weights,model,null)
        features,digest,mismatch=cache[physical,issued]
        item["consumed_8ms_measurement_stream_sha256"]=digest
        item["strip_mask_disagreements"]=mismatch
        for lm,idx,t,ev in points:
            state,f,n=features[lm]
            task=task_features(tr,idx,len(p),home,target,method,int(ev['mode']),np.asarray(ev['action']))
            xbuf.append(np.r_[state,task]);fbuf.append(f);nbuf.append(n);labels.append([-c,int(result['success'])])
            groups.append(nr);landmarks.append(lm);item['landmarks'].append(lm)
        cohort.append(item);coverage.append(len(points))
        print(nr+1,len(SOURCES['episodes']),name['id'],len(points),physical[:12],flush=True)
    STORE.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(STORE/"landmark-rows.npz",state=np.asarray(xbuf),response=np.asarray(fbuf),random=np.asarray(nbuf),
                        target=np.asarray(labels),trial=np.asarray(groups),landmark=np.asarray(landmarks))
    (STORE/"landmark-sources.json").write_text(json.dumps(dict(episodes=cohort,
        physical_landmarks_requested=len(cohort)*len(SPEC["landmark_seconds_after_support"]),physical_landmarks_observed=sum(coverage),
        frozen_A2=str(A2),frozen_A2_sha256=sha_file(A2),frozen_material_prior_sha256=sha_file(MATERIAL),
        extraction_wall_s=time.monotonic()-begin),indent=2)+"\n")


if __name__=="__main__":
    extract()

