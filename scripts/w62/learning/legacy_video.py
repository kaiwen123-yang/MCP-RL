"""Locate native 5 kHz material events in the presentation timestamps of each full R12 video."""
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from s1_w59_learner_critic import atomic_json


def read(path):
    return json.loads(path.read_text())


def measured_pts(movie):
    raw=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "packet=pts:stream=time_base,nb_frames,r_frame_rate","-of","json",str(movie)],stderr=subprocess.DEVNULL)
    data=json.loads(raw)
    stream=data["streams"][0]
    stamp=sorted(int(p["pts"]) for p in data["packets"])
    if len(stamp)!=int(stream["nb_frames"]) or len(stamp)!=len(set(stamp)):
        raise ValueError("Video frame count and unique packet presentation timestamps disagree")
    return np.asarray(stamp)*float(Fraction(stream["time_base"])),stream


def snapshot(native,media,event_lines,clock,qpos,grf,pts,stream):
    mech=native["mechanism"]
    selected=np.unique(np.r_[np.searchsorted(clock,np.arange(0,clock[-1],1/30.)),len(clock)-1])
    if len(selected)!=len(pts):raise ValueError("Native renderer selection and actual video packet counts disagree")
    shown=clock[selected]
    scores={target["id"]:target for target in mech["targets"]}
    ids={tuple(t["matched"][0]):key for key,t in scores.items() if t["matched"]}
    target_key=tuple(mech["targets"][0]["world_key"])
    collected=[]
    for raw in event_lines:
        r=json.loads(raw)
        if tuple(r["key"])!=target_key:continue
        triple=(r["source_id"],r["release_id"],r["target_id"])
        if triple not in ids:continue
        stages={}
        for label,event_id,at in (("source",r["source_id"],r["source_s"]),("release",r["release_id"],r["release_s"]),("target",r["target_id"],r["target_s"])):
            i=int(np.argmin(np.abs(shown-at)));j=int(selected[i])
            stages[label]=dict(event_id=event_id,material_event_s=at,frame_index=i,presentation_s=float(pts[i]),
                displayed_robot_state_s=float(shown[i]),body_xyz_m=qpos[j,:3].tolist(),
                body_quaternion_wxyz=qpos[j,3:7].tolist(),measured_foot_vertical_forces_N=grf[j,:,2].tolist())
        collected.append(dict(target=ids[triple],world_key=list(target_key),source_leg=r["source_leg"],target_leg=r["target_leg"],
            source_n_force_N=r["source_N"],target_n_force_N=r["target_N"],free_interval_s=r["gap_s"],
            exact_overlap_m2=r["exact_overlap_m2"],frames=stages))
    if len(collected)!=len(ids):raise ValueError("A scored event identity is missing from the physical opportunity ledger")
    return dict(attempt=native["attempt"],head=media.get("head"),video_sha256=media["sha256"],
        frames=len(pts),fps=stream["r_frame_rate"],presentation_timebase=stream["time_base"],
        first_pts_s=float(pts[0]),last_pts_s=float(pts[-1]),last_robot_state_s=float(shown[-1]),
        scored_targets=mech["requested"],achieved_targets=mech["achieved"],registered_world_cell=list(target_key),
        first_achieved_triple_per_target=sorted(collected,key=lambda r:r["target"]),
        targets_without_match=[key for key,t in scores.items() if not t["achieved"]],
        evidence="Per target, first triple in the unmodified scorer, selected by its source/release/reload event IDs. Timestamp is the nearest rendered 500 Hz robot state and the MP4 packet's presentation timestamp. Normal force at the material event and whole-foot forces at the video frame have distinct spatial and time support.")


def local(worker):
    for path in sorted(worker.ledger.glob("final-evaluation/*/*-physical.json")):
        if not any("-"+gap+"-u" in path.stem for gap in ("short","recovered")):continue
        r=read(path);name=path.name.removesuffix("-physical.json")
        out=worker.dest/"legacy-video-events"/(name+".json")
        if out.is_file() or not (r.get("mechanism") or {}).get("targets"):continue
        media=path.with_name(name+"-media.json");original=path.with_name(name+".json")
        if not media.exists() or not original.exists():continue
        d=Path(r["raw"]);m=read(media);movie=Path(m["path"]);source=d/r["mechanism"]["ledger"];track=d/"trajectory.npz"
        if not all(p.is_file() for p in (movie,source,track)):continue
        pts,stream=measured_pts(movie)
        with np.load(track) as robot,gzip.open(source,"rt") as events:
            item=snapshot(read(original),dict(m,head=r["head"]),events,robot["time"],robot["qpos"],robot["actual_grf"],pts,stream)
        item.update(case=r["case"],interval=r["stage"],entry=r["condition"],
                    trajectory_source_sha256=read(original)["trajectory"]["sha256"],
                    opportunity_ledger_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_access="D57 recorded originals")
        atomic_json(out,item)

