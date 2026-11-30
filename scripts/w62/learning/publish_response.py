"""Publish completed W62 E directional physics and relate rendered frame PTS to measured events."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from s1_w59_learner_critic import atomic_json,file_digest
from w61.learning.render import render
from w62.learning.publish import Publisher,read
from w62.learning.policy import SPEC


def frame_record(out, event_s):
    movie=out/"complete.mp4"
    video=read(out/"video.json") if (out/"video.json").exists() else render(out)
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(movie)],text=True))
    pts=np.array([float(row["best_effort_timestamp_time"]) for row in probe["frames"]])
    with np.load(out/"trajectory.npz") as archive:
        trace=archive["control"]
    samples=[]
    for delta in [0.,*SPEC["geometry"]["sample_offsets_s"]]:
        when=event_s+delta
        frame=int(np.abs(pts-when).argmin())
        rid=int(np.searchsorted(trace[:,1],pts[frame]).clip(0,len(trace)-1))
        samples.append(dict(event_plus_s=delta,pts_s=float(pts[frame]),frame=frame,post_physical_s=float(trace[rid,1]),
            body_z_m=float(trace[rid,4]),normal_GRF_N=trace[rid,77:87:3].tolist(),
            plan_contact=trace[rid,103:107].tolist()))
    return dict(video_sha256=video["sha256"],video_bytes=video["bytes"],frames=len(pts),
                first_pts_s=float(pts[0]),last_pts_s=float(pts[-1]),timestamps_strictly_ordered=bool(np.all(np.diff(pts)>0)),
                samples=samples)


def main(revision):
    worker=Publisher(revision)
    report=worker.ledger/"development-measured-secants.json"
    raw=worker.raw/"paired-response-development"
    science=read(report)
    event_s=science["selected_s"]
    dev=read(worker.ledger/"b0-e-development.json")
    pts={}
    for episode in dev["episodes"]:
        path=Path(episode["path"])
        pts[path.name]=frame_record(path,event_s)
    measured=read(raw/"E-exec"/"measurement.json")
    for branch in measured["branches"]:
        path=Path(branch["raw"])
        pts["exec-"+path.name]=frame_record(path,event_s)
    pts_path=worker.ledger/"development-frame-clocks.json"
    atomic_json(pts_path,dict(scope="Actual decoded presentation timestamps mapped to post-step robot poses and simultaneous control-start force samples. Images were not rated by appearance.",
                physical_pose_alignment="First post-integration pose at or after each frame PTS; control force/contacts from the corresponding hold.",
                source_event=science["source_event"],selected_s=event_s,episodes=pts))
    worker.compact(report)
    worker.compact(pts_path)
    worker.publish("measured-execution-secants",[("matched-branches",raw),("summary.json",report),("frame-clocks.json",pts_path)])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision")
    main(parser.parse_args().revision)

