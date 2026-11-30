"""Render complete support and query sequences for each frozen history intervention, then publish originals."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
from PIL import Image,ImageDraw

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.publish import Publisher,read
from w62.learning.collect import BASE,SOURCE_REL


def render_shuttle(support,query,case):
    name="w59-b3-"+case.lower()+"-original-e30-a01"
    model=mujoco.MjModel.from_xml_path(str(BASE/SOURCE_REL/name/"model/G1-project-go2.xml"))
    model.vis.global_.offwidth,model.vis.global_.offheight=640,360
    data=mujoco.MjData(model)
    renderer=mujoco.Renderer(model,360,640)
    camera=mujoco.MjvCamera()
    camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.distance=1.4;camera.elevation=-20;camera.azimuth=106
    rows=[]
    for d in (support,query):
        with np.load(d/"trajectory.npz") as stream:
            rows.append(stream["control"])
    rows=np.concatenate(rows)
    result=read(query/"result.json")
    start,end=result["query_start_s"],result["query_end_s"]
    pts=np.arange(0,end-1.e-8,1/25)
    ix=np.searchsorted(rows[:,0],pts).clip(0,len(rows)-1)
    cell=result["history"]["target_key"]
    movie=query/"full-shuttle.mp4"
    command=["ffmpeg","-y","-nostdin","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","640x360","-r","25",
             "-i","-","-an","-threads","1","-c:v","libx264","-crf","22","-pix_fmt","yuv420p",str(movie)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
        for frame,idx in enumerate(ix):
            r=rows[idx]
            data.qpos[:]=r[1:20]
            mujoco.mj_forward(model,data)
            camera.lookat[:]=data.qpos[:3]+[.12,0,0]
            renderer.update_scene(data,camera)
            scene=renderer.scene
            marker=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(marker,mujoco.mjtGeom.mjGEOM_BOX,np.array([.01,.01,.002]),
                  np.array([.02*(cell[0]+.5),.02*(cell[1]+.5),.001]),np.eye(3).ravel(),np.array([1.,.2,.15,.8],np.float32))
            scene.ngeom+=1
            img=Image.fromarray(renderer.render())
            draw=ImageDraw.Draw(img)
            label=f"{'support' if r[0]<start else query.name}   {r[0]:.3f} s    FR {r[79]:.1f} N   RR {r[85]:.1f} N"
            draw.rectangle((5,5,351,23),fill=(35,40,45))
            draw.text((9,7),label,fill=(250,250,250))
            ff.stdin.write(np.asarray(img).tobytes())
        ff.stdin.close()
        if ff.wait():raise RuntimeError("Shuttle video encoding failed")
    renderer.close()
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
                    "frame=best_effort_timestamp_time","-show_frames","-of","json",str(movie)],text=True))
    times=[float(frame["best_effort_timestamp_time"]) for frame in probe["frames"]]
    receipt=dict(path=str(movie),sha256=file_digest(movie),bytes=movie.stat().st_size,frames=len(times),first_pts_s=times[0],
                 last_pts_s=times[-1],fps=25,strictly_ordered=all(a<b for a,b in zip(times,times[1:])),
                 physical_query_s=[start,end],clock="Nearest following measured control-start pose and force",
                 target_world_key=cell,history_events=result["history"]["pairs"],max_pose_clock_error_s=float(np.abs(rows[ix,0]-pts).max()))
    atomic_json(query/"frame-times.json",receipt)
    return movie


def move_items(worker):
    for p in sorted(worker.ledger.glob("reachable-evaluation/*/manifest.json")):
        worker.compact(p)
        owner=p.parent.name
        for result in sorted(p.parent.glob("*/*.json")):
            row=read(result)
            d=Path(row["raw"])
            label=f"history-{owner}-{result.parent.name}-{result.stem}"
            worker.compact(result)
            if (d/"support").is_dir():
                worker.publish(label+"-support",[("support",d/"support"),("case.json",result),("evaluation-manifest.json",p)])
            for arm in row.get("arms",{}):
                prior=worker.dest/"delivery"/f"w62-E-{worker.revision}-{label}-{arm}.json"
                if prior.exists() and read(prior)["status"]=="verified":continue
                q=d/arm
                if not q.is_dir():
                    continue
                movie=q/"full-shuttle.mp4"
                rec=q/"frame-times.json"
                if not rec.exists() and (q/"result.json").exists():
                    movie=render_shuttle(d/"support",q,result.stem)
                worker.publish(label+"-"+arm,[("query",q),("case.json",result)],movie if movie.exists() else None)
    worker.commit("reachable task interpretations")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("revision")
    a=p.parse_args()
    worker=Publisher(a.revision)
    while True:
        move_items(worker)
        if (worker.ledger/"training-lifecycle.json").exists():
            state=subprocess.run(["tmux","has-session","-t","=w62-e-reachable-"+a.revision],stderr=subprocess.DEVNULL)
            if state.returncode:break
        time.sleep(45)

