"""Render a closed native W62 task after its single physics lease has been released."""
from pathlib import Path
import json
import subprocess
import sys

from s1_w59_learner_critic import atomic_json,file_digest
import render_s1_go2_r12 as video


def main(path):
    r=json.loads(path.read_text())
    directory=Path(r["raw"])
    video.SMALL=path.parent
    video.LARGE=directory.parent
    video.render(directory.name)
    mp4=directory/"full-mission-material-overlay.mp4"
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "stream=nb_frames,r_frame_rate,duration,time_base","-of","json",str(mp4)],text=True))["streams"][0]
    atomic_json(path.with_name(directory.name+"-media.json"),dict(path=str(mp4),bytes=mp4.stat().st_size,
                sha256=file_digest(mp4),physical_s=r["physical_s"],stream=stream))


if __name__=="__main__":
    main(Path(sys.argv[1]))

