"""Render a closed native W62 task after its single physics lease has been released."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys

from s1_w59_learner_critic import atomic_json,file_digest
import render_s1_go2_r12 as video


def render(path):
    r=json.loads(path.read_text())
    directory=Path(r["raw"])
    video.SMALL=path.parent
    video.LARGE=directory.parent
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    video.render(directory.name, nvenc=True)
    asset = json.loads((directory / "video-asset.json").read_text())
    mp4 = Path(asset["path"])
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "stream=nb_frames,r_frame_rate,duration,time_base:stream_tags=encoder","-of","json",str(mp4)],text=True))["streams"][0]
    atomic_json(path.with_name(directory.name+"-media.json"),dict(path=str(mp4),bytes=mp4.stat().st_size,
                encoder=asset["encoder"],frame_count=asset["frame_count"],sha256=file_digest(mp4),physical_s=r["physical_s"],stream=stream))


def main(path):
    # Both the original registry and the independent earned-physics dispatcher may
    # hand off the same completed learned case. Only one process renders its movie.
    if '-v032-' not in path.name:
        return render(path)
    locks = Path('/root/autodl-tmp/MCP-RL-w62/work/w62/earned-final-physics/media-locks')
    locks.mkdir(parents=True, exist_ok=True)
    with (locks/(path.stem+'.lock')).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        receipt = path.with_name(path.name.removesuffix('-physical.json')+'-media.json')
        if not receipt.exists():
            render(path)


if __name__=="__main__":
    main(Path(sys.argv[1]))

