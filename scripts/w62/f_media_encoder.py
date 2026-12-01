"""Encode released W62 F evaluation frames in the original publisher's FFmpeg call."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

FFMPEG = "/usr/bin/ffmpeg"
SOURCE = Path("/root/autodl-tmp/MCP-RL-w62/work/w62/w62-f16-world-response-v4")
SOURCE_OPTIONS = [
    "-loglevel", "error", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s",
    "640x360", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-an",
    "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-crf", "23",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
]
HARDWARE_OPTIONS = [
    "-c:v", "h264_nvenc", "-threads", "1", "-preset", "p4", "-rc", "vbr",
    "-cq", "23", "-b:v", "0",
]


def encode(args):
    movie = Path(args[-1])
    relative = movie.relative_to(SOURCE)
    if args[:-1] != SOURCE_OPTIONS or len(relative.parts) != 5:
        os.execv(FFMPEG, [FFMPEG, *args])
    arm, seed, phase, branch, _ = relative.parts
    evaluation, index = phase.split("-")
    job = f"w62-f16-v4-{evaluation}-{arm}-{seed}-{index}"
    options = SOURCE_OPTIONS[:SOURCE_OPTIONS.index("-c:v")] + HARDWARE_OPTIONS + args[-5:]
    start = time.monotonic()
    with subprocess.Popen([FFMPEG, *options]) as process:
        status = process.wait()
        if status:
            return status
        encoder_pid = process.pid
    elapsed = time.monotonic() - start
    stream = json.loads(subprocess.check_output([
        "/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,nb_frames,avg_frame_rate,width,height,pix_fmt,start_time,duration,time_base:"
        "stream_tags=encoder", "-of", "json", str(movie),
    ]))["streams"][0]
    with movie.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    receipt = dict(job=job, branch=branch, mp4=str(movie), sha256=digest,
                   bytes=movie.stat().st_size, completed=datetime.now().astimezone().isoformat(),
                   publisher_pid=os.getppid(), encoder_pid=encoder_pid,
                   binary=FFMPEG, encoder="h264_nvenc", encoder_options=HARDWARE_OPTIONS,
                   wall_s_including_frame_production=elapsed, stream=stream)
    path = movie.with_name("gpu-encoder.json")
    pending = path.with_suffix(".writing")
    pending.write_text(json.dumps(receipt, indent=2) + "\n")
    pending.replace(path)
    return 0


if __name__ == "__main__":
    sys.exit(encode(sys.argv[1:]))
