#!/bin/sh
# Install as the project environment's ffmpeg for the long-running W62 publisher.
for movie do :; done
case "$movie" in
    /root/autodl-tmp/MCP-RL-w62-learning/work/w62/snapshots/93c793039076/work/w62/learning/w62-e-b0-execution-v1/curve-originals/w62-e-curve-*/complete.mp4 | \
    /root/autodl-tmp/MCP-RL-w62/work/w62/w62-f16-world-response-v4/*/*/final-*/frozen/full-trajectory.mp4 | \
    /root/autodl-tmp/MCP-RL-w62/work/w62/w62-f16-world-response-v4/simultaneous/*/factorial-*/A[01]C[01]/full-trajectory.mp4)
        exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/f_media_encoder.py "$@"
        ;;
esac
exec /usr/bin/ffmpeg "$@"
