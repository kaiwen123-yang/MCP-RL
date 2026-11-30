"""Deliver the completed four-branch timing diagnostic and its measured clocks from D57."""
import argparse
from pathlib import Path

from w62.learning.publish import Publisher,read
from w62.learning.publish_response import frame_record
from s1_w59_learner_critic import atomic_json


def publish(revision):
    worker=Publisher(revision)
    closed=worker.ledger/"release-margin-development.json"
    report=read(closed)
    clocks={}
    for r in report["branches"]:
        d=Path(r["raw"])
        if r["physical_steps"] and r["replayed_prefix_s"] is not None:
            clocks[d.name]=frame_record(d,r["replayed_prefix_s"])
    frames=worker.ledger/"release-margin-frame-times.json"
    atomic_json(frames,clocks)
    worker.compact(closed);worker.compact(frames)
    worker.publish("release-margin-development",[("branches",worker.raw/"release-margin-development"),
        ("summary.json",closed),("video-frame-clocks.json",frames)])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("revision")
    publish(p.parse_args().revision)

