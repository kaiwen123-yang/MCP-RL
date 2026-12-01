"""Publish sealed W62 E originals from D57 and commit each verified compact receipt."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from s1_w59_learner_critic import atomic_json,file_digest
import publish_s1_w59 as delivery
from w61.learning.render import render
from w62.learning.policy import ROOT,SPEC,STUDY
from w62.learning.sealed_rollouts import archive_label

SUB=Path("results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning")/STUDY
TAG="w62-research"


def read(path):
    return json.loads(path.read_text())


class Publisher:
    def __init__(self,revision):
        self.revision=revision
        self.snapshot=ROOT/"work/w62/snapshots"/revision
        self.ledger=self.snapshot/SUB
        self.raw=self.snapshot/"work/w62/learning"/STUDY
        self.dest=ROOT/SUB/"runs"/revision
        self.dest.mkdir(parents=True,exist_ok=True)
        delivery.ROOT,delivery.STATE,delivery.WORK=ROOT,self.dest,self.raw
        delivery.TAG=delivery.release.TAG=TAG
        delivery.release.ROOT,delivery.release.SMALL,delivery.release.LARGE=ROOT,self.dest,self.raw
        if not (self.dest/"release.json").is_file():
            release=json.loads(delivery.github("api",f"repos/{delivery.release.REPO}/releases/tags/{TAG}"))
            atomic_json(self.dest/"release.json",dict(databaseId=release["id"],url=release["html_url"],tagName=TAG,
                                                      targetCommitish=release["target_commitish"]))

    def compact(self,path):
        dst=self.dest/path.relative_to(self.ledger)
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dst)

    def commit(self,reason):
        path=self.dest.relative_to(ROOT).as_posix()
        def run_git(*args):
            command = ["git", *args]
            result = subprocess.run(command, cwd=ROOT, stderr=subprocess.PIPE, text=True)
            if result.returncode == 0:
                return True
            if "index.lock': File exists" in result.stderr:
                # Another W62 learning writer currently owns the index. All delivery
                # receipts are durable; the next normal commit covers this directory.
                print("Deferred compact commit while the learning index is in use", flush=True)
                return False
            raise subprocess.CalledProcessError(result.returncode, command, stderr=result.stderr)

        if not run_git("add", "--", path):
            return
        diff = subprocess.run(["git", "diff", "--cached", "--quiet", "--", path], cwd=ROOT)
        if diff.returncode == 1:
            run_git("commit", "--only", "-m", f"Record W62 E {self.revision} {reason}", "--", path)
        elif diff.returncode:
            diff.check_returncode()

    def publish(self,label,items,video=None):
        identity=f"w62-E-{self.revision}-{label}"
        receipt=self.dest/"delivery"/(identity+".json")
        if receipt.exists() and read(receipt)["status"]=="verified":
            return
        delivery.publish(identity,items,video)
        self.commit(label+" verified delivery")

    def sync(self):
        for name in ("b0-e-development.json","admission.json","formal-freeze.json","training-lifecycle.json","original-continuous-v2-controls.json","curve-untrained-reference-lifecycle.json"):
            path=self.ledger/name
            if path.exists():
                self.compact(path)
        for p in self.ledger.glob("*/*.json"):
            if p.name=="initial.json" or p.name.startswith(("train-","freeze-","w62-e-curve")):
                self.compact(p)
        for p in self.ledger.glob("final-evaluation/*/*-physical.json"):
            self.compact(p)
            media=p.with_name(p.name.replace("-physical.json","-media.json"))
            if media.is_file():self.compact(media)
        from w62.learning.legacy_evidence import matched_windows,staged_controls
        matched_windows(self)
        staged_controls(self)
        from w62.learning.curve_references import compare
        compare(self)
        from w62.learning.legacy_video import local as locate_legacy_video
        locate_legacy_video(self)
        self.commit("closed physics and training receipts")
        from w62.learning.postupdate_execution import publish_prefixes
        publish_prefixes(self)
        from w62.learning.reachable_media import move_items
        move_items(self)
        dev=self.ledger/"b0-e-development.json"
        if dev.exists():
            for rec in read(dev)["episodes"]:
                d=Path(rec["path"])
                label="development-"+rec["id"].split(self.revision[:10]+"-")[-1]
                prior=self.dest/"delivery"/f"w62-E-{self.revision}-{label}.json"
                if prior.is_file() and read(prior)["status"]=="verified":continue
                if not d.is_dir():
                    continue
                media=d/"video.json"
                if rec["physical_steps"] and not media.exists():
                    render(d)
                movie=d/"complete.mp4"
                self.publish(label,
                             [("episode",d),("protocol.json",self.snapshot/"experiments/terrain_memory/w62/learning/e62-study.json"),
                              ("development.json",dev)],movie if movie.exists() else None)
        for label_dir in sorted(self.ledger.glob("*")):
            if not label_dir.is_dir() or not (label_dir/"initial.json").exists():
                continue
            label=label_dir.name
            head=self.raw/label
            last_stage=0
            previous_receipt=None
            early=(self.dest/"raw-publication-cadence.json").is_file()
            train=sorted(label_dir.glob("train-*.json"))
            for p in train:
                rec=read(p)
                version=rec["version"]
                key=archive_label(label,rec,SPEC["curve_nodes"],early)
                if key is None:continue
                proof=self.dest/"delivery"/f"w62-E-{self.revision}-{key}.json"
                new_release=not proof.is_file() or read(proof)["status"]!="verified"
                parts=[("study/formal-freeze.json",self.raw/"formal-freeze.json")]
                if previous_receipt is not None:
                    parts.append(("prior-stage/"+previous_receipt.name,previous_receipt))
                first_physics=self.dest/"first-physics-delivery.json"
                if last_stage==0 and first_physics.exists():
                    physical_receipt=self.dest/read(first_physics)["receipt"]
                    model_receipt=self.dest/"delivery"/f"w62-E-{self.revision}-all-fifteen-matched-first-updates.json"
                    parts.extend([("prior-first-batch/physical-index.json",first_physics),
                                  ("prior-first-batch/physical-release.json",physical_receipt),
                                  ("prior-first-batch/model-release.json",model_receipt)])
                elif last_stage==0:
                    parts.append(("checkpoint/policy-000.pt",head/"policy-000.pt"))
                for i in range(last_stage,version+1):
                    if i==0 and first_physics.exists():
                        continue
                    parts.append((f"updates/train-{i:03d}.json",label_dir/f"train-{i:03d}.json"))
                    collection=head/f"collection-{i:03d}.json"
                    if collection.is_file():parts.append(("collector/"+collection.name,collection))
                    for base,relative in ((head,f"policy-{i+1:03d}.pt"),(head,f"used-{i:03d}.json"),(head,f"geometry-{i:03d}"),
                                          (head,f"train-{i:03d}-A"),(head,f"train-{i:03d}-B")):
                        if (base/relative).exists():
                            parts.append((relative,base/relative))
                self.publish(key,parts)
                last_stage=version+1;previous_receipt=proof
                if new_release and early:
                    from w62.learning.retirable import extend
                    extend(self)
                    self.commit("exact closed raw paths after verified transport block")
            for p in sorted(label_dir.glob("w62-e-curve-*.json")):
                rec=read(p); d=Path(rec["raw"])
                if d.is_dir():
                    movie=d/"complete.mp4"
                    self.publish(p.stem,[("episode",d),("curve.json",p)],movie if movie.exists() else None)
        self.sync_native()
        from w62.learning.legacy_evidence import exposure
        from w62.learning.retirable import extend
        exposure(self)
        extend(self)
        if (self.dest/"curve-metrics").is_dir():
            from w62.learning.curve_figure import draw
            draw(self)
        self.commit("matched closed evaluations and exact eligible original paths")


    def sync_native(self):
        # The direct native sender and the regular scan share one native publisher.
        with (self.raw/'native-original-delivery.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            self.publish_native()

    def publish_native(self, reverse=False):
        records = list(self.ledger.glob("final-evaluation/*/*-physical.json"))
        for p in reversed(records) if reverse else records:
            r=read(p); d=Path(r["raw"])
            media=p.with_name(p.name.replace("-physical.json","-media.json"))
            if r.get("physical_samples") and not media.exists():
                continue
            self.compact(p)
            if media.exists():
                self.compact(media)
            if d.is_dir():
                label=p.name.removesuffix("-physical.json")
                files=[("episode",d),("receipt.json",p)]
                for suffix in (".json","-resolved.json"):
                    pp=p.with_name(label+suffix)
                    if pp.exists(): files.append(("native/"+pp.name,pp))
                self.publish(label,files,Path(read(media)["path"]) if media.exists() else None)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("revision")
    args=parser.parse_args()
    from w62 import release_volumes
    implementations=[Path(__file__),Path(delivery.__file__),Path(delivery.release.__file__),Path(release_volumes.__file__)]+[
        Path(__file__).with_name(n) for n in ("retirable.py","outcome.py","curve_evidence.py","curve_figure.py","legacy_evidence.py",
                                              "legacy_video.py","postupdate_execution.py","reachable_media.py","sealed_rollouts.py","curve_references.py")]
    loaded=[file_digest(p) for p in implementations]
    job=Publisher(args.revision)
    with (job.raw/"publisher.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from w62.learning.publisher_readiness import attest
        attest('primary', job)
        atomic_json(job.raw/"publisher-implementation.json",dict(pid=os.getpid(),loaded_unix_s=time.time(),
            roles=["native, curves and checkpoints","reachable query and support movies","closed original path offers"],
            implementations={str(p):sha for p,sha in zip(implementations,loaded)},primary_release=release_volumes.PRIMARY))
        print("Loaded E owner release routing",os.getpid(),loaded[3],flush=True)
        while True:
            try:
                job.sync()
            except release_volumes.TransportFailure:
                # A later pass resumes only missing Release parts from their signed file receipts.
                partial=[p.name for p in (job.dest/"delivery").glob("*.json") if read(p).get("status")!="verified"]
                atomic_json(job.raw/"last-release-transport-interruption.json",dict(observed_unix_s=time.time(),partial_receipts=partial))
                print("Temporary Release metadata or transfer connection unavailable:",len(partial),"incomplete receipts",flush=True)
                time.sleep(45)
                continue
            admission=job.ledger/"admission.json"
            if admission.exists() and read(admission)["status"]=="blocked_common_qualification":
                break
            if (job.ledger/"training-lifecycle.json").exists():
                running=subprocess.run(["tmux","has-session","-t","=w62-e-"+job.revision],
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                if running.returncode:
                    from w62.learning.outcome import study_outcome
                    if study_outcome(job):
                        break
            if loaded!=[file_digest(p) for p in implementations]:
                # Completed uploads and their server digest receipts precede an administrative publisher update.
                os.execv(sys.executable,[sys.executable,"-u","-m","w62.learning.publish",args.revision])
            time.sleep(45)

