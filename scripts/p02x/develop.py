"""Run an isolated, non-promoting development node. No worktree shares the frozen work directory."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

from .resident import ROOT, PLAN, DATA, head


def develop(lane):
    if lane not in range(1,9) or os.getenv("CODEX_HOOK")!="1" or not os.getenv("W61_SLOTS"):
        raise ValueError("development disabled or no lease")
    cmd=shutil.which("codex")
    if not cmd:
        raise ValueError("codex unavailable")
    sha=head()
    out=ROOT.parent/("MCP-RL-p02x-dev-"+sha[:10]+"-"+str(lane))
    with (DATA/"writer").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if out.exists():
            raise FileExistsError(out)
        sp.run(["git","worktree","add","--detach",str(out),sha],check=True,cwd=ROOT)
    prompts=json.loads((PLAN/"development.json").read_text())
    prompt=prompts["common"]+"\n"+prompts[str(lane)]
    env=os.environ.copy()
    for key in ("PYTHONPATH","GH_TOKEN","GITHUB_TOKEN","SSH_AUTH_SOCK","GIT_DIR","GIT_WORK_TREE"):
        env.pop(key,None)
    env["CUDA_VISIBLE_DEVICES"]=""
    sp.run([cmd,"exec","--sandbox","workspace-write",prompt],cwd=out,env=env,check=True)
    files=sp.check_output(["git","status","--porcelain","--untracked-files=all"],cwd=out,text=True)
    if not files.strip() or sp.check_output(["git","rev-parse","HEAD"],cwd=out,text=True).strip()!=sha:
        raise ValueError("missing draft or head changed")
    sp.run(["git","diff","--check"],check=True,cwd=out)
    return dict(ok=True,stage="draft_only",passed=False,worktree=str(out),base=sha,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                changes=files.splitlines(),requires=["independent tests","E30","freeze"])


if __name__=="__main__":
    print(json.dumps(develop(int(sys.argv[1]))))
