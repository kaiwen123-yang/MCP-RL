"""P3F. Only the never-launched siblings of an already sealed rejection.
Each branch sees the same exact original COW state, including command bias.
A verified pre-application rejection is terminal for that branch alone.
"""
import sys
import numpy as np
from p04 import native_p1 as p,native_p3 as turn,native_precision as port
from p03.f_clock import sha,require

RECOVERY=p.ROOT.parent/"MCP-RL-p04-9faa95a4ffbe/work/p04/P3U"
ERRORS=("ValueError: port error exceeds 16 neighboring FP64 values",
        "ValueError: biased channel out of range")

def design(i):
    spec=port.design(i)
    new=RECOVERY/f"parent-{i:02d}"
    original=port.SOURCE/f"parent-{i:02d}"
    old=p.read(original/"result.json");retry=p.read(new/"result.json")
    require(retry["status"]=="reconcile" and retry["spec"]["original_result_sha256"]==sha(original/"result.json"),
            "interrupted P3U only")
    failure=retry["rows"][retry["active"]]
    require(failure["stop"]=="technical_interruption" and failure["error"].strip().endswith(ERRORS),
            "not an eligible strict precision refusal")
    first=retry["rows"][spec["original_failed"]]
    require(first["prefix_verified"] and len(first["prefix_fields"])==10
            and all(first["prefix_fields"].values()),"old prefix not recovered")
    require(first["clock_sha256"]==sha(new/spec["original_failed"]/"signals.npz"),"recovery signals changed")
    require(isolate({},new/retry["active"],failure),"unverified prior refusal")
    require(p.read(new/"parent.json")["stamp"]==p.read(original/"parent.json")["stamp"],"different parent")
    remaining=[]
    for arm in ("hold_horizon","speed_cap_rebalance","guard"):
        for card in spec["cards"]:
            k=card+"-"+arm
            if k in old["rows"] or k in retry["rows"]:continue
            for folder in (original,new):
                require(not (folder/k).exists() and not (folder/(k+".error")).exists(),"uncertain branch history")
            remaining.append((arm,[card]))
    require(remaining and len(remaining)==retry["unissued"],"no new siblings")
    spec.update(group="P3F",protocol="P04-dev-P3F",planned=len(remaining),batches=remaining,
        recovery_result_sha256=sha(new/"result.json"),already_issued=sorted(set(old["rows"])|set(retry["rows"])))
    return spec

def isolate(status,path,row):
    if not (row.get("error") or "").strip().endswith(ERRORS):return False
    fields=p.read(path/"precision-rejected.json")
    t=fields["tick"]
    u=np.asarray(fields["raw"]);box=np.asarray(fields["bounds"])
    a=row["window"][0];count=t-a
    check=bool(count*10==row["steps"] and row["ticks"]==count+1 and
        row["hard"] and row["hard"]["samples"]==count+1 and row["hard"]["bad_ticks"]==0 and
        np.any((u<box[:,0])|(u>box[:,1])))
    if not check:return False
    with np.load(path/"signals.npz") as z:
        ctrl=z["applied_ctrl"]
        if len(ctrl)!=count or not np.all((ctrl>=box[:,0])&(ctrl<=box[:,1])):return False
    status.setdefault("rejected",{})[path.name]=dict(tick=t,max_excess_rad=float(np.maximum(
        box[:,0]-u,u-box[:,1]).max()),applied_ticks=count,rejected_sha256=sha(path/"precision-rejected.json"))
    return True

def verify(status,path,arm,card,row):
    if row.get("hold_violation") or row.get("unbound_lift_ticks"):return "permission_mismatch"
    if row.get("completed") and not row.get("port_verified"):return "precision_verification_failure"

if __name__=="__main__":
    p.run(design(int(sys.argv[1])),control=port.Precision,setup=turn.setup,select=port.select,
          configure=port.configure,verify=verify,isolate=isolate)

