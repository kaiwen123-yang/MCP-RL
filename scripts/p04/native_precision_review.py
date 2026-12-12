"""P3 48-slot reconciliation without counting a repeated prefix as a new trial.
Run only after original P3, P3U and P3F tickets have closed. Missing slots remain
visible. No actuator or physics calls. The raw original and every repair survive.
"""
import os,sys,json
from pathlib import Path
from collections import Counter
import numpy as np
from p04.native_review import audit,check,packet,read,sha,compare,ROOT

BASE=ROOT.parent
SOURCES={name:BASE/("MCP-RL-p04-"+rev)/"work/p04"/name for name,rev in (
    ("P3","f0e0a60dbb8b"),("P3U","9faa95a4ffbe"),("P3F","b00998780cf2"))}
ARMS=("guard","hold_horizon","speed_cap_rebalance")
CARDS=("xy_only_keep_yaw","xy_and_yaw_brake")

def precise(path,row,spec):
    mapped,=packet(path/"w55-f","control-*.npz",["mapped_u"])
    with np.load(path/"signals.npz") as z:
        u=z["applied_ctrl"]
    n=len(u)
    bias=np.zeros(12)
    bias[[0,3]]=[spec["bias_rad"],-spec["bias_rad"]]
    want=mapped[:n]+bias
    f=path/"precision.json"
    records=read(f)["changes"] if f.exists() else []
    check(len(records)==row["precision_changes"],"precision change count")
    peak=0;prior=-1;ratio=0.
    for item in records:
        j=item["index"]
        check(prior<j<n and np.array_equal(mapped[j],item["mapped"]),"edit order and mapped input")
        check(np.array_equal(item["bias"],bias) and np.array_equal(item["proposed"],want[j]),"bias preserved")
        lo,hi=np.asarray(item["bounds"]).T
        check(np.all((u>=lo)&(u<=hi)),"issued outside physical interval")
        illegal=set(np.flatnonzero((want[j]<lo)|(want[j]>hi)))
        check(illegal=={e["column"] for e in item["edits"]},"explicit correction set")
        for e in item["edits"]:
            col=e["column"]
            check(not bias[col] and 0<e["ulps"]<=16,"ineligible correction")
            bound=hi[col] if want[j,col]>hi[col] else lo[col]
            value=bound
            for _ in range(e["ulps"]):value=np.nextafter(value,want[j,col])
            check(value==want[j,col] and bound==e["bound"],"ULP distance")
            want[j,col]=bound
            peak=max(peak,e["ulps"])
        check(np.array_equal(want[j],item["applied"]),"explicit command")
        ratio=max(ratio,item["max_encoded_ratio"])
        check(item["verified_rows"]==190 and ratio<=1. and item["max_original_ratio"]<=1.
            and item["max_abs_pd_change_Nm"]<=item["tolerance"],"hard row proof")
        prior=j
    check(np.array_equal(u,want),"actual readback including all bias channels")
    check(peak==row["max_ulp"],"maximum ULP")
    result=dict(records=len(records),max_ulps=peak,edited_max_row_ratio=ratio,
        mapped_rows=len(mapped),applied_rows=n,rejected=None)
    reject=path/"precision-rejected.json"
    if reject.exists():
        d=read(reject)
        lo,hi=np.asarray(d["bounds"]).T
        candidate=np.asarray(d["raw"])
        check(n+1==len(mapped) and np.array_equal(mapped[-1]+bias,candidate),"failed proposal")
        error=np.maximum(lo-candidate,candidate-hi)
        check(error.max()>0 and row["stop"]=="technical_interruption","missing precision stop")
        result["rejected"]=dict(tick=d["tick"],worst_column=int(error.argmax()),excess_rad=float(error.max()),
            excess_equiv_pd_Nm=float(60*error.max()),sha256=sha(reject))
    if row["completed"]:check(row["port_verified"] and len(mapped)==n,"completed port verification")
    return result

def check_prefix(old,new):
    z={}
    with np.load(old/"signals.npz") as left,np.load(new/"signals.npz") as right:
        n=len(left["applied_ctrl"])
        for key in ("applied_ctrl","trace","measured","schedule","omega","rpy","external","raw_fz","material_soft"):
            k=n*(10 if key in ("raw_fz","material_soft") else 1)
            z[key]=bool(len(left[key])>=k and np.array_equal(left[key][:k],right[key][:k]))
    x,=packet(old/"w55-f","control-*.npz",["mapped_u"])
    y,=packet(new/"w55-f","control-*.npz",["mapped_u"])
    z["mapped_with_rejected_candidate"]=len(x)==n+1 and np.array_equal(x,y[:n+1])
    check(all(z.values()),"old prefix changed")
    return dict(verified=z,cloned_ticks=n,cloned_physical_samples=10*n)

def build(snapshot=False):
    rows=[];parents=[];pairs=[];slots=[];issues=[]
    for i in range(8):
        key=f"parent-{i:02d}"
        ref=SOURCES["P3"]/key
        if not snapshot and not (ref/"result.json").exists():raise ValueError("original P3 gate is not closed")
        exposures={};arrays={}
        for name,src in SOURCES.items():
            folder=src/key
            if not folder.exists():continue
            source=folder/"result.json"
            if snapshot and not source.is_file():source=folder/"status.json"
            check(source.is_file(),"still running "+str(folder))
            d=read(source)
            check(d["id"]==f"P04-dev-{name}-{i:02d}","parent identity")
            parents.append(dict(parent=i,group=name,status=d["status"],planned=d["planned"],
                issued=len(d["rows"]),branch_steps=d["branch_steps"],common_steps=d.get("common_plant_steps",0),
                sha256=sha(source),receipt=source.name))
            if not d["rows"]:continue
            parent=read(folder/"parent.json")
            check(parent["stamp"]==read(ref/"parent.json")["stamp"],"original stamp")
            if name!="P3":check(sha(ref/"result.json")==d["spec"]["original_result_sha256"],"old receipt pin")
            if name=="P3F":
                check(sha(SOURCES["P3U"]/key/"result.json")==d["spec"]["recovery_result_sha256"],"P3U pin")
            parent["spec"]["group"]="P3"  # physical turn evaluator on every revision
            for armcard,r in d["rows"].items():
                path=folder/armcard
                try:
                    row,arr=audit(path,parent,r)
                    row.update(physical_group=name,parent=i,armcard=armcard)
                    if name!="P3":
                        row["precision"]=precise(path,r,parent["spec"])
                    prior=exposures.setdefault(armcard,[])
                    if prior:
                        check(name=="P3U" and len(prior)==1 and prior[0]["physical_group"]=="P3"
                          and prior[0]["stop"]=="technical_interruption" and r["prefix_verified"],"repeated trial")
                        row["prefix"]=check_prefix(ref/armcard,path)
                    prior.append(row)
                    rows.append(row)
                    arrays[armcard]=arr
                except Exception as ex:
                    issues.append(dict(parent=i,armcard=armcard,group=name,error=repr(ex)))
        for card in CARDS:
            for arm in ARMS:
                name=card+"-"+arm
                attempts=exposures.get(name,[])
                slots.append(dict(parent=i,card=card,arm=arm,attempts=[r["physical_group"] for r in attempts],
                    original=next((r["success"] for r in attempts if r["physical_group"]=="P3"),None),
                    last_group=attempts[-1]["physical_group"] if attempts else None,
                    last_stop=attempts[-1]["stop"] if attempts else None,
                    last_completed=attempts[-1]["completed"] if attempts else None,
                    last_success=attempts[-1]["success"] if attempts else None))
                if arm!="guard" and name in arrays and card+"-guard" in arrays:
                    pairs.append(dict(parent=i,card=card,arm=arm,cut=500,
                        **compare(arrays[card+"-guard"],arrays[name],500)))
    check(len(slots)==48,"design denominator")
    return dict(id="P04-dev-P3U-review",snapshot=snapshot,planned=48,issues=issues,parents=parents,rows=rows,slots=slots,
        original_issued=sum(r["physical_group"]=="P3" for r in rows),
        original_success=sum(bool(s["original"]) for s in slots),issued_positions=sum(bool(s["attempts"]) for s in slots),
        missing=[s for s in slots if not s["attempts"]],replayed_prefixes=sum("prefix" in r for r in rows),
        last_completed=sum(bool(s["last_completed"]) for s in slots),
        last_success=sum(bool(s["last_success"]) for s in slots),paired_holds=pairs,
        reporting="Revision-level results and the last verified attempt by original design slot. Never pool retries as new parents.")

if __name__=="__main__":
    check(os.getenv("W61_SLOTS") and os.getenv("CODEX_HOOK")=="0","W61 required")
    report=build()
    dest=ROOT/"work/p04"/report["id"]
    dest.mkdir(parents=True,exist_ok=False)
    tmp=dest/"summary.writing"
    tmp.write_text(json.dumps(report,allow_nan=False,default=lambda a:a.tolist())+"\n")
    tmp.replace(dest/"summary.json")
    print(report["issued_positions"],report["last_completed"],report["issues"])

