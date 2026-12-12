"""Read only the frozen R1 cost ledger and matched original JSON receipts.

python -B -m p03.iros_strata --self-test [PREVIEW_DIR]
python -B -m p03.iros_strata [--cost-dir FINAL_DIR] [--output OUTPUT_DIR]
"""
import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path
from statistics import median

RUNTIME=Path("/root/autodl-tmp/MCP-RL-p03-842793922449")
TICKET=Path("/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs/P03-dev-IROS-cost-final.json")
PREVIEW=RUNTIME/"work/p03/P03-dev-IROS-cost-preview"
DEFAULT_OUT=Path(__file__).resolve().parents[2]/"work/p03/P03-dev-IROS-strata"
GROUPS={"factorial":("original","clock","reference","both"),
        "prediction":("both","load","forecast","lag40")}
EDGES={"factorial":(("original","clock"),("original","reference"),("clock","both"),("reference","both")),
       "prediction":(("both","load"),("both","forecast"),("load","forecast"),("forecast","lag40"))}
CHECKED={"load","forecast","lag40"}
MOVES=("quick","protect","lateral")
ROUTES=("return","forward","reverse")
DURATIONS=(300,500,700)


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gates(rows):
    opened=[r for r in rows if r["eval"]]
    return dict(branches=len(rows),opportunity_branches=len(opened),
        active_load_gate_branches=sum(r["active"] and bool(r["eval"]) for r in rows),
        active_gate_failed_branches=sum(r["failed"]>0 for r in rows),
        deferred_branches=sum(r["defer"]>0 for r in rows),fallback_branches=sum(r["fallback"] for r in rows),
        opportunity_ticks=sum(r["eval"] for r in rows),active_gate_failed_ticks=sum(r["failed"] for r in rows),
        deferred_ticks=sum(r["defer"] for r in rows))


def stamp(values):
    vals=[v for v in values if v is not None]
    return dict(observed=len(vals),denominator=len(values),before_release=sum(x<0 for x in vals),
        min_ms=min(vals) if vals else None,median_ms=median(vals) if vals else None,max_ms=max(vals) if vals else None)


def signals(rows):
    return {key:stamp([r["first_choice_diff_ms"] if key=="choice" else
                      r["first_native_difference_ms"].get(key) for r in rows])
            for key in ("choice","command","applied","force","xy")}


def collect(folder,stage):
    summary=read(folder/"summary.json")
    require(summary["id"]=="P03-dev-IROS-cost-"+stage and summary["phase"]==stage,"wrong cost phase")
    for name in ("records.json","pairs.json","roster.json"):
        require(sha(folder/name)==summary["hashes"][name],"frozen cost file drift "+name)
    roster=read(folder/"roster.json")
    schedule=roster["schedule"]
    if stage=="final":
        require(schedule.get("finished") is not None,"R1 not closed")
    allowed=set(roster["paths"])
    data=read(folder/"records.json")
    require(len(data)==summary["verified"],"verified denominator drift")
    refs={}
    for r in data:
        i,m,a=r["parent"],r["move"],r["arm"]
        parent=schedule["rows"][str(i)]
        p=Path(parent["folder"])/(m+"-"+a)
        require(str(p) in allowed and (i,m,a) not in refs,"missing or duplicate record")
        require(sha(p/"result.json")==r["result_sha256"],"raw receipt drift")
        raw=read(p/"result.json")
        dur=round(1000*r["pause_s"])
        require(raw["window"][1]==r["release_tick"] and 2*(raw["window"][1]-raw["window"][0])==dur
                and dur in DURATIONS and r["route"] in ROUTES and m in MOVES and
                (raw["move"],raw["arm"],raw["parent_sha256"],raw["pause_prefix"])==
                (m,a,r["parent_sha256"],r["pause_prefix"]),"scenario drift")
        digest=raw["clock_sha256"]
        require(len(bytes.fromhex(digest))==32,"invalid signal hash")
        d=raw["decisions"]
        active=a in CHECKED
        require(all(x["latest_input_tick"]<x["tick"] for x in d),"invalid gate clock")
        defer=sum(bool(x["defer"]) for x in d)
        fallback=active and any(x["fallback_to_B0"] for x in d)
        require(defer==r["deferred"] and fallback==r["fallback"],"gate mismatch")
        refs[i,m,a]=dict(parent=i,move=m,arm=a,route=r["route"],pause_ms=dur,digest=digest,
            window=raw["window"],steps=raw["steps"],complete=r["completed"],prefix=r["pause_prefix"],
            verified=r["verified_prefix"],active=active,eval=len(d),defer=defer,fallback=fallback,
            failed=sum(not x["passes"] for x in d) if active else 0)
    pairs=read(folder/"pairs.json")
    index={}
    for p in pairs:
        i,m,a,b=p["parent"],p["move"],p["left"],p["right"]
        l,r=refs[i,m,a],refs[i,m,b]
        require(l["verified"] and r["verified"] and l["prefix"]==r["prefix"] and l["window"]==r["window"]
                and l["route"]==r["route"]==p["route"] and l["pause_ms"]==r["pause_ms"]==round(p["pause_s"]*1000)
                and (i,m,a,b) not in index,"invalid pair")
        require(not p["complete_pair"] or (l["complete"] and r["complete"] and l["steps"]==r["steps"]),"unequal horizon")
        index[i,m,a,b]=p
    def block(selected):
        keys={(r["parent"],r["move"]) for r in selected}
        arm_counts={a:gates([r for r in selected if r["arm"]==a]) for a in sorted({x["arm"] for x in selected})}
        comparisons={}
        for a,b in sorted({(k[2],k[3]) for k in index}):
            matched=[index[i,m,a,b] for i,m in keys if (i,m,a,b) in index]
            if not matched:
                continue
            full=[p for p in matched if p["complete_pair"]]
            get=lambda side:[refs[p["parent"],p["move"],side] for p in full]
            left,right=get(a),get(b)
            comparisons[a+"__"+b]=dict(matched=len(matched),common_horizon=len(full),
                partial=len(matched)-len(full),same_signal_sha256=sum(x["digest"]==y["digest"] for x,y in zip(left,right)),
                same_command_exact=sum(p["same_command_exact"] for p in full),
                same_dynamics_exact=sum(p["same_dynamics_exact"] for p in full),
                left_gate=gates(left),right_gate=gates(right),first_difference=signals(full),
                partial_observed_first_difference=signals([p for p in matched if not p["complete_pair"]]))
        menus={}
        for label,arms in GROUPS.items():
            n=complete=same_hash=same_cmd=same_dyn=0
            for i,m in keys:
                if not all((i,m,a) in refs for a in arms):
                    continue
                n+=1
                links=[index.get((i,m,a,b)) for a,b in EDGES[label]]
                if any(p is None or not p["complete_pair"] for p in links):
                    continue
                complete+=1
                same_hash+=len({refs[i,m,a]["digest"] for a in arms})==1
                same_cmd+=all(p["same_command_exact"] for p in links)
                same_dyn+=all(p["same_dynamics_exact"] for p in links)
            menus[label]=dict(arms=arms,all_recorded=n,complete_comparable=complete,
                same_signal_sha256=same_hash,same_command_exact=same_cmd,same_dynamics_exact=same_dyn)
        return dict(records=len(selected),parent_action_cells=len(keys),arms=arm_counts,comparisons=comparisons,menus=menus)
    rows=list(refs.values())
    result=dict(id="P03-dev-IROS-strata",cost_stage=stage,cost_summary_sha256=sha(folder/"summary.json"),
        source_hashes=summary["hashes"],planned=summary["planned"],closed=summary["closed"],
        verified=len(rows),input_pairs=len(pairs),issues=summary["issues"],blocked=summary["blocked"],all=block(rows),
        by_action_route={m+"__"+d:block([r for r in rows if r["move"]==m and r["route"]==d])
                         for m,d in itertools.product(MOVES,ROUTES)},
        by_action_pause_ms={m+"__"+str(d):block([r for r in rows if r["move"]==m and r["pause_ms"]==d])
                            for m,d in itertools.product(MOVES,DURATIONS)},
        definitions=dict(signal="Stored clock_sha256 of signals.npz, previously verified by cost. Archives are not read again.",
            denominator="Equality and paired gate counts use complete matched physical windows only. Truncated pairs report observed differences separately.",
            gate="Opportunity means a recovery decision record. Only load, forecast and lag40 actively gate on the load check. Cautious can defer by timer.",
            time="Milliseconds from release. Negative times precede release. First choice uses committed events, command and applied use the original cost threshold.",
            equivalence="Exact command and dynamics labels are inherited from the cost ledger. Same behavior gives no evidence of predictive benefit."))
    return result


def validate(doc):
    for key in ("by_action_route","by_action_pause_ms"):
        groups=doc[key].values()
        require(sum(b["records"] for b in groups)==doc["verified"],"record partition")
        for label,p in doc["all"]["comparisons"].items():
            for metric in ("matched","common_horizon","same_signal_sha256","same_command_exact","same_dynamics_exact"):
                require(sum(g["comparisons"].get(label,{}).get(metric,0) for g in groups)==p[metric],"pair partition")
    require(sum(p["matched"] for p in doc["all"]["comparisons"].values())==doc["input_pairs"],"pair denominator")
    require(all(p["same_dynamics_exact"]<=p["same_command_exact"]<=p["common_horizon"]
                and p["same_signal_sha256"]<=p["common_horizon"] for p in doc["all"]["comparisons"].values()),"equality denominator")
    json.dumps(doc,allow_nan=False)


def self_test(preview=PREVIEW):
    """Read-only on preview. Never enter the final writer."""
    doc=collect(Path(preview),"preview")
    validate(doc)
    for k,p in read(Path(preview)/"summary.json")["pairs"].items():
        q=doc["all"]["comparisons"][k]
        require((q["matched"],q["same_command_exact"],q["same_dynamics_exact"])==
                (p["n"],p["exact_command_equivalent"],p["exact_dynamics_equivalent"]),"preview mismatch")
    return dict(passed=True,verified=doc["verified"],pairs=doc["input_pairs"],writes=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--self-test",type=Path,nargs="?",const=PREVIEW)
    parser.add_argument("--cost-dir",type=Path)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUT)
    a=parser.parse_args()
    if a.self_test is not None:
        print(json.dumps(self_test(a.self_test)))
        return
    require(os.getenv("CODEX_HOOK")=="0","remote execution environment")
    if a.wait:
        while not TICKET.exists() or read(TICKET)["state"]!="ended":
            time.sleep(30)
        require(read(TICKET)["exit_code"]==0,"cost-final technical interruption")
        return
    require(os.getenv("W61_SLOTS"),"missing lease")
    ticket=read(TICKET)
    require(ticket["state"]=="ended" and ticket["exit_code"]==0 and ticket["job"]=="P03-dev-IROS-cost-final"
            and Path(ticket["runtime"])==RUNTIME,
            "wait for successful cost-final lease closure")
    expected=Path(ticket["runtime"])/"work/p03/P03-dev-IROS-cost-final"
    folder=a.cost_dir or expected
    require(folder.resolve()==expected.resolve(),"use original cost-final receipt")
    doc=collect(folder,"final")
    validate(doc)
    doc["lease_sha256"]=sha(TICKET)
    a.output.mkdir(exist_ok=True,parents=True)
    dest=a.output/"summary.json"
    require(not dest.exists() and a.output.resolve()!=folder.resolve(),"output exists or overlaps source")
    tmp=a.output/"summary.tmp"
    with tmp.open("x",encoding="utf8") as stream:
        json.dump(doc,stream,allow_nan=False,indent=1)
    tmp.replace(dest)
    print(json.dumps(dict(path=str(dest),verified=doc["verified"],pairs=doc["input_pairs"],sha256=sha(dest))))


if __name__=="__main__":
    main()
