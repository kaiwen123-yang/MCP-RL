"""P03-dev-A02. Read-only contact attribution after AB01-a ends, including partial files."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
from .ab import ROOT, MPM, PROBES, checked, put, sha, probes
from .ab_a import cases, contrast, metrics

ID = "P03-dev-A02"
SOURCE = "17722c759943e0535906e768c38ad458c900d2cc"
RUNTIME = Path("/root/autodl-tmp")/("MCP-RL-p03-"+SOURCE[:12])
INPUT = RUNTIME/"work/p03/P03-dev-AB01/a"
TICKET = Path("/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs/P03-dev-AB01-a.json")


def read(path):
    return json.loads(path.read_bytes())


def recover(meta,raw):
    """Independently sum selected-particle snapshots and recover event-aligned traces."""
    dt = float(raw["dt_s"])
    f = raw["fz_N"]
    v = raw["diag"]
    counts = raw["counts"]
    if not (len(f)==meta["substeps"]==12000*meta["factor"] and
            dt==meta["dt_s"] and abs(dt*len(f)-.24)<1.e-12):
        raise ValueError("time or step count")
    rebuilt = metrics(raw)
    for field in ("raw_peak_N","peak_N","impulse_Ns","curve_N","pause_force_max_N"):
        if not np.allclose(rebuilt[field],meta[field],rtol=1e-10,atol=1e-12):
            raise ValueError("trace disagrees with "+field)
    width = round(.0008/dt)
    out = []
    for j,s in enumerate([round(.04/dt),round(.16/dt)]):
        pulse = f[s:s+100*width]
        active = np.flatnonzero(pulse>1e-5)
        if len(active)==0:
            out.append(None)
            continue
        t = int(s+np.argmax(pulse))
        first = int(s+active[0])
        snapshots = {}
        for event,idx in (("first",first),("peak",t)):
            x = raw[f"{event}_{j}"].astype(float)
            count = int(counts[idx,3])
            exact = len(x)==count
            if not 0<len(x)<=count or not np.isfinite(x).all():
                raise ValueError("snapshot size or finite")
            if len(np.unique(x[:,0]))!=len(x) or x[:,0].min()<0 or x[:,0].max()>=meta["points"]:
                raise ValueError("particle identity")
            delta = float(x[:,1].sum()-f[idx]) if exact else None
            if exact and abs(delta)>1e-4*max(1.,abs(f[idx])):
                raise ArithmeticError("particle force checksum")
            snapshots[event] = dict(ids=set(x[:,0].astype(int)) if exact else None,
                count=count,complete=exact,sum_minus_total_N=delta,
                force_concentration_top10=float(np.sort(x[:,1])[-10:].sum()/f[idx]) if exact else None,
                mean_incoming_vz_m_s=float(x[:,3].mean()) if exact else None,
                mean_kirchhoff_Pa=float(x[:,2].mean()) if exact else None)
        # The original 100 * 0.8 ms bins remain untouched for the scientific checks.
        # The first 16 ms relative to first reaction are for timing attribution only.
        aligned = f[first:first+20*width] if first+20*width<=s+100*width else None
        out.append(dict(peak_N=float(f[t]),tick=t,peak_end_ms=(t-s+1)*dt*1000.,
            first_ms=(first-s)*dt*1000.,count=int(counts[t,3]),
            mean_N=float(f[t]/counts[t,3]),parts=v[t,:3].tolist(),
            count_parts=counts[t,:3].tolist(),projection_max_m=float(v[t,5]),
            first800_Ns=float(f[first:first+width].sum()*dt),snapshot=snapshots,
            aligned=aligned.reshape(20,width).mean(1) if aligned is not None else None,
            peak_neighborhood_Ns=[rebuilt["strokes"][j]["peak"][f"centered_{us}us"]["impulse_Ns"]
                                  for us in (200,400,1000)]))
    return out


def decompose(x,y):
    if x is None or y is None:
        return None
    dn = (x["count"]-y["count"])*(x["mean_N"]+y["mean_N"])/2
    du = (x["mean_N"]-y["mean_N"])*(x["count"]+y["count"])/2
    delta = x["peak_N"]-y["peak_N"]
    if abs(dn+du-delta)>1e-8:
        raise ArithmeticError("count decomposition")
    snapshots = {}
    for e in ("first","peak"):
        a,b = x["snapshot"][e]["ids"],y["snapshot"][e]["ids"]
        snapshots[e]=len(a&b)/len(a|b) if a and b else None
    l2 = None
    if x["aligned"] is not None and y["aligned"] is not None:
        l2 = float(np.linalg.norm(x["aligned"]-y["aligned"])/np.linalg.norm(y["aligned"]))
    return dict(delta_N=delta,relative=delta/y["peak_N"],count_term_N=dn,
        mean_force_term_N=du, parts_delta_N=(np.array(x["parts"])-y["parts"]).tolist(),
        particle_index_jaccard=snapshots,
        first_ms_delta=x["first_ms"]-y["first_ms"],peak_ms_delta=x["peak_end_ms"]-y["peak_end_ms"],
        impulse_delta_Ns=(np.array(x["peak_neighborhood_Ns"])-y["peak_neighborhood_Ns"]).tolist(),
        first800_delta_Ns=x["first800_Ns"]-y["first800_Ns"],
        diagnostic_first16ms_aligned_relative_L2=l2)


def grid_pairs():
    for f,g,p in itertools.product((1,2,4),(32,64),(0,1)):
        x=f"s{f}-g{g}-p{p}"
        if f<4:
            yield "time",x,f"s{2*f}-g{g}-p{p}"
        if g==32:
            yield "geometry_precision",x,f"s{f}-g64-p{p}"
        if p==0:
            yield "phase",x,f"s{f}-g{g}-p1"


def attribution(rows,states):
    contrasts,groups = {},{}
    for axis,x,y in grid_pairs():
        keys=[key+f"-r{rep}" for rep in (1,2) for key in (x,y)]
        if not all(k in rows for k in keys):
            continue
        a,b,c,d = keys
        out = dict(first=x,reference=y,
                   absolute_clock=[contrast(rows[a],rows[b]),contrast(rows[c],rows[d])],strokes=[])
        for j in (0,1):
            group = groups.setdefault(f"{axis}_stroke{j+1}",dict(n=0,unloaded=0,
                both_over_5pct=0,separated_from_observed_repeat=0,
                larger_count_term_both_repeats=0,larger_mean_force_term_both_repeats=0,
                mixed_terms=0))
            left,right = [decompose(states[i][j],states[k][j]) for i,k in ((a,b),(c,d))]
            if left is None or right is None:
                group["unloaded"]+=1
                out["strokes"].append(None)
                continue
            fx,fy,gx,gy = [states[k][j]["peak_N"] for k in keys]
            span = max(abs(fx-gx),abs(fy-gy))
            diff = [left["delta_N"],right["delta_N"]]
            exceeds = min(abs(left["relative"]),abs(right["relative"]))>.05
            separated = bool(exceeds and diff[0]*diff[1]>0 and min(map(abs,diff))>span)
            dominant = None
            group["n"]+=1
            group["both_over_5pct"]+=int(exceeds)
            if separated:
                group["separated_from_observed_repeat"]+=1
                cnt = [abs(q["count_term_N"])-abs(q["mean_force_term_N"]) for q in (left,right)]
                dominant = ("larger_count_term_both_repeats" if min(cnt)>0 else
                            "larger_mean_force_term_both_repeats" if max(cnt)<0 else "mixed_terms")
                group[dominant]+=1
            out["strokes"].append(dict(repeats=[left,right],repeat_max_N=span,
                separated=separated,larger_term=dominant))
        contrasts[x+"_vs_"+y]=out
    census={}
    for k,strokes in states.items():
        profile=[]
        for q in strokes:
            if q is None:
                profile.append(None)
                continue
            snap={e:{key:v for key,v in u.items() if key!="ids"} for e,u in q["snapshot"].items()}
            profile.append(dict({key:v for key,v in q.items() if key not in ("aligned","snapshot")},snapshot=snap))
        census[k]=profile
    return dict(groups=groups,comparisons=contrasts,profiles=census)


def main():
    if os.getenv("CODEX_HOOK")!="0" or not os.getenv("W61_SLOTS"):
        raise RuntimeError("W61 lease required")
    ticket = read(TICKET)
    if ticket["state"]!="ended" or ticket["runtime"]!=str(RUNTIME):
        raise RuntimeError("AB01-a must end in frozen runtime first")
    issue = read(INPUT/"issued.json")
    if issue["source"]!=SOURCE or issue["id"]!="P03-dev-AB01" or issue["lane"]!="a":
        raise ValueError("source identity")
    for name,expected in issue["files"].items():
        if sha(RUNTIME/"scripts/p03"/name)!=expected:
            raise ValueError("source file changed")
    dest=ROOT/"work/p03"/ID
    dest.mkdir(parents=True,exist_ok=False)
    run=dict(id=ID,started=time.time(),source=subprocess.check_output(["git","rev-parse","HEAD"],
        cwd=ROOT,text=True).strip(),parent=SOURCE,parent_dir=str(INPUT),ticket_sha256=sha(TICKET),
        parent_exit_code=ticket["exit_code"],deadline=None,wall_deadline_enabled=False,
        kill_on_conversation_end=False,slots=os.environ["W61_SLOTS"],M1=False,calibrated=False,
        scope="post hoc contact attribution at the separate own peaks. No M1 substitution.",
        diagnostic_rule="same sign, both |relative| >5%, both absolute differences exceed larger repeat span",
        force_decomposition="N x mean contribution. Midpoint average assigns the exact count and mean terms.",
        signal_groups=["first","continuation","reactivation"],neighborhood_half_width_us=[200,400,1000],
        limitation="Two numerical repeats have no inferential coverage. Count terms are arithmetic, not causal.",
        planned=24,planned_contrasts=20)
    put(dest/"issued.json",run)
    plan = read(INPUT/"panel.json")
    if (plan["cases"]!=list(cases()) or plan["solver_sha256"]!=MPM or
            plan["L1I_sha256"]!={str(k):v for k,v in PROBES.items()}):
        raise ValueError("panel mismatch")
    final = INPUT/"summary.json"
    parent_summary = checked(final,read(INPUT/"status.json")["sha256"]) if final.exists() else {}
    original=probes()
    rows,states,issues,proof = {},{},{},{}
    for t in cases():
        key=t["key"]
        put(dest/"status.json",dict(state="scoring",key=key,valid=len(rows),unix=time.time()))
        try:
            path=INPUT/(key+".json")
            digest=sha(path)
            if parent_summary and parent_summary["reports"].get(key)!=digest:
                raise ValueError("terminal digest mismatch")
            meta=read(path)
            if any(meta[name]!=v for name,v in t.items()) or meta["trace"]!=key+".npz":
                raise ValueError("case identity")
            packet=INPUT/meta["trace"]
            if sha(packet)!=meta["sha256"]:
                raise ValueError("native packet changed")
            with np.load(packet,allow_pickle=False) as stream:
                data={k:stream[k] for k in stream.files}
            states[key]=recover(meta,data)
            rows[key]=meta
            proof[key]=dict(row=digest,trace=meta["sha256"])
        except Exception:
            issues[key]=traceback.format_exc()
    report=attribution(rows,states)
    report["baseline"]={k:contrast(r,original[r["factor"]]) for k,r in rows.items()
                         if not r["high"] and r["shift"]==0}
    put(dest/"attribution.json",report)
    valid = len(rows)
    ok = bool(valid==24 and parent_summary.get("ok") and ticket["exit_code"]==0 and
              len(report["comparisons"])==20)
    result=dict(run,valid=valid,issues=issues,ok=ok,passed=False,finished=time.time(),
        state="done" if ok else "partial",groups=report["groups"],proof=proof,
        verified_parent_summary=bool(parent_summary),attribution_sha256=sha(dest/"attribution.json"))
    put(dest/"summary.json",result)
    put(dest/"status.json",dict(state=result["state"],valid=valid,summary_sha256=sha(dest/"summary.json")))
    print(json.dumps(result),flush=True)
    if not ok:
        raise SystemExit(2)


if __name__=="__main__":
    main()
