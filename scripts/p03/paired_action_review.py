"""Independent readout of all 72 archived P03 F03 branches.

Never complete a failed candidate with a truncated score. The diagnostics
that substitute one physical loss component are offline attribution only.
No simulation, ranking-based training, eligibility or deployment is performed.
"""
from itertools import combinations,product
from pathlib import Path
import json
import os
import numpy as np

from p03.f_clock import require,sha,continuous

ROOT=Path(__file__).resolve().parents[2]
MOVES=("quick","protect","lateral")
TIE=.001
PRIMARY=(.8,1.,1.2)
PIN={
    "scripts/p03/f_return.py":"253bacfa2f51b5fd701fcbf1829cb00458ad4eb4042dea864173c0a5e7f22ac2",
    "scripts/p03/f_clock.py":"0254691c44e10ccc9be7b4bd8338634e5d87321463330cfb5839931eafe79c2e",
    "scripts/w63/ab_physics.py":"6e5254229e7cfda2dfb9a83fadb37b5e2c0917175285088700f5e75961240596",
    "scripts/w63/repair/route_event.py":"20b0a2aeceed047ad862ed49709f68bc7f9b3dae76c38e6aed419a5837c2354d",
    "scripts/w62/motion/world.py":"e879f1a9e2a3a9f4cf6625463d01b6200ee321f4c4643515367ad768b415d751",
}


def ranks(values,tie=TIE):
    x=np.asarray(values,float)
    return dict(cost=x, best=[MOVES[i] for i in np.flatnonzero(x<=x.min()+tie)],
                exact_min=MOVES[int(x.argmin())], gap=np.sort(x)[1]-x.min(),
                regret=x-x.min())


def components(metrics):
    t,p,w,s,a,peak=metrics[:6]
    return dict(time=t/24.,progress=-p/.7,work=w/400.,slip=s/.5,heading=.03*a/np.pi)


def menu(rows):
    """A failure keeps its slot. A ranking requires all three qualified trajectories."""
    failed=[m for m,v in zip(MOVES,rows) if v is not None and not v.get("valid")]
    missing=[m for m,v in zip(MOVES,rows) if v is None]
    if failed or missing:
        return dict(complete=False,failed=failed,missing=missing)
    f=np.asarray([b["endpoint"] for b in rows])
    con=[components(x) for x in f]
    require(np.max(abs(f[:,0]-2.4))<1.e-7 and
            np.max(abs(f[:,-1]-[sum(v.values()) for v in con]))<1.e-10,"score identity")
    return dict(complete=True, main=ranks(f[:,-1]), progress_mm=f[:,1]*1000,work_J=f[:,2],
                slip_mm=f[:,3]*1000,peak_N=f[:,5], delta_abs_heading_rad=f[:,4],
                component_ranks={k:ranks([a[k] for a in con]) for k in con[0]},
                by_lambda={str(x):ranks(f[:,-1]+(1.-x)*f[:,1]/.7) for x in (0.,*PRIMARY)},
                by_tie={str(t):ranks(f[:,-1],t)["best"] for t in (0.,TIE,.002,.005,.010)},
                load_ms=[v["clock_ms"].get("load") for v in rows],
                next_command_ms=[v["clock_ms"].get("next_option") for v in rows])


def contrast(a,b):
    if not (a["complete"] and b["complete"]):
        return dict(eligible=False)
    out={}
    for lam in a["by_lambda"]:
        l,r=(row["by_lambda"][lam] for row in (a,b))
        x,y=np.asarray(l["cost"]),np.asarray(r["cost"])
        regret=np.array([x-x.min(),y-y.min()])
        flipped=[]
        for i,j in combinations(range(3),2):
            u,v=x[i]-x[j],y[i]-y[j]
            if u*v<0 and min(abs(u),abs(v))>TIE:
                flipped.append(MOVES[i]+"-"+MOVES[j])
        out[lam]=dict(disjoint=not bool(set(l["best"])&set(r["best"])),flipped_pairs=flipped,
            fixed_mean_regret=ranks(regret.mean(0)),fixed_worst_regret=ranks(regret.max(0)),
            oracle_value_if_equal_external_probability=float(regret.mean(0).min()),
            any_first_action_dominates_all_second=bool(x.max()<y.min()-TIE),
            optional_sequence_gain_vs_first_only=max(0.,float(x.min()-y.min())))
    common=set.intersection(*(set(out[str(k)]["flipped_pairs"]) for k in PRIMARY))
    return dict(eligible=True, by_lambda=out, robust_flipped_pairs=sorted(common),
                disjoint_all_primary=all(out[str(k)]["disjoint"] for k in PRIMARY),
                disjoint_by_tie={k:not bool(set(v)&set(b["by_tie"][k])) for k,v in a["by_tie"].items()})


def signals(path):
    with np.load(path/"clock.npz") as z:
        raw=z["raw_fz_N"]
        metrics=z["metrics"]
    files=sorted((path/"w55-f").glob("control-*.npz"))
    packets=[]
    for f in files:
        with np.load(f) as z:
            packets.append([z[k] for k in ("time","mapped_u","redistributed_force_target","force")])
    t,issued,target,solved=map(np.concatenate,zip(*packets))
    with np.load(path/"trajectory.npz") as z:
        x=z["control"]
    require(x.shape[0]==len(issued)==len(metrics)==1200 and len(raw)==12000 and
            np.array_equal(x[:,38:50],issued.astype(x.dtype)) and
            np.max(abs(t-t[0]-np.arange(len(t))*.002))<1.e-8, "applied command identity")
    return dict(command_rad=issued,body_xyz_m=x[:,1:4].astype(float),joint_rad=x[:,8:20].astype(float),
                allocation_N=target,wbc_N=solved,actual_N=raw,score=metrics[:,-1,None],
                radial_m=metrics[:,1,None],work_J=metrics[:,2,None])


def divergence(a,b):
    """Absolute per-component maximum on native clocks. No post-hoc time warp."""
    out={}
    for k,v in a.items():
        raw=(k=="actual_N")
        dt=.2 if raw else 2.
        end_clock=raw or k in ("radial_m","work_J","score")
        delta=np.max(np.abs(v-b[k]).reshape(len(v),-1),axis=1)
        def first(threshold):
            idx=np.flatnonzero(delta>threshold)
            return round((int(idx[0])+int(end_clock))*dt,3) if len(idx) else None
        eps={"command_rad":1.e-5,"body_xyz_m":.001,"joint_rad":.001,
             "allocation_N":1.,"wbc_N":1.,"actual_N":1.,"radial_m":.001,
             "score":TIE,"work_J":.1}[k]
        out[k]=dict(first_nonzero_ms=first(0.),first_above_ms=first(eps),threshold=eps,
                    peak=delta.max(),last=delta[-1],tail_200ms_max=delta[-int(200/dt):].max(),
                    samples_above=int((delta>eps).sum()))
    return out


BASE=Path("/root/autodl-tmp/MCP-RL-p03-2f077b2c8539")
OLD=BASE/"work/p03/F03"
OUT=ROOT/"work/p03/P03-dev-F07-review"
RULES=("no_wait","wait500","wait500_creep")
SOURCES=("plant","model")
TIMES=(350,560,700,830,1000,1500,2000,2400)
PARENTS=(
 "415fa328fac4326d3e02c729001e10dcef862690e4b358efe1b15ba792dcd334",
 "5182b551ddc6fe78c32b8e2e46cb988cbfc7df04b24e231f773a34810d2e3b3a",
 "ac125cc61d017aad48100941df62fb98d00d4e14c051c52aaf4a332134b1c859",
 "b1489eb667af6e892c42773e56aafb30c219de7bfc4c41afff76620b544a3468")


def load(p):
    return json.loads(p.read_bytes())


def store(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,allow_nan=False,default=lambda v:v.tolist(),indent=1)+"\n")
    tmp.replace(p)


def read_branch(path,row,parent,code):
    require(load(path/"result.json")==row and row["parent_sha256"]==parent and
            sha(path/"clock.npz")==row["clock_sha256"],"branch drift "+str(path))
    label=load(path/"identity.json")
    require(label["code"]==code and label["contract"]=="P03-dev-F03","identity")
    if not row["valid"]:
        return dict(valid=False,stop=row.get("stop"),ticks=row["completed_ticks"],
                    error=row.get("error"),physics_steps=row["physics_steps"]),None
    require(row["hard"]["bad_ticks"]==0 and row["hard"]["samples"]==1200
            and row["physics_steps"]==12000,"incomplete counters")
    with np.load(path/"clock.npz") as d:
        m=d["metrics"]
        raw=d["raw_fz_N"]
    t0=row["clock_origin_s"]
    require(np.array_equal(m[-1],row["endpoint"]) and
            np.max(abs(m[:,0]-.002*np.arange(1,1201)))<1.e-8 and
            np.max(abs(m[:,7]-(m[:,0]/24.+m[:,2]/400.+m[:,3]/.5+
                        .03*m[:,4]/np.pi-m[:,1]/.7)))<1.e-10,"cost drift")
    measured=[]
    for f in sorted(path.glob("actuation-*.npz")):
        with np.load(f) as z:
            measured.append(z["signal"])
    x=np.concatenate(measured).astype(float)
    require(len(x)==12000 and np.max(abs((x[:,0]-t0)*5000-np.arange(1,len(x)+1)))<.1
            and np.array_equal(x[:,27:37:3],raw.astype(np.float32)),"raw force mismatch")
    energy=np.sum(abs(x[:,1:13]*x[:,13:25]),axis=1).cumsum()[9::10]/5000
    require(np.max(abs(energy-m[:,2]))<2.e-5,"work drift")
    clock=row["clock_ms"]
    pair=clock["pair"]
    contacts=[json.loads(s) for s in (path/"w55-f/contact-events.jsonl").read_bytes().splitlines() if s]
    lifts=[e for e in contacts if e["kind"]=="liftoff_committed"]
    stamps=np.arange(1,12001)/5000.
    begin=lifts[0]["fixed_apex_s"]-t0
    end=lifts[2]["time_s"]-t0 if len(lifts)>2 else 2.4002
    fz=raw[:,pair]
    idx=continuous((stamps>=begin-1.e-8)&(stamps<end-1.e-8)&
                   np.all(fz>=.1*15.206408*9.81,axis=1),201)
    load_ms=(idx+1)/5 if idx is not None else None
    require(clock["load"]==load_ms,"physical load label mismatch")
    commits=[e for e in row["events"] if e["event"]=="support_commit"]
    require(len(commits)>=2 and commits[0]["option"]==dict(quick=0,protect=1,lateral=3)[row["move"]]
            and commits[1]["option"]==(0 if row["continuation"]=="no_wait" else 2),"command consumption")
    swings=[s for s in load(path/"b0-swings.json") if abs(s["time_s"]-lifts[0]["time_s"])<1.e-8]
    require(len(swings)==2 and {s["leg"] for s in swings}==set(pair),"first swing")
    msec=lambda t:round(1000*(t-t0),4)
    telemetry=dict(valid=True,controller_code=label["code"],actor_sha256=label["w44_sha256"],
        clock_sha256=row["clock_sha256"],parent_sha256=parent,components=components(m[-1]),
        endpoint=m[-1],clock=clock,first_action=commits[0]["action"],second_action=commits[1]["action"],
        lift_count=len(lifts),first_landing_delta_mm={s["leg"]:np.array(s["delta_m"])*1000 for s in swings},
        next_command_precedes_load=None if load_ms is None else msec(commits[1]["t"])<load_ms,
        normal_impulse_Ns=raw.sum(0)/5000,work_crosscheck_max_J=float(np.max(abs(energy-m[:,2]))),
        by_ms={str(k):m[k//2-1] for k in TIMES},hard_rows=row["hard"]["rows"])
    return telemetry,signals(path)


def decision(model,actual):
    m=np.array(model)
    p=np.array(actual)
    ranking=ranks(m)
    view=np.flatnonzero(m<=m.min()+TIE)
    priority=int(view[0])
    return dict(exact=MOVES[int(np.argmin(m))],priority=MOVES[priority],
        predicted_tie_set=ranking["best"],score_gap=ranking["gap"],
        exact_regret=p[m.argmin()]-p.min(),priority_regret=p[priority]-p.min(),
        tie_range=[p[view].min()-p.min(),p[view].max()-p.min()],
        robust_wrong_pairs=[MOVES[a]+"-"+MOVES[b] for a,b in combinations(range(3),2)
            if abs(m[a]-m[b])>TIE and abs(p[a]-p[b])>TIE and (p[a]-p[b])*(m[a]-m[b])<0])


def compare(rows,rule):
    lookup=lambda src:[rows[f"{src}-{rule}-{m}"] for m in MOVES]
    ps,ms=lookup("plant"),lookup("model")
    if not all(x["valid"] for x in ps+ms):
        return dict(eligible=False,reason="incomplete paired menu")
    p,m=[np.array([x["endpoint"] for x in source]) for source in (ps,ms)]
    out=dict(eligible=True, physical_best=ranks(p[:,-1])["best"],
             physical_gap=ranks(p[:,-1])["gap"],fixed_quick_regret=p[0,-1]-p[:,-1].min(),
             bias_model_minus_plant=dict(radial_mm=1000*(m[:,1]-p[:,1]),work_J=m[:,2]-p[:,2],
                 slip_mm=1000*(m[:,3]-p[:,3]),peak_N=m[:,5]-p[:,5],cost=m[:,7]-p[:,7]),
             by_ms={},replace_one_component={},pairwise={})
    for field in ("lift","confirmed_pair","load","release","next_option","legacy_next"):
        out["bias_model_minus_plant"][field+"_ms"]=[
            None if None in (a["clock"].get(field),b["clock"].get(field)) else
            b["clock"][field]-a["clock"][field] for a,b in zip(ps,ms)]
    for ms_at in TIMES:
        pred=np.array([x["by_ms"][str(ms_at)][-1] for x in ms])
        out["by_ms"][str(ms_at)]=decision(pred,p[:,-1])
    pieces={k:np.array([b["components"][k]-a["components"][k] for a,b in zip(ps,ms)])
            for k in ("time","progress","work","slip","heading")}
    for k,bias in pieces.items():
        out["replace_one_component"][k]=decision(m[:,7]-bias,p[:,7])
    for i,j in combinations(range(3),2):
        out["pairwise"][MOVES[i]+"-"+MOVES[j]]=dict(model=m[i,7]-m[j,7],plant=p[i,7]-p[j,7],
            bias_components={k:v[i]-v[j] for k,v in pieces.items()})
    return out


def parent(i):
    p=OLD/f"parent-{i}"
    require(sha(p/"result.json")==PARENTS[i],"original receipt drift")
    r=load(p/"result.json")
    doc=load(p/"parent.json")
    key=sha(p/"parent.json")
    require(r["status"]=="complete" and len(r["branches"])==18 and r["tie"]==TIE,"partial archive")
    rows={}
    cache={}
    origin=None
    for k,row in r["branches"].items():
        rowpath=p/k
        with np.load(rowpath/"trajectory.npz") as z:
            state=z["control"][0,:38]
        if origin is None:
            origin=state
        require(np.array_equal(state,origin),"fork start drift")
        rows[k],cache[k]=read_branch(rowpath,row,key,doc["prefix"]["code"])
    groups={}
    counters={}
    for src,rule in product(SOURCES,RULES):
        group=src+"-"+rule
        members=[r["branches"][group+"-"+m] for m in MOVES]
        groups[group]=menu(members)
        if groups[group]["complete"]:
            for a,b in combinations(MOVES,2):
                counters[group+"-"+a+"-"+b]=divergence(cache[group+"-"+a],cache[group+"-"+b])
    continuation={}
    for src in SOURCES:
        for a,b in combinations(RULES,2):
            key2=f"{src}-{a}__{b}"
            left,right=(groups[src+"-"+s] for s in (a,b))
            obj=contrast(left,right)
            if obj["eligible"]:
                obj["load_invariant"]=bool(None not in left["load_ms"] and left["load_ms"]==right["load_ms"])
                obj["after_second_command"]={}
                for move in MOVES:
                    x,y=(src+"-"+s+"-"+move for s in (a,b))
                    d=divergence(cache[x],cache[y])
                    cmd=rows[x]["clock"]["next_option"]
                    require(cmd==rows[y]["clock"]["next_option"] and
                            all(v["first_nonzero_ms"] is None or v["first_nonzero_ms"]>=cmd
                                for v in d.values()),"continuation affected prefix")
                    obj["after_second_command"][move]=dict(issued_ms=cmd,divergence=d)
            continuation[key2]=obj
    return dict(id=i,specimen=r["specimen"],case=r["case"],controller_code=doc["prefix"]["code"],
        prefix_sha256=r["prefix_sha256"],parent_sha256=key,branches=rows,groups=groups,
        pair_divergence=counters,continuation=continuation,comparison={rule:compare(rows,rule) for rule in RULES})


def summarize(parents):
    paired=[x for p in parents for x in p["comparison"].values() if x["eligible"]]
    plant=[x for p in parents for k,x in p["branches"].items() if k.startswith("plant-") and x["valid"]]
    swings=[x for p in parents for k,x in p["pair_divergence"].items() if k.startswith("plant-")]
    failed=[(p["id"],k,x.get("stop")) for p in parents for k,x in p["branches"].items() if not x["valid"]]
    avg=lambda x:float(np.mean(x))
    def stats(rows):
        return dict(groups=len(rows),mean_exact_regret=avg([x["exact_regret"] for x in rows]),
            mean_priority_regret=avg([x["priority_regret"] for x in rows]),
            mean_possible_regret_range=np.mean([x["tie_range"] for x in rows],axis=0),
            actual_regret_exceeds_tie=sum(bool(x["exact_regret"]>TIE) for x in rows),
            robust_wrong_pairs=sum(len(x["robust_wrong_pairs"]) for x in rows))
    rules={}
    for a,b in combinations(RULES,2):
        items=[p["continuation"][f"plant-{a}__{b}"] for p in parents]
        valid=[x for x in items if x["eligible"]]
        base=[x["by_lambda"]["1.0"] for x in valid]
        rules[a+"__"+b]=dict(n=len(valid),disjoint=sum(x["disjoint"] for x in base),
            disjoint_all_primary=sum(x["disjoint_all_primary"] for x in valid),
            load_invariant=sum(x["load_invariant"] for x in valid),
            first_strictly_dominates_all_second=sum(x["any_first_action_dominates_all_second"] for x in base),
            oracle_gain_equal_external_schedule=[x["oracle_value_if_equal_external_probability"] for x in base],
            optional_gain_vs_first_rule=[x["optional_sequence_gain_vs_first_only"] for x in base])
    return dict(id="P03-dev-F07-review",parents=len(parents),material_seed_pairs=2,original_trajectories=72,
        failed=failed,valid_plant=len(plant),paired_groups=len(paired),planned_paired_groups=12,
        command_before_load=sum(bool(x["next_command_precedes_load"]) for x in plant),
        observed_load=sum(x["clock"].get("load") is not None for x in plant),
        paired_physical_actions=len(swings),
        mapped_command_above_1e_minus_5_rad=sum(x["command_rad"]["first_above_ms"] is not None for x in swings),
        tail_radial_above_1mm=sum(bool(x["radial_m"]["tail_200ms_max"]>.001) for x in swings),
        force_above_1N=sum(x["actual_N"]["first_above_ms"] is not None for x in swings),
        rule_pairs=rules,by_model_horizon_ms={str(k):stats([x["by_ms"][str(k)] for x in paired]) for k in TIMES},
        replace_one_component={k:stats([x["replace_one_component"][k] for x in paired])
           for k in ("progress","work","slip","heading")},mean_fixed_quick_regret=avg([x["fixed_quick_regret"] for x in paired]),
        new_physics_steps=0, model_steps=0, scope="F03 retrospective readout only. Three actions ordered quick, "
        "protect, lateral. Tie threshold .001. Priority breaks within ties in that order. Paired comparisons "
        "require six valid full branches. Component substitutions use physical truth only for attribution. "
        "Diagnostic thresholds and tie-breaks were specified after F03 and before F07. No claim of online gain.")


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","W61 required")
    require(all(sha(BASE/k)==v for k,v in PIN.items()),"old source changed")
    OUT.mkdir(parents=True,exist_ok=False)
    results=[]
    for i in range(4):
        x=parent(i)
        store(OUT/f"parent-{i}.json",x)
        results.append(x)
        print(i,len(x["branches"]),flush=True)
    summary=summarize(results)
    store(OUT/"summary.json",summary)
    print(json.dumps(summary,default=lambda v:v.tolist(),allow_nan=False))
