"""N: isolate hard-floor execution limits and prepare independent physical prefixes."""
from .common import *
from pathlib import Path
from statistics import median
from collections import Counter
LABEL="P14N"
PREFIX="P04-dev-PX14N-"
D=W/LABEL
PLAN=ROOT/"experiments/terrain_memory/p14/n-protocol.json"
REG=PLAN.with_name("n.json")
PROTO=read(PLAN)
SCOPE=PROTO["scope"]
GPU=True
FIT=PREFIX+"fit-observer"
GATE=PREFIX+"gate"
END=PREFIX+"summary"
OLD=PLAN.with_name("m-speed.json")
FRESH=BASE/"MCP-RL-p04-a4438584ae01/work/p04"

def job(stage,i):
    return PREFIX+f"control-{stage}-{i}"

def build():
    rows={}
    add(rows,FIT,"fit",["fit"],0,gpu=6144,ram=6,disk=1)
    for i in range(16360,16424):
        add(rows,job("entry",i),"control",["entry",i],1,ram=2.4,disk=1)
    for i in range(16360,16376):
        add(rows,job("short",i),"control",["short",i],39,[job("entry",i)],ram=1,disk=1)
    add(rows,GATE,"report",["gate"],0,[job("short",i) for i in range(16360,16376)],ram=.7,disk=1)
    for i in range(16376,16384):
        add(rows,job("long",i),"control",["long",i],4,[GATE,job("entry",i)],ram=1,disk=1)
    add(rows,END,"summary",["summary"],0,list(rows),ram=.8,disk=1)
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),model=sha(OLD),binary=sha(ROOT/"work/fast62/m_trot.so"),
                code=sha(ROOT/"scripts/p14/m_trot.cpp"),old=PROTO["source_M"])
def verify(x):check(all(x[k]==v for k,v in binding().items()),"N seal")
def await_inputs(report):
    m=read(OLD)
    check(m["cpp"]==report["code"] and m["binary"]==report["binary"],"M plant")
    check(read(FRESH/"P14M/complete.json")["source"]==PROTO["source_M"],"M receipt")
def priority(r):
    a=r["args"];s=a[0]
    return ({"fit":0,"gate":1,"long":2,"short":3,"entry":4,"summary":5}[s],a[-1])
def group(r):return r["args"][0]
def source(k):
    path,z=verified_job(k)
    check(path==W/k and z["source"]==os.environ["P04_SHA"],"N predecessor")
    check(z["digest"]==sha(path/"data.json"),"N report digest")
    return path,read(path/"data.json")
def config(tag):
    from . import m_speed as s
    p=s.frozen.copy()
    for name,value in PROTO["arms"][tag].items():
        p[s.labels.index(name)]=value
    return p
def trials(stage,choice):
    if stage=="short":
        return [(a,b,t,6000) for a in PROTO["arms"] for b in (2,3) for t in range(3)]+[("M",1,t,6000) for t in range(3)]
    return [(a,b,3,30000) for a in (["M",choice] if choice else ["M"]) for b in (2,3)]
def motion(out,stage,i):
    import numpy as np
    from . import m_speed as s
    path,ref=source(job("entry",i))
    selected=source(GATE)[1]["selected"] if stage=="long" else None
    if not ref["entered"]:return dict(entered=False,arms=[])
    check(sha(path/"integration.npz")==ref["integration"],"state identity")
    with np.load(path/"integration.npz")as x:q0,full=x["q0"],x["state"]
    env=s.plant()
    data=[];grid=trials(stage,selected)
    for j,(arm,b,t,n) in enumerate(grid):
        key=f"{arm}_{b}_{t}"
        put(out/"live.json",dict(phase=key,at=now(),completed=j,planned=len(grid)))
        a,log,r=s.episode(env,q0,config(arm),s.speeds[b],t,1 if i%2 else -1,n,full)
        delta=abs(log[:,49:61]-log[:,61:73])
        sat=delta>1e-7
        vel=log[:,25:37];pos=log[:,7:19]
        lower,upper=env[0].actuator_ctrlrange.T
        l=60*(lower+1e-6-pos)-5*vel;h=60*(upper-1e-6-pos)-5*vel
        f,g=env[0].actuator_forcerange.T
        box=((log[:,61:73]<l)&(l>f))|((log[:,61:73]>h)&(h<g))
        step=log[:,76:80]>.5
        z=log[:,102:112:3]-.022
        high=[float(z[:,k][step[:,k]].max()) for k in range(4) if step[:,k].any()]
        # 100 Hz review frames, plus lossless commands and phase/change telemetry.
        file=out/(key+".npz")
        np.savez_compressed(file,state=log[::5,:37],command=log[:,37:49],phase=log[:,73:84].astype(np.float32),
                            slip_work=log[:,117:119].astype(np.float32),projection=delta.astype(np.float32),
                            normal=log[:,122:126].astype(np.float32),ref=r[::5])
        a.update(arm=arm,parent=i,route=t,speed=s.speeds[b],key=key,stage=stage,
            projection_Nms=float(delta.sum()*.002),box=int((sat&box).sum()),torque=int((sat&~box).sum()),
            swing=int((sat&np.repeat(step,3,axis=1)).sum()),peak_clearance_m=min(high,default=0.),
            sha256=sha(file),initial=ref["integration"])
        data.append(a)
        print(i,key,a["stop"],a["success"],a["projection_Nms"],flush=True)
    return dict(entered=True,arms=data)

def metrics(records):
    out={}
    for a,b in sorted(set((x["arm"],x["speed"]) for x in records)):
        subset=[x for x in records if (x["arm"],x["speed"])==(a,b)]
        full=[x for x in subset if x["stop"] is None]
        r={k:median([x[k] for x in full]) if full else None for k in
           ("projection_Nms","projection_fraction","slip_m","work_J","rmse","attainment","peak_clearance_m","min_height","yaw_rmse")}
        r.update(attempts=len(subset),complete=len(full),success=sum(x["success"] for x in subset),
                 termination=dict(Counter(x["stop"] or ("passed" if x["success"] else "tracking") for x in subset)))
        out[f"{a}/{b}"]=r
    return out

def gate(records):
    table=metrics(records)
    scores={}
    for arm in sorted(set(PROTO["arms"])-{"M"}):
        ratios=[]
        for v in (.9,1.2):
            z=table.get(f"{arm}/{v}");m=table.get(f"M/{v}")
            if not z or not m or min(m["success"],z["success"])<44:break
            if z["rmse"]>min(.1*v,m["rmse"]+.010) or m["rmse"]>.1*v:break
            if any(z[k]>1.1*m[k] for k in ("slip_m","work_J")):break
            ratios.append(z["projection_Nms"]/max(m["projection_Nms"],1.e-12))
        if len(ratios)==2:scores[arm]=sum(ratios)/2
    choice=min(scores,key=scores.get) if scores and min(scores.values())<.90 else None
    return dict(short=table,scores=scores,selected=choice,authority="M simulator state",automatic_J=False)

def run(out,row,rev):
    stage,*arg=row["args"]
    count=0;decl=row["positions"]
    if stage=="entry":
        from .m_run import fresh
        i=arg[0]
        v=fresh(out,i)
        data=dict(parent=i,entered=v is not None,integration=sha(out/"integration.npz") if v is not None else None)
        count=1
    elif stage in ("short","long"):
        data=motion(out,stage,arg[0]);count=len(data["arms"])
    elif stage=="fit":
        from .n_sense import fit
        data=fit(out)
    elif stage=="gate":
        data=gate([s for k in row["needs"] for s in source(k)[1]["arms"]])
    elif stage=="summary":
        x={k:source(k)[1] for k in row["needs"]}
        long=[a for k,v in x.items() if k.startswith(PREFIX+"control-long-") for a in v["arms"]]
        records=[a for k,v in x.items() if k.startswith(PREFIX+"control-short-") for a in v["arms"]]
        data=dict(gate=x[GATE],long=metrics(long),short_n=len(records),long_n=len(long),
                  entry=[i for i in range(16360,16424) if x[job("entry",i)]["entered"]],
                  observer=x[FIT]["models"],automatic_J=False,formal_test=False)
        data["confirmed"]={k:v["success"]==8 and v["rmse"]<=.10*float(k.split("/")[1]) for k,v in data["long"].items()}
    else:raise ValueError(stage)
    put(out/"data.json",data)
    return dict(status="no_entry" if data.get("entered") is False else "measured",
                positions=decl,physical=count,digest=sha(out/"data.json"))
