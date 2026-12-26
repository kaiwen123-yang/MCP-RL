"""N2 owns the missing GPU fit and final report only. Physics stays owned by N."""
from .common import *
from . import n
LABEL="P14N2"
PREFIX="P04-dev-PX14N2-"
D=W/LABEL
PLAN=n.PLAN
REG=PLAN.with_name("n2.json")
GPU=True
SCOPE="Recover N observer parsing before the first update. Read N physical tickets; never restart N."
NREV="503bf5d680bf46e2849f6f0c03ea530176f40da7"
NW=BASE/("MCP-RL-p04-"+NREV[:12])/"work/p04"
FIT=PREFIX+"fit-observer"
END=PREFIX+"summary"
def build():
    rows={}
    add(rows,FIT,"fit",["fit"],0,gpu=6144,ram=6,disk=1)
    add(rows,END,"summary",["summary"],0,[FIT],ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(source_N=NREV,protocol=sha(n.PLAN),schedule=sha(n.REG),
                interrupted=sha(NW/n.FIT/"result.json"),recovery_code=sha(ROOT/"scripts/p14/n_sense.py"))
def verify(x):check(all(x[k]==v for k,v in binding().items()),"N2 seal")
def await_inputs(report):
    t=read(NW/n.FIT/"result.json")
    check(t["source"]==NREV and t["status"]=="technical_error" and t["blocked"],"N origin")
    check(not list((NW/n.FIT).glob("*.npz")) and not (NW/n.FIT/"sources.json").exists(),"fit drift")
    check(read(NW/n.LABEL/"boundary.json")["registry"]==sha(n.REG),"retained registry")
def priority(row):return 0
def group(row):return row["kind"]
def admit(row,active,tasks,rows):
    if row["kind"]=="fit":return not active
    if not (NW/n.LABEL/"complete.json").is_file():return False
    return not active and bool(tasks[FIT].get("assets"))
def fetch(k):
    p,r=verified_job(k)
    check(p==NW/k and r["source"]==NREV and sha(p/"data.json")==r["digest"],"N target")
    check(read(PUB/"complete"/(k+".json"))["source"]==NREV,"N publication")
    return read(p/"data.json")
def collect(fit):
    row,_=n.load()
    tab=read(NW/n.LABEL/"status.json")
    eligible=set(row)-{n.FIT,n.END}
    handover=sorted(k for k in eligible if tab["tasks"][k]["stage"]=="done")
    values={k:fetch(k) for k in handover}
    long=[a for k,v in values.items() if k.startswith(n.PREFIX+"control-long-") for a in v["arms"]]
    records=[a for k,v in values.items() if k.startswith(n.PREFIX+"control-short-") for a in v["arms"]]
    missing=sorted(eligible-set(handover))
    data=dict(gate=values.get(n.GATE),long=n.metrics(long),short_n=len(records),long_n=len(long),
              entry=[i for i in range(16360,16424) if values.get(n.job("entry",i),{}).get("entered")],
              models=fit["models"],automatic_J=False,formal_test=False,missing=missing,
              original_N=NREV,recovered_only=[n.FIT,n.END],retained_tickets=len(values))
    data["confirmed"]={k:v["success"]==8 and v["rmse"]<=.10*float(k.split("/")[1]) for k,v in data["long"].items()}
    if not missing:check(data["gate"]==n.gate(records),"gate reconstruction")
    return data
def run(out,row,rev):
    if row["kind"]=="fit":
        from .n_sense import fit
        data=fit(out)
    else:
        p,z=verified_job(FIT)
        check(z["source"]==rev and sha(p/"data.json")==z["digest"],"N2 model evidence")
        data=collect(read(p/"data.json"))
    put(out/"data.json",data)
    return dict(status="recovered",positions=0,physical=0,digest=sha(out/"data.json"))
