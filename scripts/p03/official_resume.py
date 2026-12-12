"""D57-only P03 delivery recovery. Start in tmux outside a compute lease.

    python -B -u -m p03.official_resume --bind E06-data=0123456789ab

The default includes the three prior writers. --append-only excludes all three.
--bind can repeat. KEY=SHA[:DIR] binds ticket P03-dev-KEY to a frozen runtime
and work/p03/DIR, default P03-dev-KEY. No old queue, receipt or raw file is edited.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile
import time

import requests
from p02x.resident import FLAGS, head, put, read
from p03 import evidence as e

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"work/p03/P03-dev-official-resume"
ORIGINAL = {
    "evidence": ("8aedff230501e8665a9ca6af571b6d487554ef06","evidence",e.SOURCE,e.PLAN),
    "extra": ("a0e5bb25c8164e7ca37fd2684935299a69ce6b49","P03-dev-extra",
              ["e5fc39d52c77","edcf2e5c85fb"],{"OD01":(0,"P03-dev-OD01"),"E04":(1,"P03-dev-E04")}),
    "late": ("551f847e03b8c793ffa8f7fb4873cca3ec6260df","P03-dev-late",
             ["ef0d5af348f1","692bc0d7dae3"],
             {"N01":(1,"P03-dev-N01"),**{"E05-"+k:(0,"P03-dev-E05-"+k) for k in e.PPO}}),
}
LIMIT = 6
BACKOFF = (60,180,480,900,1800,3600)


class Conflict(Exception):
    """A different identity or exhausted write must never cause replacement."""


def require(ok):
    if not ok:
        raise Conflict()


def source(path):
    return sp.check_output(["git","-C",path,"rev-parse","HEAD"],text=True,stderr=sp.DEVNULL).strip()


def config(bind, append_only):
    reserved = set().union(*(set(v[-1]) for v in ORIGINAL.values()))
    out = {} if append_only else {k:dict(parent=v[0],store=v[1],sources=v[2],plan=v[3])
                                  for k,v in ORIGINAL.items()}
    for spec in bind:
        key,sep,tail=spec.partition("=")
        key=key.removeprefix("P03-dev-")
        src,_,dest=tail.partition(":")
        dest=dest or "P03-dev-"+key
        require(sep and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}",key)
                and key not in reserved and re.fullmatch(r"[0-9a-f]{12}(?:[0-9a-f]{28})?",src))
        special=(re.fullmatch(r"F07-[0-3]",key) and dest=="F07/parent-"+key[-1])
        require(re.fullmatch(r"(?:P03-dev-)?[A-Za-z0-9][A-Za-z0-9_-]*(?:/[A-Za-z0-9_-]+)*",dest)
                and (dest.removeprefix("P03-dev-").replace("/","-")==key or special))
        bound=source(e.BASE/("MCP-RL-p03-"+src[:12]))
        require(bound.startswith(src))
        out["new-"+key]=dict(parent=None,store=None,sources=[bound],plan={key:(0,dest)})
        reserved.add(key)
    require(out)
    return json.loads(json.dumps(out))


def official():
    # Reload only the AutoDL configuration on each pass. No direct fallback.
    raw=sp.check_output(["bash","-c",
        'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY REQUESTS_CA_BUNDLE; '
        'source /etc/network_turbo >/dev/null && printf "%s\\n%s\\n" "$https_proxy" "$REQUESTS_CA_BUNDLE"'],
        text=True,stderr=sp.DEVNULL)
    proxy,ca=raw.splitlines()
    require(proxy.startswith(("http://","https://")) and Path(ca).is_file())
    os.environ.update(http_proxy=proxy,https_proxy=proxy,HTTP_PROXY=proxy,HTTPS_PROXY=proxy,
                      REQUESTS_CA_BUNDLE=ca,SSL_CERT_FILE=ca)
    return proxy,ca


def route():
    proxy,ca=official()
    with requests.Session() as s:
        s.trust_env=False
        s.proxies={"https":proxy}
        s.verify=ca
        for host in ("api.github.com","uploads.github.com"):
            r=s.head("https://"+host+"/",allow_redirects=False,timeout=(10,15))
            if r.status_code not in (200,204,301,302,400,404,405):
                return "HEAD_"+str(r.status_code)
    return "online"


def client():
    proxy,ca=official()
    c=e.Client()
    require(c.s.proxies=={"https":proxy} and not c.s.trust_env)
    c.s.verify=ca
    return c


def classify(exc):
    # Do not expose raw network errors, headers or proxy details.
    match=re.fullmatch(r"github HTTP ([0-9]{3})",str(exc))
    return "HTTP_"+match.group(1) if match else type(exc).__name__


def prior(cfg):
    return e.BASE/("MCP-RL-p03-"+cfg["parent"][:12])/"work/p03"/cfg["store"]


def chunks(paths,legacy):
    # Prior writers used an exact member allowlist. Preserve that layout.
    # E06 separately introduced per-fit prediction and index .npy records.
    if legacy:
        yield from e.chunks(paths)
        return
    size=0
    files=[]
    for path in paths:
        for f in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if not f.is_file() or f.suffix not in (".pt",".json",".jsonl",".npz",".npy",".xml",".csv"):
                continue
            require(f.resolve()==f and f.is_relative_to(e.BASE) and not f.name.startswith("."))
            n=f.stat().st_size
            require(n<=1200*1024**2)
            if files and size+n>1200*1024**2:
                yield files
                files=[]
                size=0
            files.append(f)
            size+=n
    if files:
        yield files


def inventory(scope,cfg):
    if cfg["parent"]:
        old=prior(cfg)
        owner=read(e.POOL/("P03-dev-"+scope+".json"))
        require(owner["runtime"]==str(old.parents[2]))
        if owner["state"]!="ended":
            # Preserve the original writer. Never claim or wait on a compute
            # lease for its lock, even if its network retries are exhausted.
            info=read(old/"status.json")
            require(info["source"]==cfg["parent"])
            return None,dict(state="original_"+owner["state"],ready=info["ready"],
                pending=info["pending"],verified=info["verified"],skipped=info["skipped"],
                issues=info["issues"],failures=info["failures"])
        require(source(old.parents[2])==cfg["parent"])
    e.SOURCE=[s[:12] for s in cfg["sources"]]
    e.PLAN=cfg["plan"]
    items,pending,bad,skipped=e.inventory()
    for key,paths in items.items():
        ticket=read(paths[0])
        require(ticket["job"]=="P03-dev-"+key and ticket["state"]=="ended" and ticket["exit_code"]==0)
        i,name=cfg["plan"][key]
        if name:
            require(paths[1].is_dir() and paths[1].resolve()==paths[1])
        src=source(e.root(i))
        require(src.startswith(cfg["sources"][i]))
    here=OUT/scope
    book=read(here/"ledger.json") if (here/"ledger.json").exists() else {}
    verified=[]; inherited=[]; todo=[]; deferred={}; blocked={}
    for key in items:
        paths=[here]
        if cfg["parent"]:
            paths.append(prior(cfg))
        for store in paths:
            proof=store/(key+".verified.json")
            if proof.exists():
                row=read(proof)
                require(row["key"]==key and row["source"]==source(e.root(cfg["plan"][key][0])) and row["parts"])
                for j,part in enumerate(row["parts"]):
                    require(part["source"]==row["source"] and part["name"]==f"{key}-{j:04d}.tar"
                            and part["size"]>0 and re.fullmatch("sha256:[0-9a-f]{64}",part["digest"])
                            and read(store/(part["name"]+".json"))==part)
                verified.append(key)
                if store!=here:
                    inherited.append(key)
                break
        else:
            state=book.get(key,{})
            if state.get("blocked"):
                blocked[key]=state["blocked"]
            elif state.get("after",0)>time.time():
                deferred[key]=state["after"]
            else:
                todo.append(key)
    active=bool(todo or deferred or pending)
    return items,dict(state="queued" if active else ("incomplete" if bad or blocked else "verified"),
        ready=list(items),pending=pending,issues=bad,skipped=skipped,verified=verified,
        inherited=inherited,todo=todo,backoff_until=deferred,blocked=blocked)


def asset(c,rid,live,key,j,files,src,store,old,state,save):
    name=f"{key}-{j:04d}.tar"
    local=store/(name+".json")
    historic=old/local.name if old else None
    proof=local if local.exists() else historic
    state.update(current=name)
    slot=state.setdefault("assets",{}).setdefault(name,dict(writes=0))
    save()
    entry=live.get(name)
    if proof and proof.exists():
        row=read(proof)
        require(row["name"]==name and row["source"]==src and
                entry is not None and row["id"]==entry["id"])
    else:
        with tempfile.TemporaryFile(dir=store) as f:
            size,digest=e.pack(f,files)
            expected=dict(name=name,size=size,digest="sha256:"+digest,source=src,members=len(files))
            require(slot.setdefault("expected",expected)==expected)
            if entry is None:
                # Re-listing by name always precedes any retry after an uncertain POST.
                require(slot["writes"]<LIMIT)
                slot["writes"]+=1
                save()
                entry=c.call(f"releases/{rid}/assets?name={name}",data=f)
            row=dict(id=entry["id"],**expected)
    fetched=c.call("releases/assets/"+str(row["id"]))
    require(fetched["state"]=="uploaded" and all(fetched[k]==row[k] for k in ("id","name","size","digest")))
    if not local.exists():
        put(local,row)
    slot["verified"]=True
    save()
    return row


def worker(scope,cfg):
    require(os.getenv("W61_SLOTS"))
    store=OUT/scope
    old=prior(cfg) if cfg["parent"] else None
    guard=old/"lock" if old else e.BASE/("MCP-RL-p03-"+cfg["sources"][0][:12])/"work/p03"/next(iter(cfg["plan"].values()))[1]
    lock=os.open(guard,os.O_RDONLY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items,info=inventory(scope,cfg)
        require(items is not None)
        ledger=store/"ledger.json"
        book=read(ledger) if ledger.exists() else {}
        def save():
            put(ledger,book)
        c=client()
        for key in info["todo"]:
            state=book.setdefault(key,{})
            state.update(current="catalog",started=time.time())
            save()
            try:
                i=cfg["plan"][key][0]
                src=source(e.root(i))
                require(src.startswith(cfg["sources"][i]))
                rid,live=c.catalog(src)
                parts=[]
                for j,files in enumerate(chunks(items[key],old is not None)):
                    row=asset(c,rid,live,key,j,files,src,store,old,state,save)
                    parts.append(row)
                require(parts)
                put(store/(key+".verified.json"),dict(key=key,source=src,parts=parts,at=time.time()))
                state.update(current="verified",finished=time.time())
            except Exception as exc:
                label=classify(exc)
                state.update(last_error=label,failed=time.time())
                target=state["current"]
                tries=state.setdefault("failures",{})
                tries[target]=tries.get(target,0)+1
                # A failed final POST may still have reached GitHub. Allow a
                # last fresh catalog lookup. asset() forbids any seventh POST.
                final_lookup=(tries[target]==LIMIT and
                              state.get("assets",{}).get(target,{}).get("writes")==LIMIT)
                if isinstance(exc,(Conflict,AssertionError)) or (tries[target]>=LIMIT and not final_lookup):
                    state["blocked"]=label
                else:
                    state["after"]=time.time()+BACKOFF[tries[target]-1]
                save()
                if isinstance(exc,requests.RequestException):
                    # Return the lease immediately. Route probes, not held
                    # compute workers, handle a prolonged outage.
                    break
            save()
    finally:
        os.close(lock)


def supervise(scopes):
    OUT.mkdir(exist_ok=True,parents=True)
    control=(OUT/"lock").open("a")
    fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=OUT/"plan.json"
    if plan.exists():
        require(read(plan)==scopes)
    else:
        put(plan,scopes)
    digest=e.sha(plan)
    sequence=0
    failures={}
    backoff={}
    last="untested"
    while True:
        state={}; available=[]; active=False
        for scope,cfg in scopes.items():
            try:
                _,info=inventory(scope,cfg)
            except Exception as exc:
                info=dict(state="issue",error=classify(exc))
            state[scope]=info
            if info["state"].startswith("original_") or info["state"]=="queued":
                if failures.get(scope,0)>=LIMIT:
                    info["state"]="worker_issue"
                    continue
                active=True
                if info.get("todo") and time.time()>=backoff.get(scope,0):
                    available.append(scope)

        def mark(label,**more):
            put(OUT/"status.json",dict(state=label,at=time.time(),pid=os.getpid(),source=os.environ["P03_SHA"],
                route=last,inventory=state,worker_failures=failures,scope_count=len(scopes),
                ready=sum(len(x.get("ready",[])) for x in state.values()),
                verified=sum(len(x.get("verified",[])) for x in state.values()),**FLAGS,**more))
        if not active:
            good=all(r["state"]=="verified" for r in state.values())
            mark("verified" if good else "incomplete")
            return 0 if good else 2
        if not available:
            mark("waiting")
            time.sleep(45)
            continue
        mark("probe")
        try:
            last=route()
        except Exception as exc:
            last=classify(exc)
        if last!="online":
            mark("network_wait")
            time.sleep(120)
            continue
        scope=available[0]
        (OUT/scope).mkdir(exist_ok=True)
        sequence+=1
        job=f"P03-dev-deliver-{os.environ['P03_SHA'][:12]}-{time.time_ns()}-{sequence}"
        cmd=["bash","scripts/p03/launch.sh",job,"1","2","0","3","p03.official_resume",
             "--worker",scope,"--plan-sha",digest]
        p=sp.Popen(cmd,cwd=ROOT,stdin=sp.DEVNULL)
        while p.poll() is None:
            mark("worker",job=job,scope=scope)
            try:
                p.wait(timeout=30)
            except sp.TimeoutExpired:
                pass
        ticket=e.POOL/(job+".json")
        result=read(ticket) if ticket.exists() else {}
        if (p.returncode!=0 or result.get("state")!="ended" or result.get("exit_code")!=0
                or result.get("runtime")!=str(ROOT)):
            failures[scope]=failures.get(scope,0)+1
            backoff[scope]=time.time()+BACKOFF[min(failures[scope],LIMIT)-1]
        else:
            failures.pop(scope,None)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bind",action="append",default=[])
    cli.add_argument("--append-only",action="store_true")
    cli.add_argument("--worker")
    cli.add_argument("--plan-sha")
    args=cli.parse_args()
    require(sys.flags.optimize==0 and os.getenv("CODEX_HOOK")=="0" and os.getenv("TMUX")
            and os.getenv("W62_EFFECTIVE_EGRESS")=="autodl-academic" and ROOT.parent==e.BASE
            and Path.cwd()==ROOT and os.environ.get("P03_SHA")==head()
            and ROOT.name=="MCP-RL-p03-"+head()[:12] and
            Path(os.getenv("W61_POOL",str(e.POOL.parent))).resolve()==e.POOL.parent)
    if args.worker:
        plan=OUT/"plan.json"
        require(e.sha(plan)==args.plan_sha)
        worker(args.worker,read(plan)[args.worker])
        return 0
    require(not os.getenv("W61_SLOTS"))
    return supervise(config(args.bind,args.append_only))


if __name__=="__main__":
    raise SystemExit(main())
