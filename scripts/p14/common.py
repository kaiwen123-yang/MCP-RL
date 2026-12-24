"""Shared P14 boundaries. Reuse P12 engine + W61 leases + P04 single writer."""
import os, sys, json, subprocess, re
from p07.common import ROOT, W, POOL, BASE, read, now, sha, check, put, revision
from p10.plan import PUB

PLAN=ROOT/'experiments/terrain_memory/p14/plan-20261223.json'
DOCS='1a4b6244b06b264c9a337dd25b7974744fdb8820'
LAUNCHER='scripts/p14/issue.sh'
PENDING_GIB=8
FREE_GIB=100
GPU=True

def frozen():
    rev=revision()
    check(os.environ.get('CODEX_HOOK')=='0' and ROOT.parent==BASE and ROOT.name=='MCP-RL-p04-'+rev[:12]
          and ROOT.resolve()==ROOT==type(ROOT).cwd(),'frozen owner')
    check(not subprocess.check_output(['git','--no-optional-locks','status','--porcelain','--untracked-files=no']),'tracked drift')
    subprocess.run(['git','merge-base','--is-ancestor',DOCS,rev],check=True)
    return rev

def add(rows,key,kind,args,count,needs=(),gpu=0,ram=6,disk=3):
    check(key not in rows and all(n in rows for n in needs),'DAG')
    rows[key]=dict(kind=kind,args=list(args),cost=[1,ram,gpu,disk],
        positions=count,needs=list(needs),cmd=['p14.queue','worker',key])
    return key

def registry(module,write=False):
    rows=module.build()
    doc=dict(label=module.LABEL,scope=module.SCOPE,rows=rows,source_plan=sha(module.PLAN),
             deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    data=(json.dumps(doc,sort_keys=True,ensure_ascii=False,indent=1)+'\n').encode()
    if write:
        check(ROOT.name.startswith('P14-dev-'),'registration in development checkout only')
        module.REG.write_bytes(data)
    check(module.REG.read_bytes()==data,'registry drift')
    return rows,sha(module.REG)

def base_binding():
    return dict(master_plan=sha(PLAN),docs_revision=DOCS,simulation_only=True)

def group(row):
    return row['kind']

def admit(row,active,tasks,rows):
    # W61 performs final, measured checks. Limit submissions rather than claiming all host CPUs.
    gpu=row['cost'][2]
    if gpu:
        return not any(q['cost'][2] for q in active)
    return sum(not q['cost'][2] for q in active)<int(os.environ.get('P14_CPU_WORKERS','12'))

def priority(r):
    return (not r['cost'][2], r['kind']=='control',r['args'])

def verified_job(key):
    ticket=POOL/(key+'.json')
    j=read(ticket)
    check(j['job']==key and j['state']=='ended' and j['exit_code']==0,'source not done')
    r=type(ROOT)(j['runtime'])
    check(r.parent==BASE and r.resolve()==r,'foreign root')
    base=r/'work/p04'/key
    d=read(base/'result.json')
    check(d['id']==key and not d['blocked'] and d['simulation_only'] and
          r.name=='MCP-RL-p04-'+d['source'][:12],'foreign result')
    return base,d

def accounted(result,expected):
    # Registration is the planned denominator even if entry was physically refused.
    check(expected>0 and result.get('positions',expected)==expected,'declared positions drift')
    check(result.get('status') in ('compared','no_entry') and
          result.get('physical')==(0 if result['status']=='no_entry' else expected),
          'incomplete physical group')
    return dict(result,positions=expected)
