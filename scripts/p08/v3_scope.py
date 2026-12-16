"""Explicit scope for offline profiling or a future standalone W61 control.
No submission, queue flag, process signal or route selection.
"""
from contextlib import contextmanager
import os,sys
from pathlib import Path
from contextvars import ContextVar
from p07.common import ROOT,W,BASE,POOL,read,revision,check

JOB='P04-dev-P8-speed-check-03'
active=ContextVar('p08_v3_lab',default=False)

def require_lab():
    check(os.getenv('CODEX_HOOK')=='0','no remote assistant')
    if os.getenv('W61_SLOTS')=='local-dev-5080':
        check(ROOT.parent!=BASE and not ROOT.is_relative_to(BASE) and os.getenv('W61_POOL')!=str(POOL.parent),'local development marker on server')
        return
    check(active.get() and os.getenv('W61_SLOTS'),'dedicated future development ticket required')

@contextmanager
def target(*,child=False):
    check(sys.flags.optimize==0 and os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS')
          and ROOT.parent==BASE and ROOT==Path.cwd()==ROOT.resolve(),'standalone frozen tree only')
    rev=revision()
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and (W/(JOB+'.issued')).read_text().strip()==rev,'identity')
    t=read(POOL/(JOB+'.json'))
    pid=os.getppid() if child else os.getpid()
    check(t['state']=='running' and t['runtime']==str(ROOT) and t['job']==JOB
          and t['command']==['python','-B','-u','-m','p08.v3_target'] and t['pid']==pid
          and t['demand']['cores']>=4 and t['demand']['gpu_mib']>=17600,'no valid development lease')
    for f in POOL.glob('P04-dev-P8-*.json'):
        if f.stem!=JOB:check(read(f)['state']=='ended','other P08 work pending')
    # A scheduled gap is not the end of a research campaign.
    q=BASE/'MCP-RL-p04-cb4921852235/work/p04/P08-learn/status.json'
    state=read(q)
    check(state.get('finished') and not state['issues'] and state['counts']=={'done':144},
          'protect current science queue')
    token=active.set(True)
    try:yield rev
    finally:active.reset(token)
