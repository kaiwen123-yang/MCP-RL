"""Resume only unexecuted P work. A local 'n' shadowed the N module before physical entry."""
from .common import *
from . import p
LABEL='P14P2'
PREFIX='P04-dev-PX14P2-'
PLAN=p.PLAN
REG=PLAN.with_name('p2.json')
D=W/LABEL
GPU=False
SCOPE=p.SCOPE
END=PREFIX+'summary'
ORIGINAL='ea76276f4d62e0b92b0f3966299fd0324a96bdc7'
PD=BASE/('MCP-RL-p04-'+ORIGINAL[:12])/'work/p04'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in p.PARENTS:add(rows,job(i),'control',['table',i],74,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(**p.binding(),failure=sha(PD/p.job(p.BEGIN)/'result.json'),original=ORIGINAL)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'P2 seal')
def await_inputs(report):
    p.await_inputs(report)
    state=read(PD/p.LABEL/'latest.json')
    check(state['source']==ORIGINAL and state['phase']=='hold' and not state['active'] and state['physics_positions']==0,'P inactive')
    check({q.stem for q in POOL.glob(p.PREFIX+'*.json')}=={p.job(p.BEGIN)},'old active jobs')
    old=PD/p.job(p.BEGIN)
    check(read(old/'result.json')['status']=='technical_error' and not list(old.glob('*.npz')),'pre-physics incident')
    check(read(PD/p.LABEL/'boundary.json')['protocol']==sha(PLAN),'unchanged science')
priority=p.priority
group=p.group
admit=p.admit
run=p.run
