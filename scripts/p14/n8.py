"""Correct the M8 actuator order and field receipt. Same science, fresh censored cells."""
from . import m8 as main
from .common import *
from .continuation import Ledger
ledger=Ledger('n8')
LABEL=ledger.label
PREFIX=ledger.prefix
D=ledger.D
REG=ledger.reg
PLAN=ledger.path/'n8-protocol.json'
CFG=read(PLAN)
main.PLAN=PLAN
main.CFG=CFG
main.ledger=ledger
main.sim.SINGLE=tuple(i for i in range(16800,16864) if i not in (16800,16832))+(16896,16897)
main.sim.MULTI=tuple(range(16865,16896))+(16898,)
main.IDS=[*main.sim.SINGLE,*main.sim.MULTI]
END=ledger.key(main.P+'summary')
load=main.load
binding=main.binding
verify=main.verify
group=main.group
admit=main.admit
before_admission=main.before_admission
priority=main.priority
run=main.run
GPU=False
def await_inputs(t):
    ledger.check()
    b=read(main.ct.root(CFG['upstream'])/'P14R8'/'boundary.json')
    check(b['source']==t['upstream'] and b['M']==t['M']and b['veto']==t['veto'],'donor')
    check(len(set(main.IDS))==96 and list(main.sim.SINGLE)==CFG['single']and list(main.sim.MULTI)==CFG['repeat'],'split')
    check(not set(main.IDS)&set(CFG['technical_missing']),'old engineering paths')
    for i in main.IDS:
        check(main.sim.mission(i,i in main.sim.MULTI)[0]['parent']==i,'ID')
