"""Exercise remaining post-processing classes on the four independent engineering parents.
Two of the input jobs are applicable to the packet diagnostic. Neither formal data nor holdouts.
"""
import types
from .common import *
from .budgets import TW,TREV
from p08.v3_barrier import verify_publication
LABEL='P14E'
PREFIX='P04-dev-PX14E-'
D=W/LABEL
REG=PLAN.with_name('e.json')
SCOPE='Resource calibration only. Real packet and aggregation kernels on completed engineering inputs.'
def build():
    rows={}
    p=add(rows,PREFIX+'packet','packet',[2,3],0,gpu=4096,ram=3,disk=1)
    q=add(rows,PREFIX+'report','report',[2,3,4,5],0,ram=.875,disk=1)
    add(rows,PREFIX+'summary','summary',[],0,[p,q],ram=.75,disk=1)
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(**base_binding(),source_t=TREV,non_scientific=True)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'identity')
def bind(fn,**changes):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**changes),fn.__name__,fn.__defaults__,fn.__closure__)

def run(out,row,rev):
    from . import audit
    if row['kind']=='summary':
        results={}
        for key in row['needs']:
            base,j=verified_job(key)
            check(j['source']==rev and base.parent==W,'wrong group')
            results[key]=dict(peak=read(base/'memory.json'),status=j['status'],hash=sha(base/'result.json'))
        put(out/'summary.json',dict(outputs=results,study=SCOPE))
        return dict(status='summarized',physical=0)
    ks=[]
    for stage in row['args']:
        key=f'P04-dev-PX14T-control-size-{stage:02d}'
        base,j=verified_job(key)
        proof=read(TW/'P14T/accepted'/(key+'.json'))
        check(base.parent==TW and j['source']==TREV and j['matched'] and j['physical']==j['positions']
              and proof['result']==sha(base/'result.json') and proof['lease']==sha(POOL/(key+'.json')),'calibration')
        verify_publication(key,TREV,proof['lease'])
        ks.append(key)
    record=bind(audit.record,W=TW)
    if row['kind']=='packet':
        return bind(audit.packets,W=TW,record=record)(out,ks)
    # Batch all four reports inside one measurement window. Never mix stage outcomes.
    results={}
    for k,stage in zip(ks,row['args']):
        folder=out/f'stage-{stage:02d}'
        folder.mkdir()
        results[stage]=bind(audit.report,W=TW,record=record)(folder,stage,[k])['counts']
    put(out/'report.json',dict(calibration=results,scope=SCOPE))
    return dict(status='report_profile',physical=0)
