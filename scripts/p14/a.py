"""Stage 00/01: old model audit, continuous reference, shadow and zero."""
from .common import *

LABEL='P14A'
PREFIX='P04-dev-PX14A-'
D=W/LABEL
REG=PLAN.with_name('a.json')
SCOPE='P14-00,01. 16 parents x 2 routes x 3 arms. No new policy training or holdout.'
def build():
    rows={}
    add(rows,PREFIX+'legacy','legacy',[],0,gpu=4096,ram=4)
    controls=[]
    for i in range(16):
        for bend in (0,1):
            controls.append(add(rows,PREFIX+f'control-{i:02d}-{bend}','control',[i,bend],3))
    for n in range(4):
        add(rows,PREFIX+f'forecast-{n}','forecast',[n],0,controls[8*n:8*n+8],gpu=4096)
    add(rows,PREFIX+'report','report',[],0,controls)
    return rows

def load(write=False):
    return registry(sys.modules[__name__],write)

def binding():
    return base_binding()

def verify(x):
    check(all(x[k]==v for k,v in binding().items()),'source drift')

def run(out,row,rev):
    if row['kind']=='legacy':
        from .diagnose import historic
        return historic(out)
    if row['kind']=='forecast':
        from .diagnose import forecast
        return forecast(out,row['needs'])
    if row['kind']=='control':
        from .motion import continuous
        i,b=row['args']
        return accounted(continuous(out,14000+i, (1 if i%2==0 else -1) if b else 0),3)
    records={k:read(W/k/'control.json') for k in row['needs']}
    return summarize(out,records)

def summarize(out,records):
    check(len(records)==32,'registration')
    summary={}
    for bend in (0,1):
        x=[d for d in records.values() if abs(d['bend'])==bend]
        summary[bend]=dict(scheduled=len(x),entered=sum(bool(q['physical'])for q in x),
            equal=sum(q['matched'] is True for q in x),passed=sum(q['passed']==3 for q in x),
            repeated=sum(q.get('repeated',False) for q in x))
    proceed=all(v['equal']==v['entered'] and v['passed']>=12 and v['repeated']>=12 for v in summary.values())
    put(out/'summary.json',dict(rows=records,by_route=summary,proceed=proceed))
    return dict(status='summarized',proceed=proceed,counts=summary,physical=0,
                decision='continue' if proceed else 'baseline review required')
