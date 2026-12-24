"""P14B pilot DAG. Do not use P13 holdouts or issue a training job here."""
import time
from .common import *

LABEL='P14B'
PREFIX='P04-dev-PX14B-'
D=W/LABEL
REG=PLAN.with_name('b.json')
A='734ae418c0b88db75324cfa867eda708e1e51d8b'
AR=BASE/('MCP-RL-p04-'+A[:12])/'work/p04'
AK='P04-dev-PX14A-report'
SCOPE='P14-02..05. Matched development pilots after 01. No holdout or training.'
# First case per independent instrument checks technical integrity. A null effect remains valid.
PHASES={2:(14112,48,1,8),3:(14176,24,1,12),4:(14208,24,3,10),5:(14240,24,3,6)}

def build():
    rows={}
    summaries=[]
    for stage,(first,count,blocks,size) in PHASES.items():
        group=[]
        for i in range(count):
            for b in range(blocks):
                key=PREFIX+f'control-{stage:02d}-{first+i:05d}-{b}'
                needs=group[:1] if group else []
                if stage==5 and not group:
                    needs=[PREFIX+'control-04-14208-0']
                group.append(add(rows,key,'control',[stage,first+i,b],size,needs,disk=4))
        summaries.append(add(rows,PREFIX+f'report-{stage:02d}','report',[stage],0,group))
        if stage in (2,3):
            for i in range(0,len(group),8):
                add(rows,PREFIX+f'packet-{stage:02d}-{i//8}','packet',[stage,i//8],0,group[i:i+8],gpu=4096)
    add(rows,PREFIX+'summary','summary',[],0,summaries)
    check(sum(r['positions'] for r in rows.values())==1824,'local denominator')
    return rows

def load(write=False):
    return registry(sys.modules[__name__],write)

def group(row):
    return row['kind']+str(row['args'][:1])

def priority(row):
    if row['kind']!='control':return (0,row['kind'],row['args'])
    stage,parent,b=row['args']
    first,count,blocks,_=PHASES[stage]
    return (1,((parent-first)*blocks+b)/(count*blocks),stage)

def binding():
    return dict(**base_binding(),predecessor_source=A,predecessor_job=AK,
                prior_registry=sha(PLAN.with_name('a.json')))

def verify(x):
    check(all(x[k]==v for k,v in binding().items()),'source drift')

def input_gate():
    status=read(AR/'P14A/latest.json')
    check(status.get('source',A)==A,'different run')
    record=AR/'P14A/accepted'/(AK+'.json')
    if not record.exists():
        if status.get('finished') or status.get('phase')=='stopped_on_error':
            return 'review_01',dict(reason='missing 01 summary',errors=status.get('issues'))
        return 'awaiting_01',dict(counts=status.get('counts'),at=status.get('at'))
    item=read(record)
    if item['blocked']:return 'review_01',dict(reason='01 blocked')
    path,res=verified_job(AK)
    check(path==AR/AK and res['source']==item['source']==A and
          res['registry']==sha(PLAN.with_name('a.json')) and item['lease']==sha(POOL/(AK+'.json'))
          and item['result']==sha(path/'result.json'),'changed 01 evidence')
    log=read(path/'summary.json')
    check(len(log['rows'])==32 and log['proceed']==res['proceed'],'01 gate identity')
    payload=dict(receipt=item,summary=sha(path/'summary.json'),counts=res['counts'])
    if not res['proceed']:return 'review_01',payload
    for key,v in log['rows'].items():
        check(key.startswith('P04-dev-PX14A-control-') and v==read(AR/key/'control.json'),'01 sample')
    # The release pipeline is shared. Do not add a second batch on top of unpublished 01 evidence.
    if not status.get('finished') or status.get('awaiting_upload') or status.get('issues'):
        return ('review_01' if status.get('finished') else 'awaiting_01_publication'),payload
    return 'accepted',payload

def await_inputs(report):
    while True:
        phase,evidence=input_gate()
        if phase=='accepted':
            file=D/'upstream.json'
            if file.is_file():check(read(file)==evidence,'01 receipt changed')
            else:put(file,evidence)
            print(now(),'accepted 01',evidence['counts'],flush=True)
            return
        state=dict(report,at=now(),phase=phase,upstream=evidence,active=[],finished=False)
        put(D/'latest.json',state)
        print(now(),phase,evidence.get('counts'),flush=True)
        if phase=='review_01':
            put(D/'review.json',state)
            return
        time.sleep(35)

def before_admission(rows,tasks):
    if (D/'review.json').is_file():
        for t in tasks.values():
            if t['stage']=='new':t.update(stage='blocked',reason='01 review')
        return
    # Stop expanding a compromised comparison, keep the attempted denominators.
    for k,t in tasks.items():
        if t['stage']=='new' and any(tasks[d]['stage']=='blocked' for d in rows[k]['needs']):
            t.update(stage='blocked',reason='upstream quarantine')
    for k,t in list(tasks.items()):
        if t['stage']=='error' and rows[k]['kind']=='control':
            for q,x in tasks.items():
                if x['stage']=='new' and group(rows[q])==group(rows[k]):
                    x.update(stage='blocked',reason='review technical or prefix failure')

def run(out,row,rev):
    gate=read(D/'upstream.json')
    check(gate['receipt']['source']==A and gate['summary']==sha(AR/AK/'summary.json')
          and read(AR/AK/'result.json')['proceed'],'lost upstream')
    return run_pilot(out,row)

def payload(row,gate):
    """The gate is a verified dispatch prerequisite, never a simulation or report."""
    if row['kind'] not in ('packet','report','summary'):
        return row
    prefix=gate.removesuffix('pass01')
    k=row['cmd'][-1]
    check(gate==prefix+'pass01' and k.startswith(prefix),'pilot identity')
    spec=build().get(PREFIX+k[len(prefix):])
    check(spec and spec['kind']==row['kind'] and spec['args']==row['args'],'pilot group drift')
    inputs=[prefix+s[len(PREFIX):] for s in spec['needs']]
    check(row['needs']==[gate,*inputs],'pilot dependencies differ from registration')
    return dict(row,needs=inputs)

def run_pilot(out,row,gate=None):
    if gate is not None:
        row=payload(row,gate)
    if row['kind']=='control':
        from .branches import execute,conditions
        count=sum(len(case[-1]) for case in conditions(*row['args']))
        check(count==row['positions'],'branch grid drift')
        return accounted(execute(out,*row['args']),count)
    if row['kind']=='packet':
        from .audit import packets
        return packets(out,row['needs'])
    if row['kind']=='report':
        from .audit import report
        return report(out,row['args'][0],row['needs'])
    check(row['kind']=='summary','unknown kind')
    reports={k:read(W/k/'report.json')['counts'] for k in row['needs']}
    put(out/'summary.json',dict(stages=reports,gate='scientific review required before 06/07'))
    return dict(status='pilot_summary',counts=reports,physical=0)
