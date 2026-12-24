"""Continue only a signed G selection that opens the variable-size waveform experiment."""
from .common import *
from . import g
from .e import bind
from p08.v3_barrier import verify_publication

LABEL='P14H'
PREFIX='P04-dev-PX14H-'
D=W/LABEL
PLAN=g.PLAN
REG=PLAN.with_name('h.json')
SCOPE='One G decision import, followed by its unissued main, C2, C3 and conditional 07a/08. No new first-wave parents.'
GPU=False
GREV='62c37e723605436464fe13786954429d5abb115a'
GW=BASE/('MCP-RL-p04-'+GREV[:12])/'work/p04'
GD=GW/g.LABEL
GATE=PREFIX+'selection'
END=PREFIX+'summary'
SOURCE,STAMP=g.load()
FIRST={k for k,v in SOURCE.items() if v['args'] and v['args'][0] in (*g.FIRST,'clock')}|{g.GATE}
REST=set(SOURCE)-FIRST
def report(stage):return PREFIX+'read-'+stage
def rename(k):return k.replace(g.PREFIX,PREFIX,1)

def build():
    rows={}
    add(rows,GATE,'import',[],0,ram=1,disk=1)
    for k,r in SOURCE.items():
        if k in FIRST:continue
        args=r['args']
        cost=r['cost']
        add(rows,rename(k),r['kind'],args,r['positions'],[rename(j)for j in r['needs']],
            ram=cost[1],gpu=cost[2],disk=cost[3])
    check(len(FIRST)==52 and len(rows)==90 and sum(x['positions'] for x in rows.values())==1288,'handover coverage')
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(g.binding(),source_g=GREV,registry_g=STAMP,initial_positions=0,inherited=240)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'successor identity')
def mark(rev):return dict(source=GREV,registry=STAMP,after=g.GATE,successor=rev,owner=LABEL)
def upstream(rev):
    check(read(GD/'HOLD')==mark(rev),'G owner')
    q=read(GD/'status.json')
    check(q['source']==GREV and q['registry']==STAMP and
          {p.stem for p in (GD/'intents').glob('*.json')}==FIRST,'only the first wave belongs to G')
    records={}
    for k in sorted(FIRST):
        t=q['tasks'][k]
        p,j=verified_job(k)
        a=read(GD/'accepted'/(k+'.json'))
        check(t['stage']=='done' and p==GW/k and j['source']==GREV and j['registry']==STAMP
              and j['arguments']==SOURCE[k]['args'] and a['result']==sha(p/'result.json')
              and a['lease']==sha(POOL/(k+'.json')) and not a['blocked'],'G evidence')
        check(verify_publication(k,GREV,a['lease'])==t['assets'],'G publication')
        records[k]=dict(lease=a['lease'],result=a['result'],assets=t['assets'])
    gate=GW/g.GATE
    check(sha(gate/'decision.json')==read(gate/'result.json')['decision_sha'],'signed selection')
    doc=read(gate/'decision.json')
    check(doc['main'] and doc['c2'] and doc['c3'],'waveform not selected')
    return doc,records

def await_inputs(report0):
    g.await_inputs(report0)
    upstream(report0['source'])

priority=g.priority
group=g.group
selection=bind(g.selection,GATE=GATE)
before_admission=bind(g.before_admission,GATE=GATE,report=report,selection=selection)
admit=bind(g.admit,GATE=GATE,END=END,report=report)
follow=bind(g.run,GATE=GATE,report=report,D=D,selection=selection)
def run(out,row,rev):
    if row['kind']=='import':
        doc,records=upstream(rev)
        put(out/'inputs.json',dict(source=GREV,registry=STAMP,records=records))
        put(out/'decision.json',doc)
        check(sha(out/'decision.json')==sha(GW/g.GATE/'decision.json'),'decision copy')
        return dict(status='inherited',physical=0,decision_sha=sha(out/'decision.json'),inputs=sha(out/'inputs.json'))
    return follow(out,row,rev)
