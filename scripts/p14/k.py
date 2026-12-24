"""Full hard-ground 03 routes. Adopt the seven valid I sources under their original signatures."""
from .common import *
from . import i,common
from p08.v3_barrier import verify_publication
LABEL='P14K'
PREFIX='P04-dev-PX14K-'
D=W/LABEL
PLAN=i.PLAN
REG=PLAN.with_name('k.json')
SCOPE='06.2 01–04 corrected continuous rigid floor. Inherit 01, two 04 and four 02b. Exclude three I mixed routes.'
GPU=False
IREV='ba7b1003e5afd766fcb807e2cd61859776aa09b6'
IW=BASE/('MCP-RL-p04-'+IREV[:12])/'work/p04'
ID=IW/i.LABEL
SOURCE,STAMP=i.load()
INHERIT={k for k,r in SOURCE.items()if k==i.HISTORY or (r['kind']=='fixture' and r['args'][1]<2)
         or (r['args'][0]=='02b'and r['args'][-2:]==[1,0])}
MIXED={i.PREFIX+f'control-03-15800-{n}-0'for n in (0,2,3)}
def rename(k):return k.replace(i.PREFIX,PREFIX,1)
def prior(k):return k.replace(PREFIX,i.PREFIX,1)
END=rename(i.END)
def build():
    rows={}
    for k,r in SOURCE.items():
        old=k in INHERIT
        add(rows,rename(k),'import' if old else r['kind'],r['args'],0 if old else r['positions'],
             [rename(n) for n in r['needs']],ram=.55 if old else 1.9 if r['args'][0]=='03' else r['cost'][1],disk=r['cost'][3])
    check(len(INHERIT)==7 and sum(v['positions']for v in rows.values())==252,'unique positions')
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(**i.binding(),i_source=IREV,i_registry=STAMP,held=sha(ID/'HOLD'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'K binding')
def await_inputs(report0):
    i.await_inputs(report0)
    check(read(ID/'boundary.json')['source']==IREV and read(ID/'boundary.json')['registry']==STAMP and
          {p.stem for p in (ID/'intents').glob('*.json')}==INHERIT|MIXED,'I ownership')
def upstream(k):
    p,z=verified_job(k)
    if z['group']=='import':
        name=prior(k)
        check(name in INHERIT and sha(IW/name/'result.json')==z['foreign_result'],'import receipt')
        return verified_job(name)
    return p,z
def group(row):return row['args'][0]
def priority(row):
    if row['kind']=='import':return (-2,row['args'])
    return i.priority(row)
def admit(row,active,tasks,rows):
    if row['kind']=='import':
        x=read(ID/'status.json')['tasks'][prior(row['cmd'][-1])]
        if x['stage']=='error':return True
        if not (x['stage']=='done'and x.get('assets')):return False
    return i.admit(row,active,tasks,rows)
def run(out,row,rev):
    if row['kind']=='import':
        k=prior(row['cmd'][-1]);p,j=verified_job(k)
        check(p==IW/k and j['source']==IREV and j['registry']==STAMP and j['arguments']==row['args'],'prior inputs')
        t=read(ID/'status.json')['tasks'][k]
        check(t['assets']==verify_publication(k,IREV,t['lease']) and t['result']==sha(p/'result.json')
            and t['lease']==sha(POOL/(k+'.json')),'prior signature')
        put(out/'parent.json',dict(source=IREV,job=k,lease=t['lease'],assets=t['assets'],result=t['result']))
        return dict(status='inherited',physical=0,foreign_result=t['result'],inherited=j['physical'])
    if row['kind']=='gate':
        return i.review(out,row,resolve=upstream)
    if row['kind']=='qp':
        from . import i_qp
        return i_qp.run(out,row['args'][1:],row,upstream(row['needs'][0])[0])
    return i.run(out,row,rev)
