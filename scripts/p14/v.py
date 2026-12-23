"""One CPU slot at most for the W61 packet-reuse engineering comparison."""
from .common import *
from . import common
LABEL='P14V'
PREFIX='P04-dev-PX14V-'
D=W/LABEL
REG=PLAN.with_name('v.json')
SCOPE='Isolated W57 packet implementation comparison, 8 moving parents, no policy updates.'

def build():
    rows={}
    first=add(rows,PREFIX+'build','build',[],0,ram=2,disk=1)
    trials=[]
    for i in range(8):
        trials.append(add(rows,PREFIX+f'control-cache-{i:02d}','control',[i,320 if i<2 else 600],
                          4,[first]+trials[:1],ram=2.25,disk=2))
    add(rows,PREFIX+'report','report',[],0,trials,ram=.75,disk=1)
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(**base_binding(),non_scientific=True,isolated_native=True)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'identity')

def admit(row,active,tasks,rows):
    if active:return False
    claims=0
    for l in 'RTU':
        for f in POOL.glob('P04-dev-PX14'+l+'-*.json'):
            if read(f)['state']in ('waiting','running'):claims+=1
    return claims<15

def run(out,row,rev):
    if row['kind']=='report':
        records={}
        for k in row['needs']:
            p,j=verified_job(k)
            check(j['source']==rev and not j['blocked'],'wrong result')
            records[k]=dict(evidence=read(p/'control.json'),memory=read(p/'memory.json'))
        put(out/'summary.json',dict(records=records,scope=SCOPE))
        return dict(status='summarized',physical=0)
    from .reuse import build_local,trial
    if row['kind']=='build':return build_local(out)
    return trial(out,*row['args'])
