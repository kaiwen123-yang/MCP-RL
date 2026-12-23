"""Independent latency and memory lane. No official pilot or holdout samples."""
from .common import *
from . import common
LABEL='P14T'
PREFIX='P04-dev-PX14T-'
D=W/LABEL
REG=PLAN.with_name('t.json')
SCOPE='Engineering only. 8 paired timing parents and 4 independent full-sized memory loads.'
def build():
    rows={}
    timing=[]
    for i in (1,0,2,3,4,5,6,7):
        timing.append(add(rows,PREFIX+f'control-time-{i:02d}','control',['time',i,320 if i<2 else 800],
                          4,timing[:1] if i>=2 else [],ram=2.25,disk=2))
    mem=[]
    for stage,count in ((2,8),(3,12),(4,10),(5,6)):
        mem.append(add(rows,PREFIX+f'control-size-{stage:02d}','control',['size',stage,15280+stage],count,
                       ram=2.5,disk=4))
    add(rows,PREFIX+'clocks','clocks',[],0,timing,ram=.75,disk=1)
    add(rows,PREFIX+'sizes','sizes',[],0,mem,ram=.75,disk=1)
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(**base_binding(),non_scientific=True,peak_sample_s=.25)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'identity')
def priority(r):
    if r['kind']!='control':return (0,0)
    tag,s,_=r['args']
    return (1,{1:0,0:1}.get(s,2*s+1) if tag=='time' else 2*s-2)
def group(r):return r['kind']+str(r['args'][:1])
def admit(row,active,tasks,rows):
    return common.admit(row,active,tasks,rows)

def run(out,row,rev):
    if row['kind']=='control':
        tag,index,value=row['args']
        if tag=='time':
            from .timing import measure
            return measure(out,index,value)
        from . import branches
        from p09.reward import scoped
        # 02's engineering parent uses the weak response grid without reusing its physical state.
        def engineering_grid(stage,parent,block):
            return branches.conditions(stage,14112 if stage==2 else parent,block)
        create=scoped(branches.execute,conditions=engineering_grid)
        block=2 if index==5 else 0
        count=sum(len(v[-1]) for v in engineering_grid(index,value,block))
        result=accounted(create(out,index,value,block),count)
        return dict(result,engineering=True)
    summary={}
    for k in row['needs']:
        p,j=verified_job(k)
        check(j['source']==rev and not j['blocked'],'profile source')
        summary[k]=dict(memory=read(p/'memory.json'),status=j['status'],wall_s=j['wall_s'],
               positions=j['positions'],physical=j['physical'],result=sha(p/'result.json'))
        if row['kind']=='clocks' and j['physical']:
            z=read(p/'control.json')
            summary[k]['clocks']={arm:rec['profile'] for arm,rec in z['rows'].items()}
    put(out/'summary.json',dict(non_scientific=True,jobs=summary))
    return dict(status='engineering_summary',jobs=len(summary),physical=0)
