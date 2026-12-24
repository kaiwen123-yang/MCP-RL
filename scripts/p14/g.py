"""06-S and 06-C1 dispatched together, followed by their measured time and feasibility decisions."""
from .common import *
from . import common
LABEL='P14G'
PREFIX='P04-dev-PX14G-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/plan.json'
REG=PLAN.with_name('g.json')
DESIGN='9814c167407a5256eddadf2c5b1db9ef7100643a'
SCOPE='06-S 144 + C1 96. Conditional C2 96, C3 216, main 192 + X 192 + X0 up to 96. Conditional 07a/08 432+64 positions.'
GPU=False
FIRST=('s','c1')
NEXT=('main','c2','c3')
TRIALS={'s':(15520,12,3,4),'c1':(15540,12,1,8),'main':(15600,24,1,20),
        'c2':(15632,12,1,8),'c3':(15648,12,2,9)}
GATE=PREFIX+'selection'
END=PREFIX+'summary'
def report(stage):return PREFIX+'read-'+stage
def build():
    rows={}
    batches={}
    def physical(stage,base):
        first,n,b,q=TRIALS[stage]
        jobs=[]
        for i in range(n):
            for j in range(b):
                k=PREFIX+f'control-{stage}-{first+i}-{j}'
                wait=base+ (jobs[:1] if stage in NEXT and jobs else [])
                jobs.append(add(rows,k,'control',[stage,first+i,j],q,wait,ram=2.25,disk=4))
        batches[stage]=jobs
        add(rows,report(stage),'read',[stage],0,jobs,ram=1.5,disk=1)
    for stage in FIRST:physical(stage,[])
    add(rows,report('clock'),'read',['clock'],0,batches['s']+batches['c1'],ram=2.25,disk=1)
    add(rows,GATE,'selection',[],0,[report(x)for x in ('s','c1','clock')],ram=1,disk=1)
    for stage in NEXT:physical(stage,[GATE])
    jobs=[]
    for parent in range(15712,15736):
        k=PREFIX+f'control-table-{parent}-0'
        jobs.append(add(rows,k,'control',['table',parent,0],22 if parent<15728 else 18,
                  [GATE,report('main')]+jobs[:1],ram=2.5,disk=5))
    add(rows,report('table'),'read',['table'],0,jobs,ram=2.25,disk=1)
    add(rows,END,'summary',[],0,[GATE],ram=1,disk=1)
    check(sum(r['positions']for r in rows.values())==1528,'06 and 07a/08 capacity')
    return rows

def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(master_plan=sha(PLAN),docs_revision=DESIGN,simulation_only=True,initial_positions=240,
                design=sha(ROOT/'scripts/p14/s6_scene.py'),signal=sha(ROOT/'scripts/p14/s6_signal.py'))
def verify(x):check(all(x[k]==v for k,v in binding().items()),'protocol drift')
def group(row):
    return row['kind']+'-'+str(row['args'][:1])
def priority(row):
    if row['kind']!='control':return (0,0,0)
    stage,parent,level=row['args']
    if stage=='table':return (1,(parent-15712)/24,stage)
    first,n,b,q=TRIALS[stage]
    return (1,((parent-first)*b+level)/(n*b),stage)
def await_inputs(report0):
    subprocess.run(['git','merge-base','--is-ancestor',DESIGN,report0['source']],check=True)
    check(read(PLAN)['first_wave']==['06-S','06-C1'],'plan')
    check(read(PLAN)['first_positions']==240,'planned first wave')

def selection():
    p,j=verified_job(GATE)
    check(p==W/GATE and sha(p/'decision.json')==j['decision_sha'],'different selection')
    return read(p/'decision.json')

def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done':
        routes=selection()
        for k,item in tasks.items():
            v=rows[k]
            if item['stage']=='new' and v['args'] and v['args'][0] in NEXT and not routes[v['args'][0]]:
                item.update(stage='not_selected',reason=routes['outcome'])
        main=tasks[report('main')]['stage']
        if not routes['main'] or (main=='done' and not read(W/report('main')/'result.json')['counts']['open_table']):
            for k,t in tasks.items():
                if t['stage']=='new' and rows[k]['args'][:1]==['table']:
                    t.update(stage='not_selected',reason='no qualifying weak-support increment')
    failed={group(rows[k])for k,v in tasks.items() if v['stage']=='error'}
    for k,v in tasks.items():
        if v['stage']=='new' and group(rows[k])in failed:
            v.update(stage='blocked',reason='technical failure within group')
        if v['stage']=='new' and any(tasks[n]['stage'] in ('error','blocked')for n in rows[k]['needs']):
            v.update(stage='blocked',reason='upstream technical failure')

def admit(row,active,tasks,rows):
    k=row['cmd'][-1]
    if k==END:
        return all(v['stage']=='not_selected' or (v['stage'] in ('done','error','blocked') and
              (not v.get('result') or v.get('assets'))) for name,v in tasks.items()if name!=END)
    if k==GATE:
        if not all(v.get('assets') for name,v in tasks.items() if rows[name]['args'] and rows[name]['args'][0] in (*FIRST,'clock')):return False
    if GATE in row['needs'] and not tasks[GATE].get('assets'):return False
    if row['args'][:1]==['table'] and row['kind']=='control':
        if not tasks[report('main')].get('assets'):return False
        if not read(W/report('main')/'result.json')['counts']['open_table']:return False
    return common.admit(row,active,tasks,rows)

def run(out,row,rev):
    kind=row['kind']
    if kind=='control':
        from .s6_control import run_group
        return run_group(out,row)
    if kind=='read':
        from . import s6_review as sr
        stage=row['args'][0]
        data=[(k,sr.record(k))for k in row['needs']]
        if stage=='s':result=sr.screen(out,data)
        elif stage=='c1':result=sr.clock_rows(out,data)
        elif stage=='clock':result=sr.timing(out,data)
        else:result=sr.comparison(out,stage,data)
        put(out/'report.json',result)
        return dict(status='measured',physical=0,report_sha=sha(out/'report.json'),counts=result['counts'])
    def measured(key):
        p,j=verified_job(key)
        check(p==W/key and j['source']==rev and j['report_sha']==sha(p/'report.json'),'report lineage')
        return read(p/'report.json')
    if kind=='selection':
        from .s6_review import decision
        doc=decision(*[measured(k)for k in row['needs']])
        put(out/'decision.json',doc)
        return dict(status=doc['outcome'],physical=0,decision_sha=sha(out/'decision.json'))
    config=selection()
    records={}
    for stage in (*FIRST,'clock',*NEXT,'table'):
        key=report(stage)
        if (D/'accepted'/(key+'.json')).exists() and not read(D/'accepted'/(key+'.json'))['blocked']:
            records[stage]=measured(key)['counts']
    put(out/'summary.json',dict(decision=config,reports=records,subsequent='Review 06 effects and 07a/08 replicas before scaling to 96 parents'))
    return dict(status='summarized',physical=0,covered=list(records))
