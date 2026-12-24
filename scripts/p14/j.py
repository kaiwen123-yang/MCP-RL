"""06.2 gated continuation. The gate and closeout are real recorded jobs even when no new arm is legal."""
from .common import *
from . import common,k as prior
from p08.v3_barrier import verify_publication
import time
LABEL='P14J'
PREFIX='P04-dev-PX14J-'
D=W/LABEL
PLAN=prior.PLAN
REG=PLAN.with_name('j.json')
SCOPE='06.2 05a–11. Read the signed K result. Reachable upper bound: 3,056 new physical branches.'
GPU=False
KREV='c4c0f93c1b165779a2e3d0a1164fad80b8584ec6'
KW=BASE/('MCP-RL-p04-'+KREV[:12])/'work/p04'
KD=KW/prior.LABEL
FIRST=PREFIX+'carry'
END=PREFIX+'11'
FAMILY=('N','T','NT','U')
# starting ID, number of fathers, blocks, arms per block
SHAPE={'05a':(16000,16,3,8),'05b':(16016,48,3,8),'06':(16064,32,2,8),
       '08':(16096,24,2,9),'09':(16120,48,2,4),'10':(16168,24,2,4)}
NEEDS={'05a':[],'05b':['05a'],'06':['05a'],'08':['05a'],'07':['06'],
       '09':['05b','06','07','08'],'10':['09']}
def name(s):return PREFIX+'read-'+s
def build():
    rows={}
    add(rows,FIRST,'carry',['start'],0,ram=.5,disk=1)
    for stage in NEEDS:
        prev=[FIRST]+[name(t)for t in NEEDS[stage]]
        if stage=='07':
            add(rows,name(stage),'reduce',[stage],0,prev,ram=1.25,disk=1)
            continue
        base,n,blocks,count=SHAPE[stage];group0=[]
        for d in range(n):
            for b in range(blocks):
                p=base+d
                key=PREFIX+f'control-{stage}-{p}-{b}'
                ix=d//4+(4 if stage=='05b'else 0)
                add(rows,key,'control',[stage,p,FAMILY[d%4],b,ix],count,prev+group0[:1],ram=2.2,disk=3)
                group0.append(key)
        add(rows,name(stage),'reduce',[stage],0,group0,ram=1.55,disk=1)
    add(rows,END,'summary',['11'],0,[FIRST],ram=.8,disk=1)
    check(sum(x['positions']for x in rows.values())==3056,'conditional budget')
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(master_plan=sha(PLAN),simulation_only=True,prior=KREV,registry_k=sha(prior.REG),
        gated_positions=3056,first_positions=264)
def verify(x):check(all(x[k]==v for k,v in binding().items()),'J seal')
def await_inputs(report0):
    b=read(KD/'boundary.json')
    check(b['source']==KREV and b['registry']==sha(prior.REG),'K ownership')
    put(D/'waiting.json',dict(source=KREV,at=now(),state='waiting_for_K',no_wall_deadline=True))
    while not (KD/'complete.json').is_file():
        q=read(KD/'latest.json')
        check(q['phase']!='stopped_on_error','K interrupted')
        time.sleep(16)
    put(D/'waiting.json',dict(source=KREV,at=now(),state='K_ended'))
def group(r):return r['kind']+'-'+r['args'][0]
def priority(r):
    a=r['args']
    if r['kind']!='control':return (0,0)
    base,n,b,q=SHAPE[a[0]]
    return (1,((a[1]-base)*b+a[3])/(n*b),a[0])
def measured(key):
    d,r=verified_job(key)
    check(d==W/key and sha(d/'report.json')==r['digest'],'decision lineage')
    return read(d/'report.json')
def before_admission(rows,tasks):
    if tasks[FIRST]['stage']!='done':return
    allowed=measured(FIRST)['passed']
    for s,parents in NEEDS.items():
        status=[tasks[name(a)]['stage']for a in parents]
        reject=not allowed or 'not_selected'in status
        if not reject and all(z=='done'for z in status):
            reject=not all(measured(name(a))['passed'] for a in parents)
        if reject:
            for m,r in rows.items():
                if r['args'][0]==s and tasks[m]['stage']=='new':
                    tasks[m].update(stage='not_selected',reason='failed stage entry '+s)
    for m,r in rows.items():
        if tasks[m]['stage']=='new' and any(tasks[n]['stage']in ('blocked','error')for n in r['needs']):
            tasks[m].update(stage='blocked',reason='bad evidence')
def admit(r,active,tasks,rows):
    if r['kind']=='summary':
        return all(t['stage']=='not_selected'or (t['stage']in ('done','blocked','error')and
           (not t.get('result')or t.get('assets')))for key,t in tasks.items()if key!=END)
    if not all(tasks[n].get('assets')for n in r['needs']):return False
    return common.admit(r,active,tasks,rows)
def carry():
    s=read(KD/'complete.json')
    check(s['results']==sha(KD/'status.json') and s['source']==KREV,'upstream status')
    if s['phase']!='complete':
        return dict(passed=False,prior=KREV,failed_checks=['upstream_technical_error'],details=s['issues'])
    d,r=verified_job(prior.END)
    z=read(KD/'status.json')['tasks'][prior.END]
    check(d==KW/prior.END and r['source']==KREV and sha(d/'gate.json')==r['gate_sha']and
       z['assets']==verify_publication(prior.END,KREV,z['lease']) and z['result']==sha(d/'result.json'),'K signature')
    return dict(read(d/'gate.json'),prior=KREV,receipt=z['assets'],sha256=r['gate_sha'])
def run(out,row,rev):
    s=row['args'][0]
    if s=='start':record=carry()
    elif s=='11':
        gate=measured(FIRST)
        record=dict(prior=gate,completed={},unselected=[],next='Review each experiment family before signing P14-07')
        for v in NEEDS:
            key=name(v)
            if (D/'accepted'/(key+'.json')).exists()and not read(D/'accepted'/(key+'.json'))['blocked']:
                record['completed'][v]=measured(key)['outcome']
            else:record['unselected'].append(v)
        record.update(passed=record['completed'].get('10')=='pass',
            outcome='review_joint_evidence'if not record['unselected']else 'review_failed_prerequisites')
    elif row['kind']=='control':
        from .j_cases import make
        cfg=measured(FIRST)
        if s!='05a':
            a=measured(name('05a'));cfg.update(front=a['front'],table=a['table'],preset=a['preset'])
        if s in ('09','10'):
            cfg['cut']=measured(name('07'))['cut']
            cfg['table']=measured(name('05b'))['table']
            cfg['preset']=measured(name('05b'))['preset']
        return make(out,row,cfg)
    else:
        from .j_review import reduce
        record=reduce(s,row,out)
        record['outcome']='pass' if record['passed']else 'diagnostic'
    put(out/'report.json',record)
    return dict(status=record.get('outcome','admitted' if record['passed']else 'not_qualified'),physical=0,
                passed=record['passed'],digest=sha(out/'report.json'))
