"""W5: larger deposition grid, same cell coordinates and antecedent W4 policy."""
from .common import *
from . import w2,w4,d4,j2,s
import numpy as np
from collections import defaultdict,Counter

LABEL='P14W5'
PREFIX='P04-dev-PX14W5-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/w5-protocol.json'
REG=PLAN.with_name('w5.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
END=PREFIX+'summary'
P=BASE/('MCP-RL-p04-'+CFG['W4'][:12])/'work/p04'
LONG=list(w4.BLOCKS['long'])
STRESS=[i for i in w4.BLOCKS['stress'] if w4.assignment(i)['layout']=='from_entry']
IDS=LONG+STRESS


def job(i):return PREFIX+f'control-{i}'
def upstream(i):return [w4.job(i,h) for h in ([3] if i in LONG else [1,2])]


def build():
    rows={}
    for i in IDS:add(rows,job(i),'control',['wide',i],6 if i in LONG else 48,ram=3,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1.5,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(plan_hash=sha(PLAN),prior=sha(w4.REG),lib=sha(d4.WIDE),M=sha(w4.m_speed.library),veto=j2.binding()['veto'])
def verify(t):check(t==dict(t,**binding()),'W5 version')
def await_inputs(t):
    a=read(P/w4.LABEL/'boundary.json')
    check(a['source']==CFG['W4']and a['registry']==t['prior']and a['veto']==t['veto']and a['M']==t['M'],'same origin')
    check(CFG['original']==[64,20]and CFG['replacement']==[704,128]and CFG['cell_m']==.12,'grid')
    check(len(IDS)==36,'grid population')
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    if len(active)>=int(os.getenv('P14_CPU_WORKERS','4')):return False
    if r['args'][0]=='summary':return True
    return all((P/w4.LABEL/'accepted'/(k+'.json')).is_file()for k in upstream(r['args'][1]))


def prior(k):return j2.signed(P,CFG['W4'],k)


def trace(env,d,initial,old,ref):
    args=w4.options(d,env,old['actual_gait'],old['clock'],len(ref))
    a,z,e,r,wet=w2.invoke(args,d,initial,w4.SURFACES[old['profile']],ref)
    diag=d4.read_diagnostic(d4.WIDE)
    lifts=w2.measure(a,z,e,r,wet)
    w4.observe(a,z,e)
    check(not diag[4],'replacement range')
    start=float(initial[0][0])
    cutoff=max(0,int(np.floor((diag[2]-start)/.002+1.e-5)))if diag[1]else None
    a.update(first_outside_tick=cutoff,old_domain_queries=int(diag[1]),all_new_assignments=int(diag[0]),
             terminal_geom=int(diag[11]),pose_threshold=bool(diag[9]))
    return a,z,e,r,wet,lifts


def compare(a,z,old,file):
    check(a['input_sha']==old['input_sha'] and sha(file)==old['trajectory_sha256'],'origin')
    same=all(a[k]==old[k]for k in ['ctrl_hash','ticks','steps','qualified','stop','slip_m','progress_m'])
    cutoff=a['first_outside_tick']
    with np.load(file)as src:
        n=min(len(z),old['ticks'])
        delta=np.flatnonzero(np.any(z[:n,37:49]!=src['command'][:n],axis=1))
        control=int(delta[0])if len(delta)else None
        k=min(n,cutoff if cutoff is not None else n)
        check(np.array_equal(src['command'][:k],z[:k,37:49]) and
              np.array_equal(src['state'][:(k+4)//5],z[:k:5,:37]),'pre-alias mismatch')
        same=same and np.array_equal(src['state'],z[::5,:37])
    check(same or cutoff is not None,'difference with no old-grid overflow')
    a.update(prefix_ticks=k,first_command_change=control,same=bool(same),source_sha=old['trajectory_sha256'],
         before_qualified=old['qualified'],before_completed=old['completed'],before_slip=old['slip_m'],
         before_cost=old['work_J'],before_rmse=old['rmse'],before_stop=old['stop'],
         before_ticks=old['ticks'],before_utility_loss=old['timing_loss'])


def rerun(out,i):
    d=w4.assignment(i);a=prior(w4.entry(i))
    if not a['entered']:return dict(parent=i,entered=False,rows=[],physical=0)
    f=P/w4.entry(i)/'integration.npz'
    check(sha(f)==a['state'],'initial')
    with np.load(f)as src:start=(src['q0'],src['state'])
    env=w2.sim.environment(d4.WIDE);rows=[];seen={}
    ref=w4.m_speed.commands(d['speed'],3,d['bend'],w4.CFG['long_ticks']) if i in LONG else w2.commands(d,w4.CFG['ticks'])
    for k in upstream(i):
        group=prior(k)
        check(group['assigned']==d,'mission')
        for old in group['rows']:
            name=old['profile']
            if not w4.SURFACES[name]['cond'][2]:continue
            tag=old['key']
            if old['reused']:
                check(old['reused'] in seen,'reference')
                r=dict(seen[old['reused']],variant=old['variant'],key=tag,reused=old['reused'])
                rows.append(r);continue
            put(out/'live.json',dict(at=now(),phase=tag,completed=len(rows),planned=6 if i in LONG else 48))
            r,z,e,u,w,lifts=trace(env,d,start,old,ref)
            compare(r,z,old,P/k/(tag+'.npz'))
            r.update({q:old[q] for q in ('cohort','variant','profile','key','clock','actual_gait','reused','mission','layout')})
            r['prior_job']=k
            if not r['same']:r['trajectory_sha256']=w2.store_trace(out/(tag+'.npz'),z,e,u,w,lifts)
            rows.append(r);seen[tag]=r
    check(len(rows)==(6 if i in LONG else 48),'expected positions')
    return dict(parent=i,entered=True,physical=len(seen),rows=rows)


def report():
    groups=defaultdict(Counter);missing=[];n=0
    for i in IDS:
        a=s.get(job(i));n+=a['physical']
        if not a['entered']:missing.append(i)
        for r in a['rows']:
            g=groups[r['cohort']+'/'+r['profile']+'/'+r['variant']]
            g.update(n=1,old_pass=r['before_qualified'],new_pass=r['qualified'],same=r['same'],
               reused=bool(r['reused']),overflow=r['first_outside_tick']is not None,invalid=not r['numerical_ok'])
    return dict(physical_total=n,groups=groups,missing=missing,formal=False)


def run(out,row,rev):
    k,*args=row['args']
    if k=='wide':obj=rerun(out,*args);n=obj['physical']
    else:obj=report();n=0
    put(out/'data.json',obj)
    return dict(status='measured'if obj.get('entered',True)else'no_entry',
                positions=row['positions'],physical=n,digest=sha(out/'data.json'))
