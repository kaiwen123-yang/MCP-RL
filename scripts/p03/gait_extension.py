"""Preregistered supplement. All arms use previously declared samples and ceilings."""
from p03.next_pool import *
from p03.cmd_post import TRAIN,load_plan
R2=BASE/'MCP-RL-p03-7c5c693060fe'
STABLE=BASE/'MCP-RL-p03-e72b0e48ffcf'
BW=job('E09-bandwidth-7321-128')
ENG=job('E10-restart-7325')
FIRST=job('E09factor-track-7321-128')
REF=job('E09stable-track-7321-128')
ORIGINAL=job('E09eval-track-7321-128')
ARM=('dwell','quiet','restart')
SEEDS=(7321,7322,7323)
def r2():
    def ready(k,z,rows):
        status=read(R2/'work/p03/R2queue/status.json')
        return ('ready',dict(source=status['source'],rows=status['closed'])) if 'finished' in status else ('pending',None)
    serve('R2audit',{job('IROS-R2-review'):spec('r2_review',[R2],ram=3)},ready,1)
def factor(kind,arm,seed,ep):
    # 1 thread in torch, 1 GPU stream, same W61 allocation discipline.
    return job(f'{kind}factor-{arm}-{seed}-{ep}'),dict(spec('factor_eval',[kind,arm,seed,ep],ram=5,gpu=16000),cores=1)
def graph():
    plan={}
    for tag in load_plan():
        if tag=='recover-7324-24':continue
        k,z=factor('E09',*tag.split('-'))
        plan[k]=z
    # One engineering pilot. No pilot world enters matched comparisons.
    first=plan.pop(FIRST)
    q={FIRST:first,ENG:spec('e10_train',['restart',7325],ram=6,gpu=23376,scratch=2)}
    for i,seed in enumerate(SEEDS):
        for a in ('track','recover','mirror','nocue','sync'):
            for ep in (128,512):
                key=job(f'E09factor-{a}-{seed}-{ep}')
                if key in plan:q[key]=plan.pop(key)
        for arm in ARM[i:]+ARM[:i]:
            q[job(f'E10-{arm}-{seed}')]=spec('e10_train',[arm,seed],ram=6,gpu=23376,scratch=2)
            for ep in (128,512):
                q[job(f'E10eval-{arm}-{seed}-{ep}')]=dict(spec('e10_eval',[arm,seed,ep],ram=5,gpu=16000),cores=1)
                k,z=factor('E10',arm,seed,ep)
                q[k]=z
    q[job('E10-compare')]=spec('e10_compare',[],ram=3)
    check(len(q)==77 and not plan,'expected 30 new E09 panels, pilot, 9 E10, 36 assessments and comparison')
    return q
def source_record(k):
    t=lease(k)
    if t.get('state')!='ended' or t['exit_code']!=0:return None
    p=Path(t['runtime'])/'work/p03'/k
    f=p/('summary.json' if (p/'summary.json').exists() else 'receipt.json')
    if f.exists():return read(f)
def terminal(rows,k):
    return rows.get(k,{}).get('state') in END
def engineering():
    # Entry, measurement alignment and a real stopping problem are required.
    # These data are development gates. Never gate on the independent factor outcomes.
    z=source_record(REF)
    b=source_record(BW)
    if not z or not b:return None
    s=z['total']
    c=s['counts']
    a=b['stop']
    ok=(s['scheduled']==320 and c['before']>=256 and c['progress']>=256 and c['speed']>=256 and
        c['settled']<=240 and a['common']==320 and a['gate_disagreements']==0 and b['commands_matrix_equal']
        and all(b['comparisons'][key]['bitwise'] for key in ('pose','vel','ctrl','warning')))
    return dict(ok=bool(ok),before=c['before'],progress=c['progress'],speed=c['speed'],settled=c['settled'],
        dense=a['dense_pass_common'],replay=b['exact'],same_label=a['gate_disagreements']==0,
        rule='No positive learning gate. Endpoint and 20ms travel affect the new reward. Original stop definition is unchanged.')
def ready(k,z,rows):
    s=read(SER/'status.json')
    prior=s['rows']
    old_done=all(t['state'] in END for t in prior.values())
    if k==job('E10-compare'):
        if old_done and all(r['state'] in END for a,r in rows.items() if a!=k):return 'ready','all planned slots accounted'
        return 'pending',None
    if k==FIRST:
        if lease(BW).get('state')!='ended':return 'pending',None
        if not source_record(ORIGINAL):return 'blocked','missing frozen control'
        return 'ready','unique first hold matrix after bandwidth, independent of outcomes'
    if k==ENG:
        if not terminal(rows,FIRST):return 'pending',None
        if any(lease(t).get('state')!='ended' for t in (REF,BW)):return 'pending',None
        evidence=engineering()
        if not evidence or not evidence['ok']:return 'blocked',dict(reason='insufficient or unmatched motion data',evidence=evidence)
        if not old_done:
            active=[x for x,r in prior.items() if r['state'] in ('submitted','waiting','running')]
            if not (len(active)==1 and active[0].startswith(('P03-dev-E08-','P03-dev-E09-')) and
                    25<=prior[active[0]].get('update',0)<360):return 'pending',None
        return 'ready',evidence
    # Original series owns all long PPO capacity until it ends.
    if not old_done:return 'pending',None
    if z['module']=='p03.factor_eval' and z['args'][0]=='E09':
        _,arm,seed,epoch=z['args']
        a=job(f'E09eval-{arm}-{seed}-{epoch}')
        if prior.get(a,{}).get('state')!='done':return 'blocked','old assessment missing'
        return 'ready',dict(source=a,freeze=prior[a]['sha256'])
    if not terminal(rows,ENG):return 'pending',None
    e=source_record(ENG)
    if not e or e['update']!=24 or e['optimizer_steps']!=768 or not e['training_complete'] or e['checkpoint']['sha256']!=sha(OUT/ENG/'update-000024.pt'):
        return 'blocked','pilot checkpoint missing'
    if z['module']=='p03.e10_train':
        arm,seed=z['args']
        ctrl=[job(f'E09-{a}-{seed}') for a in ('recover','mirror')]
        if not all(prior[key]['state']=='done' for key in ctrl):return 'blocked','training controls absent'
        return 'ready',dict(controls=ctrl,qualification=engineering(),engineering=e['checkpoint'])
    arm,seed,epoch=z['args'][-3:]
    train=job(f'E10-{arm}-{seed}')
    if not terminal(rows,train):return 'pending',None
    if rows[train]['state']!='done':return 'blocked','E10 training interrupted'
    return 'ready',dict(training=train,epoch=epoch)
if __name__=='__main__':
    if sys.argv[1:]==['r2']:r2()
    elif sys.argv[1:]==['gpu']:serve('E10queue',graph(),ready,1)
    else:raise ValueError('mode')
