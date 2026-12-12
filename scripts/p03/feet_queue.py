"""Independent foot diagnostics, no repeated histories or physics evaluations."""
from p03.next_pool import *
from p03.cmd_post import TRAIN,series_state
from p03.gait_extension import BW
LATE=job('E09-bandwidth-7321-512')
def graph():
    q={}
    for t in [512,128]:
        q[job(f'contact-7321-{t}')]=spec('contact_quality',[t],ram=5)
    for kind,seeds,arms in [('E09',(7321,7322,7323),('track','recover','mirror','nocue','sync')),
                              ('E08',(7313,7314,7315,7316),('straight','speed'))]:
        for seed in seeds:
            for t in (512,128):
                for arm in arms:
                    q[job(f'feet-{kind}-{arm}-{seed}-{t}')]=spec('feet_motion',[kind,arm,seed,t],ram=2)
    check(len(q)==48,'test denominator')
    return q
def ready(k,z,rows):
    if z['module']=='p03.contact_quality':
        original=BW if z['args']==['128'] else LATE
    else:
        kind,a,seed,t=z['args']
        suffix='' if kind=='E08' and t=='512' else 'eval'
        original=job(kind+suffix+'-'+a+'-'+seed+('-'+t if suffix else ''))
        if series_state()[original]['state'] in END and series_state()[original]['state']!='done':return 'blocked','invalid assessment'
    r=lease(original)
    if r.get('state')!='ended':return 'pending',None
    if r['exit_code']!=0:return 'blocked','prior interrupted'
    busy=[read(f) for f in POOL.glob('P03-dev-*.json')]
    if any(t.get('state')=='waiting' and t.get('demand',{}).get('gpu_mib',0)>0 for t in busy):return 'pending',None
    if sum(v['state']=='running' and v['job'].startswith('P03-dev-IROS-R') for v in busy)>17:return 'pending',None
    return 'ready',dict(ticket=original,sha=sha(POOL/(original+'.json')))
if __name__=='__main__':
    mode=sys.argv[1]
    check(mode in ['feet','contact'],'mode')
    tasks={k:v for k,v in graph().items() if k.startswith('P03-dev-'+mode+'-')}
    check(len(tasks)==(46 if mode=='feet' else 2),'audit plan')
    serve(mode+'-queue',tasks,ready,1)
