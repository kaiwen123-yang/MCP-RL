"""Limited causal post-load tail with original mechanical and scheduler checks."""
from p03.next_pool import *
from p03.gait_extension import BW
from p03.r3_turn import old_data
from p03.iros_events import SCHEDULE
def key(i):return job('IROS-R3-'+str(i))
def ready(k,z,rows):
    i=int(z['args'][0])
    if i==18:
        p=rows[key(12)]
        if p['state'] not in END:return 'pending',None
        if p['state']!='done':return 'blocked','parent 12 technical'
        d=read(Path(p['receipt']))
        if d['status']!='complete' or not all(d.get(a) for a in ('matched','action_changed','expand')):
            return 'blocked','no verified intervention effect or violation'
    if lease(BW).get('state')!='ended':return 'pending',None
    if not all(lease(job('E09eval-track-7321-'+str(t))).get('state')=='ended' for t in [128,512]):
        return 'pending',None
    if sum(x['state']=='running' for x in read(SCHEDULE)['rows'].values())>11:return 'pending',None
    if any(read(p)['state']=='waiting' for p in POOL.glob('P03-dev-*.json')):return 'pending',None
    spec,nominal,raw=old_data(i)
    return 'ready',dict(source=nominal['parent_sha256'],checkpoint='release + 800 ms',
                        preserve_old=True,needs_verified_state_and_contact=True)
if __name__=='__main__':
    q={key(i):spec('r3_turn',[i],ram=4,scratch=2,dest=f'IROS-R3/parent-{i}') for i in (12,18)}
    serve('R3queue',q,ready,1)
