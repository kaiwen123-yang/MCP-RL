"""Separate supplemental analyses of original native records. No simulation."""
from p03.next_pool import *
from p03.iros_events import SCHEDULE
def ready(k,z,r):
    if z['args']==['preview']:
        if lease(job('E09-bandwidth-7321-128')).get('state') not in ('running','ended'):return 'pending',None
        return 'ready','bandwidth admitted'
    if 'finished' not in read(SCHEDULE):return 'pending',None
    return 'ready','R1 closed'
if __name__=='__main__':
    plan={job('IROS-tail-'+s):spec('r1_tail',[s],ram=3) for s in ('preview','final')}
    serve('R1tail',plan,ready,1)
