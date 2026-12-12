"""E09 retains GPU priority. One short causal comparison at a time."""
from p03.next_pool import *
from p03.e11_run import ARMS,key
def ready(k,z,rows):
    if k!=key('identity'):
        old=rows[key('identity')]
        if old['state'] not in END:return 'pending',None
        if old['state']!='done':return 'blocked','instrumentation failed'
        ref=read(Path(old['receipt']))
        if not ref['ok'] or ref['requested']!=384 or ref['total_native_steps']!=23040000:return 'blocked','reference state'
    q=read(SER/'status.json')
    if not all(r['state'] in END for r in q['rows'].values()):
        busy=[(j,r) for j,r in q['rows'].items() if r['state'] in ('submitted','waiting','running')]
        if len(busy)!=1 or 'eval' in busy[0][0] or busy[0][1]['state']!='running':return 'pending',None
        # Keep checkpoint handoff intervals available for original evaluations.
        n=busy[0][1].get('update',0)
        if not (5<=n<=88 or 136<=n<=465):return 'pending',None
    if any(t.get('state')=='waiting' and t.get('demand',{}).get('gpu_mib',0)>0 for t in (read(f) for f in POOL.glob('P03-dev-*.json'))):return 'pending',None
    return 'ready',dict(checkpoint='track-7321-512',comparison='identity, mean2 vs delay10, slew, mean3 vs delay20')
if __name__=='__main__':serve('E11queue',{key(a):dict(spec('e11_run',[a],ram=5,gpu=16000,scratch=2),cores=1) for a in ARMS},ready,1)
