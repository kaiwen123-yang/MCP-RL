"""One native lease per parent. Pair integrity, not success, controls expansion."""
from p03.next_pool import ROOT,OUT,job,spec,serve,read,sha,END
from p03.iros_r2 import design
def key(i):return job(f'IROS-R2-{i:02d}')
def admit(k,z,rows):
    i=int(z['args'][0])
    if i<3:return 'ready',dict(stage='pilot',route=design(i)['route'])
    prev=i%3
    old=rows[key(prev)]
    path=OUT/f'IROS-R2/parent-{prev:02d}/status.json'
    if path.exists():
        d=read(path);checks=d['checks']
        if any(u['comparable'] and not u['passed'] for u in checks.values()) or d['status'] in ('reconcile','causal_prefix_mismatch'):
            return 'blocked','causal or technical failure in pilot'
        required=['original'] if i<6 else ['original','edge','guard','oracle']
        if all(checks.get(a,{}).get('passed') for a in required):
            if not any(checks[a]['full_windows'] for a in required):return 'blocked','no pilot reached the endpoint'
            return 'ready',dict(prior=key(prev),required=required,observed={a:checks[a] for a in required},stage='prefix' if i<6 else 'full')
    if old['state'] in END:return 'blocked','pilot unverified'
    return 'pending',None
if __name__=='__main__':
    plan={key(i):spec('iros_r2',[i],ram=4,scratch=4,dest=f'IROS-R2/parent-{i:02d}') for i in range(12)}
    serve('R2queue',plan,admit,5)
