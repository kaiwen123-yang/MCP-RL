from p06.night import *
from p06.delay import delayed
import numpy as np,collections
from p06.timed import stream,cache_rows,ld
from p06.train import SEEDS as GAIT
rows=manifest()
assert set(MANDATORY+EXTRA).issubset(GAIT)
print(collections.Counter((v['kind'],v['state'])for v in rows.values()))
for r in rows.values():
 if r['state']=='pending':r['state']='done'
for remain,expect in [(14000,'repeat-7816'),(4000,'sweep-1'),(-1,None)]:
 data={k:v.copy()for k,v in rows.items()};ledger=[];choose(data,TARGET-remain,ledger,True)
 if expect:assert ledger[0]['group']==expect
 else:assert all(ended(r)for r in data.values())
 print(remain,ledger)
m,z=next(cache_rows(ld.CACHE,{'stress'}))
for lag in (2,4,6,8):
 x=delayed(z,lag);y=stream(m,z,'lag6'if lag==6 else 'delay'+str(lag))
 for a,b in zip(x,y):assert np.array_equal(a,b)
print('reference alignment and reserve logic passed')
