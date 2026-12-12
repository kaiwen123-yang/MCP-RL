"""Case 05 only. Read-only audit on D57, use with the accompanying physical source."""
from pathlib import Path
from p05.tail import case,read
import numpy as np,json
d=Path('/root/autodl-tmp/MCP-RL-p04-2acbe84bb84e/work/p04/P04-dev-XDR-05')
r=read(d/'result.json'); marks=case(5)[1]
o={}
for a in (b for b in marks if b['ordinal']==4):
 k=a['branch'];v=r['rows'][k];base=(v['window'][1]-v['window'][0])*10;lo=base+round(a['last_touch_ms']*5)-1
 th=read(d/'parent.json')['mass']*9.81*.1
 with np.load(d/k/'signals.npz')as z:
  t=z['raw_fz'][lo:lo+1251][:,[0,3]]
  assert t.shape==(1251,2)
  f={}
  for nm,col in [('FL',t[:,0]),('RR',t[:,1]),('joint',t.min(1))]:
   high=col>=th;islands=np.flatnonzero(np.diff(np.r_[False,high,False])).reshape(-1,2)
   f[nm]=dict(median_N=float(np.median(col)),peak_N=float(col.max()),fraction=float(high.mean()),longest_ms=.2*max([0]+[int(y-x-1)for x,y in islands]))
  o[k]=dict(threshold=th,n=len(t),touch=a['last_touch_ms'],measures=f)
print(json.dumps(o))
