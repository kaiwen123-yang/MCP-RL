from p06.fusion import *
from p06.timed import stream
from force_data import cache_rows
from large_data import CACHE
torch.set_num_threads(1)
m,z=next(cache_rows(CACHE,{'train'}))
a,pd,avg,t=stream(m,z,'combo',True)
d={k:torch.from_numpy(v)for k,v in [('x',a),('pd',pd),('avg',avg),('held',z['sustained']),('y',z['y'])]}
d.update(classes=torch.randint(0,21,(len(a),2,2)),event=torch.randint(-1,2,(len(a),2)))
k=torch.arange(65,75)
for arm in ['plain','joint']:
 net,src=transfer(arm,7661,'cpu');net.eval()
 x,v,y=batch(d,k)
 with torch.autocast('cpu',dtype=torch.bfloat16):vals=net.estimate(x,v,y,torch.full((10,),m['threshold']))
 obj=terms(net,vals,d,k,torch.tensor([.1,.5,.9]))
 obj[0].backward()
 print(arm,src[:12],digest(net)[:15],float(obj[0].detach()),[float(u[-1].weight.grad.norm())for u in (net.mix,net.confidence,net.stamp)])
 del net,vals,obj
