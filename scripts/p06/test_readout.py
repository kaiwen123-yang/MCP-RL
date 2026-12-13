from p06.fusion_eval import *
import torch
torch.set_num_threads(1)
net,src=fusion.transfer('joint',7661,'cpu')
net.eval()
m,z=next(cache_rows(ld.CACHE,{'stress'}))
for key in TEST:
 x,pd,avg,age=stream(m,z,key)
 ids=np.arange(65,72)
 y,p,w,u=predict(net,x,pd,avg,ids,m['threshold'],'cpu')
 assert p.shape==(m['n'],2) and np.isfinite(p[ids]).all()
 with torch.no_grad():
  stats=packet_rules(p,ids,age,avg,m['threshold'])
 print(key,np.round(p[ids].mean(),3))
for group,data in [('R2',cache_rows(ld.CACHE,{'stress'})),('XDR',all_xdr())]:
 total=[]
 for i,entry in enumerate(data):
  if group=='XDR':
   info,m,z=entry
   if m is None:continue
  else:m,z=entry[:2]
  classes=ld.labels(m,z);ids=np.arange(65,m['n'])
  x,pd,avg,age=stream(m,z,'clean')
  p=np.full((m['n'],2),.8)
  pred=packet_rules(p,ids,age,avg,m['threshold'])
  total.extend(events(m,classes,pred,age,'clean'))
 print(group,count([q for q in total if q['rule']=='pd9']))
for m,z,truth,gate,ids in ref.p1.iter_sources():
 for v in truth:
  assert set(range(v['k']-3,v['k']+1))<=set(ids)
print('P1 ok')
