from p06.timed import *
torch.set_num_threads(1)
m,z=next(cache_rows(ld.CACHE,{'stress'}))
for view in TRAIN+TEST:
 k=190
 aug={name:v.copy() for name,v in z.items()}
 aug['x'][k:]=0;aug['pd'][k+1:]=0
 x,p,a,t=stream(m,z,view)
 xx,pp,aa,tt=stream(m,aug,view)
 assert np.array_equal(x[:k],xx[:k]) and np.array_equal(a[:k+1],aa[:k+1])
 print('ok',view,t.max())
d,h,summary=pack('cpu')
print(summary)
ix=torch.tensor([65,71,80,90,119,151],dtype=torch.long)
x,pd,avg=batch(d,ix)
net=Fusion('joint')
a,b,c,prob,g,w=net.estimate(x,pd,avg,torch.ones(6)*14)
assert (a[:,:,0]<=a[:,:,1]).all() and (a[:,:,1]<=a[:,:,2]).all()
prob.mean().backward()
print('fusion',sum(q.numel() for q in net.parameters()),float(net.stamp[-1].weight.grad.norm()),float(net.confidence[-1].weight.grad.norm()),float(net.mix[-1].weight.grad.norm()))
