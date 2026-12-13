from p06.train import draw,command,Evidence
import torch
torch.set_num_threads(1)
p=draw(torch.arange(512),torch.zeros(512,dtype=torch.long),7811)
assert p.shape==(512,10)and torch.equal(p[::2,-1],p[1::2,-1])
for j in (0,100,158,260,400,599):
 act=command(p,torch.full((512,),j));assert torch.isfinite(act).all()
h=Evidence(3,'cpu')
go=torch.tensor([True,False,True])
z=torch.zeros(10,3,4);z[:,:,[0,3]]=42.
for i in range(3):
 y,q,s,r=h.read(z,go)
 assert s.sum()==0 and (r.sum()==2)==(i==2)
z=z[:,:,[1,0,3,2]]
for i in range(3):
 y,q,s,r=h.read(z,go)
 assert (s.sum()==2)==(i==2)
h.reset(torch.tensor([True,False,False]));assert h.last.tolist()==[0,0,-1]
print('paired/causal/reset/ordered',len(torch.unique(p[:,-1])),p[:,5].max().item())
