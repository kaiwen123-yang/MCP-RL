"""Read-only 500 Hz measurements at the original ten-substep cadence."""
from p02x.gpu import wp
from p03.cmd_bandwidth import Recorder
from p08.rigid_control import N, STEPS

@wp.kernel
def pressure(ids: wp.array(dtype=wp.vec2i), worlds: wp.array(dtype=int),
             points: wp.array(dtype=wp.vec3), n: wp.array(dtype=int),
             feet: wp.array(dtype=int), forces: wp.array(dtype=wp.spatial_vector),
             out: wp.array3d(dtype=float)):
    j=wp.tid()
    if j>=n[0]:
        return
    for k in range(4):
        s=float(0.)
        if ids[j][1]==feet[k]:
            s=1.
        if ids[j][0]==feet[k]:
            s=-1.
        if s!=0.:
            f=s*wp.spatial_top(forces[j])
            m=s*wp.spatial_bottom(forces[j])+wp.cross(points[j],f)
            for i in range(3):
                wp.atomic_add(out,worlds[j],k,i,f[i])
                wp.atomic_add(out,worlds[j],k,i+3,points[j][i]*f[2])
                wp.atomic_add(out,worlds[j],k,i+6,m[i])

class Sensor(Recorder):
    def __init__(self,sim):
        import torch
        super().__init__(sim)
        self.sample.clear()
        self.torque=wp.to_torch(sim.data.actuator_force)
        self.sample={k:torch.empty((STEPS*10,N,n),device='cuda') for k,n in
                     [('qpos',19),('qvel',18),('torque',12)]}
        self.warn=torch.empty(STEPS*10,N,dtype=torch.int32,device='cuda')
        self.w=wp.zeros((N,4,9),dtype=float)
        self.ww=wp.to_torch(self.w)
        self.sample['wrench']=torch.empty((STEPS*10,N,4,9),device='cuda')
        self.check_fz=torch.empty((STEPS*10,N,4),device='cuda')

    def capture_launch(self,graph):
        s,i=self.sim,self.count
        if graph is not s.graph or i>=10*STEPS:
            raise ValueError('sensor clock mismatch')
        wp.capture_launch(graph)
        self.sample['qpos'][i].copy_(s.q)
        self.sample['qvel'][i].copy_(s.v)
        self.sample['torque'][i].copy_(self.torque)
        self.warn[i].copy_(s.warning)
        self.f.zero_()
        self.w.zero_()
        d=s.data
        self.support.contact_force(s.model,d,self.ids,True,self.six)
        wp.launch(self.contact_sum,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,
            d.nacon,self.feet,self.six,self.f])
        self.check_fz[i].copy_(self.ft)
        wp.launch(pressure,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.contact.pos,
            d.nacon,self.feet,self.six,self.w])
        self.sample['wrench'][i].copy_(self.ww)
        self.count+=1
