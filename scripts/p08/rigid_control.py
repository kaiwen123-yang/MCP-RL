"""P08 exploratory, bounded state-feedback probes. No optimizer, rewards or look-ahead.
All successful and failing worlds receive the very same controls. Contact and
linear velocity are privileged diagnostic inputs, excluded from the PPO actor.
"""
import numpy as np

N, PARENTS, STEPS = 384, 64, 800
REFERENCE = 'ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
PANELS = ('now', 'straight', 'lag30')
TIMES = (('A',20),('A',40),('A',60),('B',0),('B',5))
ARMS = dict(A=['original','knees','swing','track','knees_swing','replica'],
            B=['original','abduction','early','balance','damp','replica'])

def design(block):
    if not 0 <= block < 90:
        raise ValueError('P08 rigid block range')
    family, offset = TIMES[block % 5]
    return dict(block=block, family=family, offset_ms=20*offset,
        panel=PANELS[block//30], seed=7911+(block//5)%6,
        origin='release' if family=='A' else 'stop', arms=ARMS[family],
        parents=64, positions=320, replicas=64, horizon_s=12, followup_s=4)

def configure(plan, M):
    lo = 320 if plan['family']=='A' else 64
    world = np.tile(np.arange(lo,lo+64),6)
    data = dict(world=world)
    for k in ('stop','restart','vy0','phases','yaw0'):
        data[k] = M[k][world]
    for k in ('request','omega','cue','down_N','bias'):
        x = M[k][:,world]
        data[k] = np.concatenate((x,np.repeat(x[-1:],200,axis=0)))
    data['fork'] = data['restart' if lo==320 else 'stop'] + plan['offset_ms']//20
    if not (np.all(data['yaw0']==0) and np.all(data['restart']-data['stop']==(100 if lo==320 else 20))
            and np.all(data['request'][599]>0) and not data['omega'][599:].any()
            and not data['cue'][599:].any()):
        raise ValueError('command schedule changed')
    return data

def rotation_x(q):
    w,x,y,z = q[:,3:7].unbind(1)
    return (2*(w*z+x*y)).atan2(1-2*(y*y+z*z))

def correct(family, actor, inputs, raw, sim, thigh_ref, fz, age, active, arms):
    """Delta in physical radians, then bounded normalized action. Actor memory
    carries its own unmodified request, as in E11 actuator interventions.
    """
    import torch
    delta = torch.zeros_like(raw)
    nominal = sim.neutral+sim.scale*raw
    load = fz >= 14.917486248
    if family == 'A':
        # Local finite differences around the current live measurement, along
        # the front-thigh displacement since one nominal period (20+5/6 ticks).
        dx = torch.zeros_like(inputs)
        dx[:,[1,4]] = (inputs[:,[1,4]]-thigh_ref).clamp(-.12,.12)
        slope = (actor(inputs+.1*dx).tanh()-actor(inputs-.1*dx).tanh())*5
        use = ((arms==1)|(arms==4))[:,None]
        d = (-.5*slope[:,[2,5]]*sim.scale[[2,5]]).clamp(-.025,.025)
        delta[:,[2,5]] = use*d
        # First-order sagittal projection: dx/db = dz relative to the thigh
        # pivot. Three consecutive low endpoints (provided by caller).
        use = ((arms==2)|(arms==4))[:,None] & (fz[:,:2]<1.)
        b = nominal[:,[1,4]]
        bc = b+nominal[:,[2,5]]+delta[:,[2,5]]
        dx_db = -.213*(b.cos()+bc.cos())+.002*bc.sin()
        delta[:,[1,4]] = torch.where(use & (dx_db<-.12),
                                      (.008/dx_db.clamp(max=-.12)).clamp(min=-.03),0.)
        # Extra position tracking only on loaded front joints. No torque override.
        demand = nominal-sim.q[:,7:]
        sel = [1,2,4,5]
        delta[:,sel] += ((arms==3)[:,None] & load[:,[0,0,1,1]])*(.10*demand[:,sel]).clamp(-.018,.018)
    else:
        heading = rotation_x(sim.q)
        c,s = heading.cos(),heading.sin()
        vx = c*sim.v[:,0]+s*sim.v[:,1]
        vy = -s*sim.v[:,0]+c*sim.v[:,1]
        mid = (age>=5)&(age<10)
        # Bring a stance foot in the direction of drift to oppose body motion.
        delta[:,::3] = ((mid & (arms==1))[:,None]&load)*(.12*vy[:,None]).clamp(-.015,.015)
        # B2 ends exactly at +100ms. With a later snapshot this is a no-op.
        early = (((age>=0)&(age<5)&(arms==2))[:,None]&load)
        delta[:,1::3] = early*(-.10*vx[:,None]).clamp(-.018,.018)
        delta[:,2::3] = early*(.04*vx[:,None]).clamp(-.008,.008)
        # Reduce instantaneous LR load imbalance, without commanding a flight foot.
        sign_y = raw.new_tensor([1.,-1.,1.,-1.])
        sign_x = raw.new_tensor([1.,1.,-1.,-1.])
        diff = (fz*sign_y).sum(1)/fz.sum(1).clamp(min=40.)
        bal = -diff[:,None]*sign_y*.015
        # Positive knee increment lengthens the leg. Help the descending side.
        roll,pitch = inputs[:,24:26].unbind(1)
        damp = .028*(-roll[:,None]*sign_y+pitch[:,None]*sign_x)
        change = ((mid & (arms==3))[:,None]*bal+
                  ((age>=0)&(age<10)&(arms==4))[:,None]*damp.clamp(-.018,.018))*load
        delta[:,2::3] += change
        delta[:,1::3] -= .5*change
    mask = active[:,None] & (delta!=0)
    return torch.where(mask,(raw+delta/sim.scale).clamp(-1.,1.),raw)

