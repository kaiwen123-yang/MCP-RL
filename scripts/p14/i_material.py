"""Four normal laws and a dissipative friction disk, in SI units. Simulation coupons only."""
from .common import *
import math
from math import exp,cos,sin,hypot,isfinite
import numpy as np

MEDIA=('rigid','elastic','yield','break')
MU=(.8,.4,.2,.1)
HIST=('ramp','hold','reload')
SCALE=(.91,.97,1.03,1.09)
class Patch:
    def __init__(self,medium,mu,repeat=0):
        self.medium=medium; self.mu=mu
        f=SCALE[repeat]
        self.k=(5e5,8e4,1.2e5,1.6e5)[MEDIA.index(medium)]*f
        self.limit=(46. if medium=='yield' else 55.)*f
        self.floor=0.;self.failed=False;self.offset=0.
        self.kt=1.6e4*f;self.x=0.;self.y=0.
        self.max_ratio=0.
    def stored(self,depth):
        return .5*(self.kt*(self.x**2+self.y**2)+self.k*max(0.,depth-self.floor)**2)
    def force(self,depth,vn,vx,vy,dt):
        d=depth-self.floor
        if d<=0:
            self.x=self.y=0.
            return 0.,0.,0.
        z=self.k*d
        if self.medium=='yield' and z>self.limit:
            plastic=(z-self.limit)/self.k*(1.-exp(-dt/.0018))
            self.floor+=plastic;z-=self.k*plastic
        if self.medium=='break' and not self.failed and z>self.limit:
            self.failed=True
            self.floor+=.032
            self.x=self.y=0.
            return 0.,0.,0.
        # Approach damping only, followed by conservative unloading.
        n=z+max(0.,vn)*(.06*self.k**.5)
        self.x+=vx*dt;self.y+=vy*dt
        trial=self.kt*hypot(self.x,self.y)
        if trial>self.mu*n:
            s=self.mu*n/trial
            self.x*=s;self.y*=s
        fx=-self.kt*self.x;fy=-self.kt*self.y
        self.max_ratio=max(self.max_ratio,hypot(fx,fy)/n if n else 0.)
        return fx,fy,n

def coupon(kind,mu,profile,axis,rep,dt):
    p=Patch(kind,mu,rep)
    path=[];work=0.;prior=0.;last=0.
    # Displacement-controlled instrument. Matched normal trajectory across friction levels.
    duration=.240
    for j in range(1,round(duration/dt)+1):
        t=j*dt
        if profile=='ramp':a=min(t/.14,1.,max(0.,(.22-t)/.05))
        elif profile=='hold':a=min(t/.035,1.,max(0.,(.22-t)/.05))
        else:a=max(0.,min(t/.035,1.,(.091-t)/.031),min((t-.094)/.032,1.,(.22-t)/.05))
        depth=.0012*a
        v=.088*sin(min(1.,max(0.,(t-.035)/.155))*math.pi)
        vx,vy=(v,0.) if axis==0 else (0.,v)
        vn=(depth-prior)/dt
        fx,fy,fz=p.force(depth,vn,vx,vy,dt)
        work+=(fz*vn-fx*vx-fy*vy)*dt
        path.append([t,depth,vn,vx,vy,fx,fy,fz,p.floor,p.x,p.y,work,p.stored(depth),float(p.failed)])
        prior=depth
    z=np.asarray(path)
    r=(z[:,0]>.03)&(z[:,0]<=.10)
    return z,dict(peak_N=float(z[:,7].max()),impulse_Ns=float(z[r,7].sum()*dt),
              shear_Ns=float(np.linalg.norm(z[:,5:7],axis=1).sum()*dt),
              permanent_m=p.floor,collapse=p.failed,ratio=p.max_ratio,net_J=float(work),
              min_balance_J=float((z[:,11]-z[:,12]).min()),finite=bool(np.isfinite(z).all()))

def run(out,index):
    kind,mu=MEDIA[index//4],MU[index%4]
    samples=[];histories=[]
    for hist in HIST:
        for axis in range(2):
            for rep in range(4):
                a=(kind,mu,hist,axis,rep)
                z,r=coupon(*a,.0002)
                _,fine=coupon(*a,.0001)
                err=abs(r['impulse_Ns']-fine['impulse_Ns'])/max(.1,fine['impulse_Ns'])
                ok=all(x['finite'] and x['ratio']<=mu+1.e-8 and x['min_balance_J']>=-1.e-7 for x in (r,fine))
                samples.append(dict(kind=kind,mu=mu,profile=hist,axis=axis,rep=rep,primary=r,
                                    refinement=fine,impulse_rel_error=err,ok=bool(ok and err<=.05)))
                histories.append(z)
    np.savez_compressed(out/'contact.npz',rows=np.array(histories),
        columns='t depth vn vx vy fx fy fz permanent xt yt work stored collapse')
    put(out/'fixture.json',samples)
    return dict(status='measured',fixtures=len(samples),valid=sum(a['ok'] for a in samples),
                physics_dt=.0002,refinement_dt=.0001,fixture_sha=sha(out/'fixture.json'),physical=0)

def assess(batches):
    samples=sum(batches,[])
    by={(a['kind'],a['mu'],a['profile'],a['axis'],a['rep']):a['primary']for a in samples}
    def readout(k,m,h,i,j):return by[k,m,h,i,j]
    test=[];ratios=[]
    for h in HIST:
        for i in range(2):
            for j in range(4):
                ref=readout('elastic',.8,h,i,j)
                ice=readout('elastic',.1,h,i,j)
                soft=readout('yield',.8,h,i,j)
                lost=readout('break',.8,h,i,j)
                test.append(ice['shear_Ns']<ref['shear_Ns']and abs(ice['impulse_Ns']-ref['impulse_Ns'])<1e-8
                       and soft['permanent_m']>.0002 and lost['collapse']and not ref['collapse'])
                ratios.append(soft['impulse_Ns']/ref['impulse_Ns'])
    valid=sum(x['ok']for x in samples)
    return dict(valid=valid,units=len(by),physical=0,orthogonal=sum(test),ratio=float(np.median(ratios)),
                passed=valid==len(by)==384 and all(test))
