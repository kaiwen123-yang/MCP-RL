"""Instrumented hard-particle gather specialized to the L1I compensated affine remap.

The mass, wall, stress update, transfer, surface and DP projection kernels are
imported unchanged. The second geometry uses binary64 for sphere geometry only.
"""
import math
import time
import numpy as np
import warp as wp
from p02x import mpm
from p02x.mpm import shape
from .ab import MPM, sha, ROOT

wp.set_module_options({"enable_backward": False})
STRIDE = 2048


@wp.kernel
def gather(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
           C: wp.array(dtype=wp.mat33), grid: wp.array(dtype=wp.vec3),
           dx: float, dt: float, nx: int, nz: int, status: wp.array(dtype=int),
           vmax: wp.array(dtype=float), step: int, sphere: wp.vec3,
           exclusion: float, particle_mass: float, reaction: wp.array(dtype=float),
           dv_grid: wp.array(dtype=wp.vec3), blend: float, residual_x: wp.array(dtype=wp.vec3),
           F: wp.array(dtype=wp.mat33), centre64: wp.vec3d, r64: wp.float64, high: int,
           previous: wp.array(dtype=int), counts: wp.array2d(dtype=int),
           diag: wp.array2d(dtype=float), snapshots: wp.array(dtype=wp.vec4),
           stride: int, bulk: float):
    p = wp.tid()
    if status[0] != 0:
        return
    pos = x[p]/dx
    base = wp.vec3i(pos-wp.vec3(0.5))
    r = pos-wp.vec3(base)
    wx = shape(r[0])
    wy = shape(r[1])
    wz = shape(r[2])
    vel = wp.vec3(0.0)
    B = wp.mat33(0.0)
    increment = wp.vec3(0.0)
    dB = wp.mat33(0.0)
    for q in range(27):
        i = q%3
        j = (q//3)%3
        k = q//9
        a = base+wp.vec3i(i,j,k)
        idx = (a[2]*nx+a[1])*nx+a[0]
        wv = wx[i]*wy[j]*wz[k]*grid[idx]
        vel = vel+wv
        increment = increment + wx[i]*wy[j]*wz[k]*dv_grid[idx]
        arm=wp.vec3(float(i),float(j),float(k))-r
        B = B+wp.outer(wv,arm)
        dB = dB+wp.outer(wx[i]*wy[j]*wz[k]*dv_grid[idx],arm)
    vel = vel+blend*(v[p]+increment-vel)
    moved = dt*vel-residual_x[p]
    pos_next = x[p]+moved
    dr = wp.vec3(0.0)
    active = int(0)
    if high != 0:
        radial64 = (wp.vec3d(x[p])-centre64)+wp.vec3d(moved)
        d64 = wp.length(radial64)
        if d64 < r64:
            if d64 <= wp.float64(0.0):
                wp.atomic_max(status,0,3)
                return
            dr = wp.vec3((r64-d64)*(radial64/d64))
            active = 1
    else:
        radial = (x[p]-sphere)+moved
        distance = wp.length(radial)
        if distance < exclusion:
            if distance <= 0.0:
                wp.atomic_max(status,0,3)
                return
            dr = (exclusion-distance)*(radial/distance)
            active = 1
    if active != 0:
        dv = dr/dt
        pre = vel
        vel = vel+dv
        moved = moved+dr
        pos_next = x[p]+moved
        fz = -particle_mass*dv[2]/dt
        wp.atomic_add(reaction,step,fz)
        # 0 = first, 1 = consecutive, 2 = re-activation. Previous stores step+1.
        group = int(0)
        if previous[p] != 0:
            group = int(2)
            if previous[p] == step:
                group = int(1)
        previous[p] = step+1
        wp.atomic_add(counts,step,group,1)
        slot = wp.atomic_add(counts,step,3,1)
        wp.atomic_add(diag,step,group,fz)
        wp.atomic_add(diag,step,3,-particle_mass*(vel[2]-pre[2]))
        wp.atomic_add(diag,step,4,0.5*particle_mass*(wp.dot(vel,vel)-wp.dot(pre,pre)))
        wp.atomic_max(diag,step,5,wp.length(dr))
        wp.atomic_max(diag,step,6,fz)
        # Compression-positive elastic Kirchhoff pressure from the current F.
        pressure = -bulk*wp.log(wp.determinant(F[p]))
        wp.atomic_add(diag,step,7,pressure)
        wp.atomic_add(diag,step,8,wp.length(dv)*particle_mass)
        if slot < stride:
            snapshots[step*stride+slot] = wp.vec4(float(p),fz,pressure,pre[2])
    cell = pos_next/dx
    if not wp.isfinite(cell) or wp.min(cell)<1.0 or cell[0]>=float(nx-2) or cell[1]>=float(nx-2) or cell[2]>=float(nz-2):
        wp.atomic_max(status,0,2)
        return
    wp.atomic_max(vmax,step,wp.length(vel))
    v[p] = vel
    update = B*(4.0/dx)
    C[p] = update+blend*(C[p]+dB*(4.0/dx)-update)
    residual_x[p]=(pos_next-x[p])-moved
    x[p] = pos_next


def init():
    if sha(ROOT/"scripts/p02x/mpm.py") != MPM or wp.__version__ != "1.20.0":
        raise ValueError("L1I source or Warp version changed")
    wp.init()
    return wp.get_device("cuda:0")


def selfcheck():
    """Original and specialized gather on the same tiny active set, no bed run."""
    dev = init()
    nx, dx, dt = 20, .002, 2.e-5
    centre = (.015,.015,.030)
    points = np.array([[.015,.015,z] for z in (.007499,.007501,.007507,.007511)],np.float32)
    n = len(points)
    def zeros(length, dtype=float):
        return wp.zeros(length,dtype=dtype,device=dev)
    out = []
    for mode in (-1,0,1):
        x = wp.array(points,dtype=wp.vec3,device=dev)
        v = zeros(n,wp.vec3)
        grid = zeros(nx**3,wp.vec3)
        status = zeros(1,int)
        f = zeros(1)
        rx = zeros(n,wp.vec3)
        args = [x,v,zeros(n,wp.mat33),grid,dx,dt,nx,nx,status,zeros(1),0,
                wp.vec3(*centre),.0225,2.2e-6,f,grid,.863]
        if mode < 0:
            wp.launch(mpm.gather, dim=n, inputs=args+[wp.vec3(*centre),0.,zeros(1),.863,1,rx],device=dev)
        else:
            F = wp.array(np.repeat(np.eye(3,dtype=np.float32)[None],n,0),dtype=wp.mat33,device=dev)
            wp.launch(gather, dim=n, inputs=args+[rx,F,wp.vec3d(*centre),wp.float64(.0225),mode,
                zeros(n,int),zeros((1,4),int),zeros((1,9)),zeros(n,wp.vec4),n,294750.],device=dev)
        if status.numpy()[0]:
            raise ArithmeticError("tiny gather state")
        out.append((x.numpy(),v.numpy(),float(f.numpy()[0])))
    if (not np.allclose(out[0][0],out[1][0],atol=1e-9,rtol=0) or
            not np.allclose(out[0][1],out[1][1],atol=1e-7,rtol=0) or
            abs(out[0][2]-out[1][2])>1e-6 or not all(0<t[2]<1. for t in out)):
        raise ArithmeticError("baseline gather changed")
    ref = np.maximum(points[:,2].astype(float)-.0075,0.).sum()*2.2e-6/dt**2
    if abs(ref-out[2][2])>1e-6:
        raise ArithmeticError("double geometry")
    return dict(ok=True,valid=1,force_N=[a[2] for a in out],analytic_binary64_N=float(ref))


def measure(factor, shift, high, ping):
    dev = init()
    start = time.monotonic()
    dx, D, dt = .002,.044,2.e-5/factor
    w,h,p = 132,44,2
    nx,nz = w+7,h+7+22
    n,nodes = (w*p)**2*h*p,nx*nx*nz
    rho,E,nu = 2200.,353700.,.3
    mu,lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
    cp = math.sqrt((lam+2*mu)/rho)
    alpha = math.sqrt(2./3.)*2*math.sin(math.radians(30))/(3.-math.sin(math.radians(30)))
    blend,rate = math.exp(-dt*cp/dx), 3*math.log(10.)*cp/(2*D)
    vol = (dx/p)**3
    radius = D/2
    exclusion = radius+dx/(2*p)
    origin,surface = (3.+.5*w+shift)*dx,(3.+h)*dx
    per,wait = round(.08/dt),round(.04/dt)
    pulse = .008-.5*.016*(1.-np.cos(2.*math.pi*np.arange(per)/per))
    path = np.r_[np.full(wait,.008),pulse,np.full(wait,.008),pulse,.008]
    steps = len(path)-1
    span = 2*math.ceil(radius/dx)+5
    def zeros(size, dtype=float):
        return wp.zeros(size,dtype=dtype,device=dev)
    def launch(kernel,size,*args):
        wp.launch(kernel, dim=size, inputs=list(args),device=dev)
    x,v,rx = [zeros(n,wp.vec3) for _ in range(3)]
    F,C,rF = [zeros(n,wp.mat33) for _ in range(3)]
    mass,grid,prior = zeros(nodes),zeros(nodes,wp.vec3),zeros(nodes,wp.vec3)
    fz,bottom,vmax,torque,area = [zeros(steps) for _ in range(5)]
    status,height = zeros(1,int),zeros(nx*nx)
    hist = wp.full(steps,value=-1.,dtype=float,device=dev)
    loss = zeros(steps,wp.vec3)
    prev,counts,diag = zeros(n,int),zeros((steps,4),int),zeros((steps,9))
    snaps = wp.empty(steps*STRIDE,dtype=wp.vec4,device=dev)
    ex = np.array([[.07,.01,-.02],[-.01]*3,[.13,-.09,-.1]],np.float32)
    e = wp.array(ex,dtype=wp.vec3,device=dev)
    q = zeros(len(ex),wp.vec3)
    launch(mpm.projection_test,len(ex),e,q,alpha,mu,lam)
    check = q.numpy()
    tr = check[2].sum()
    shear = np.linalg.norm(check[2]-tr/3.)
    if (not np.allclose(check[:2],[[0.,0.,0.],[-.01]*3],atol=1e-7)
            or abs(tr-ex[2].sum())>1e-6 or abs(shear+alpha*(3*lam+2*mu)*tr/(2*mu))>1e-6):
        raise ValueError("DP projection regression")
    launch(mpm.particles,n,x,F,w*p,p,dx)
    launch(mpm.equilibrium,n,x,F,surface,rho,3.*lam+2.*mu)
    for i in range(steps):
        mass.zero_()
        grid.zero_()
        prior.zero_()
        launch(mpm.scatter,n,x,v,F,C,mass,grid,status,dx,dt,nx,rho,vol,alpha,mu,lam,prior,blend,1,rF)
        height.zero_()
        launch(mpm.supported_surface,n,x,height,dx,nx,.5*dx/p)
        launch(mpm.surface_offset,span*span,height,hist,i,nx,surface,origin,dx,radius,span)
        c = wp.vec3(origin,origin,surface+float(path[i])+radius)
        vz = float((path[i+1]-path[i])/dt)
        launch(mpm.collide,nodes,mass,grid,fz,bottom,dx,dt,nx,w,c,vz,radius,i,height,
               -1,0.,0.,0.,torque,area,0.,prior,blend,loss,D,rate,1)
        end = (origin,origin,surface+float(path[i+1])+radius)
        launch(gather,n,x,v,C,grid,dx,dt,nx,nz,status,vmax,i,wp.vec3(*end),exclusion,
               rho*vol,fz,prior,blend,rx,F,wp.vec3d(*end),wp.float64(exclusion),int(high),prev,
               counts,diag,snaps,STRIDE,lam+2*mu/3.)
        if (i+1)%100==0 or i+1==steps:
            flag = int(status.numpy()[0])
            if flag:
                raise ArithmeticError(f"particle status {flag}, observed at tick {i+1}")
            if (i+1)%1000==0 or i+1==steps:
                ping(i+1,steps,time.monotonic()-start)
    wp.synchronize_device(dev)
    force = fz.numpy().astype(float)
    b = bottom.numpy().astype(float)
    layer = loss.numpy().astype(float)
    vel = vmax.numpy().astype(float)
    ct = counts.numpy()
    diagnostics = diag.numpy().astype(float)
    surface_m = hist.numpy().astype(float)
    m0 = n*vol*rho
    momentum = float(v.numpy()[:,2].sum(dtype=float)*rho*vol)
    balance = abs(momentum+m0*9.81*steps*dt-(b-force).sum()*dt-layer[:,0].sum())/(m0*9.81*steps*dt)
    m_err = abs(mass.numpy().sum(dtype=float)/m0-1.)
    cfl = (cp+float(vel.max()))*dt/dx
    if not all(np.isfinite(a).all() for a in (force,b,layer,vel,diagnostics,surface_m)):
        raise ArithmeticError("non-finite diagnostic")
    if not (balance<5.e-4 and m_err<1.e-5 and cfl<.35):
        raise ArithmeticError(f"momentum/mass/CFL {balance}/{m_err}/{cfl}")
    trace = dict(fz_N=force,bottom_N=b,layer=layer,vmax_m_s=vel,surface_m=surface_m,
                 counts=ct,diag=diagnostics,tool_z_m=path,dt_s=np.array(dt))
    slab = zeros(STRIDE,wp.vec4)
    for j,s in enumerate((wait,2*wait+per)):
        ids = np.flatnonzero(force[s:s+per]>1e-5)
        if not len(ids):
            continue
        for key,tick in (("first",s+int(ids[0])),("peak",s+int(np.argmax(force[s:s+per])))):
            wp.copy(slab,snaps,src_offset=tick*STRIDE,count=STRIDE)
            trace[f"{key}_{j}"] = slab.numpy()[:min(int(ct[tick,3]),STRIDE)].copy()
    return trace,dict(substeps=steps,dt_s=dt,cfl=cfl,mass_rel_error=float(m_err),
        gravity_impulse_rel_error=float(balance),net_final_vertical_momentum_Ns=momentum,
        dp_projection_checks=3,points=n,nodes=nodes,max_snapshot_rows=STRIDE,
        elapsed_s=time.monotonic()-start)
