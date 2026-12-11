"""L1 uncalibrated explicit MLS-MPM indentation with cohesionless Drucker-Prager return.
SI units; positive z up. Use warp-lang==1.20.0. CPU and CUDA share the same kernels.
This is a numerical sensitivity probe, not a calibrated soil or a training environment.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.set_module_options({"enable_backward": False})


@wp.func
def shape(x: float):
    return wp.vec3(0.5*(1.5-x)*(1.5-x), 0.75-(x-1.0)*(x-1.0), 0.5*(x-0.5)*(x-0.5))


@wp.func
def project(e: wp.vec3, alpha: float, mu: float, lam: float):
    # Non-associative, zero dilatancy. Apex when volumetric log strain is tensile.
    tr = e[0]+e[1]+e[2]
    if tr >= 0.0:
        return wp.vec3(0.0)
    mean = wp.vec3(tr/3.0)
    dev = e-mean
    mag = wp.length(dev)
    limit = -alpha*(3.0*lam+2.0*mu)*tr/(2.0*mu)
    if mag > limit:
        return mean + dev*(limit/mag)
    return e


@wp.kernel
def projection_test(e: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3),
                    alpha: float, mu: float, lam: float):
    p = wp.tid()
    q[p] = project(e[p], alpha, mu, lam)


@wp.kernel
def particles(x: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
              width: int, resolution: int, dx: float):
    p = wp.tid()
    i = p % width
    j = (p//width) % width
    k = p//(width*width)
    x[p] = wp.vec3(3.0*dx) + (wp.vec3(float(i),float(j),float(k))+wp.vec3(0.5))*(dx/float(resolution))
    F[p] = wp.identity(n=3,dtype=float)


@wp.kernel
def equilibrium(x: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
                surface: float, density: float, bulk3: float):
    # sigma = -rho*g*depth*I for the frictionless, confined display bed.
    # Invert the same logarithmic elastic stress. Do not touch velocities after loading.
    i=wp.tid()
    p=density*9.81*wp.max(surface-x[i][2],0.0)
    F[i]=wp.identity(n=3,dtype=float)*wp.exp(-p/bulk3)


@wp.kernel
def supported_surface(x:wp.array(dtype=wp.vec3),height:wp.array(dtype=float),
                      dx:float,nx:int,half:float):
    i=wp.tid()
    pos=x[i]/dx
    a=int(wp.floor(pos[0]))
    b=int(wp.floor(pos[1]))
    for k in range(4):
        wp.atomic_max(height,(b+k//2)*nx+a+k%2,x[i][2]+half)


@wp.kernel
def surface_offset(h:wp.array(dtype=float),s:wp.array(dtype=float),idx:int,
                   nx:int,ref:float,x0:float,dx:float,r:float,span:int):
    i=wp.tid()
    a=int(x0/dx)+i%span-span//2
    b=int(x0/dx)+i//span-span//2
    x=float(a)*dx-x0
    y=float(b)*dx-x0
    r2=x*x+y*y
    z=h[b*nx+a]
    if r2<r*r and z>0.0:
        wp.atomic_max(s,idx,z-ref-(r-wp.sqrt(r*r-r2)))


@wp.kernel
def scatter(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
            F: wp.array(dtype=wp.mat33), C: wp.array(dtype=wp.mat33),
            mass: wp.array(dtype=float), grid: wp.array(dtype=wp.vec3),
            status: wp.array(dtype=int), dx: float, dt: float, nx: int,
            density: float, volume: float, alpha: float, mu: float, lam: float,
            prior: wp.array(dtype=wp.vec3), blend: float, compensated: int,
            residual_F: wp.array(dtype=wp.mat33)):
    p = wp.tid()
    if status[0] != 0:
        return
    trial = (wp.identity(n=3,dtype=float)+dt*C[p])*F[p]
    old_F=F[p]
    increment=dt*(C[p]*old_F)
    if compensated!=0:
        trial=old_F+(increment-residual_F[p])
    U, sigma, V = wp.svd3(trial)
    if (not wp.isfinite(sigma)) or wp.min(sigma)<0.001 or wp.determinant(trial)<=0.0:
        wp.atomic_max(status,0,1)
        return
    strain = project(wp.vec3(wp.log(sigma[0]),wp.log(sigma[1]),wp.log(sigma[2])),alpha,mu,lam)
    sv = wp.vec3(wp.exp(strain[0]),wp.exp(strain[1]),wp.exp(strain[2]))
    F[p] = U*wp.diag(sv)*wp.transpose(V)
    if compensated!=0:
        # Reconstruct only the plastic change, so a purely elastic SVD
        # round trip cannot introduce a new strain each integration step.
        elastic=wp.vec3(wp.log(sigma[0]),wp.log(sigma[1]),wp.log(sigma[2]))
        if wp.length(strain-elastic)>0.0:
            increment=increment+U*wp.diag(sv-sigma)*wp.transpose(V)
        y=increment-residual_F[p]
        new_F=old_F+y
        residual_F[p]=(new_F-old_F)-y
        F[p]=new_F
    tau = 2.0*mu*strain + wp.vec3(lam*(strain[0]+strain[1]+strain[2]))
    kirchhoff = U*wp.diag(tau)*wp.transpose(U)
    m = volume*density
    affine = m*C[p] - (4.0*volume*dt/(dx*dx))*kirchhoff
    pos = x[p]/dx
    base = wp.vec3i(pos-wp.vec3(0.5))
    r = pos-wp.vec3(base)
    wx = shape(r[0])
    wy = shape(r[1])
    wz = shape(r[2])
    for q in range(27):
        i = q%3
        j = (q//3)%3
        k = q//9
        a = base+wp.vec3i(i,j,k)
        index = (a[2]*nx+a[1])*nx+a[0]
        weight = wx[i]*wy[j]*wz[k]
        rel = (wp.vec3(float(i),float(j),float(k))-r)*dx
        wp.atomic_add(mass,index,m*weight)
        wp.atomic_add(grid,index,weight*(m*v[p]+affine*rel))
        if blend>0.0:
            wp.atomic_add(prior,index,weight*m*(v[p]+C[p]*rel))


@wp.kernel
def free_surface(x: wp.array(dtype=wp.vec3), height: wp.array(dtype=float), dx: float,
                 nx: int, half: float):
    p=wp.tid()
    i=wp.vec3i(x[p]/dx+wp.vec3(0.5))
    wp.atomic_max(height,i[1]*nx+i[0],x[p][2]+half)

@wp.kernel
def collide(mass: wp.array(dtype=float), grid: wp.array(dtype=wp.vec3),
            force: wp.array(dtype=float), bottom: wp.array(dtype=float),
            dx: float, dt: float, nx: int, width: int, center: wp.vec3, vz: float,
            radius: float, step: int, envelope: wp.array(dtype=float), tool: int,
            inner: float, omega: float, friction: float, torque: wp.array(dtype=float),
            area: wp.array(dtype=float), vx: float,
            prior: wp.array(dtype=wp.vec3), blend: float,
            loss: wp.array(dtype=wp.vec3), thickness: float, rate: float, side_only: int):
    a = wp.tid()
    m = mass[a]
    if m<=0.0:
        return
    u = grid[a]/m - wp.vec3(0.0,0.0,9.81*dt)
    i = a%nx
    j = (a//nx)%nx
    k = a//(nx*nx)
    # Frictionless sphere. Reaction is the opposite of the contact impulse only.
    dist = wp.vec3(float(i),float(j),float(k))*dx-center
    # Extrapolated mass in a basis tail is assigned the local material
    # surface position, so crossing a grid plane cannot drop a loaded column.
    dist[2] = wp.min(dist[2],envelope[j*nx+i]-center[2])
    d = wp.length(dist)
    # A grid basis can reach above every actual material point in its column.
    # Contact requires a swept particle support as well as node proximity.
    gap = d-radius
    radial = wp.sqrt(dist[0]*dist[0]+dist[1]*dist[1])
    inside = (d<radius+dx and d>0.0)
    if tool>0:
        gap = -dist[2]-radius
        inside = radial<=radius and radial>=inner and gap<dx and dist[2]<0.0
    if tool>=0 and inside and envelope[j*nx+i]>0.0:
        n = dist/d
        if tool>0:
            n = wp.vec3(0.0,0.0,-1.0)
        rel = u-wp.vec3(vx-omega*dist[1],omega*dist[0],vz)
        delta = wp.dot(rel,n)
        cap = wp.max(gap,0.0)/dt
        if delta < -cap:
            correction = (-cap-delta)*n
            tangent = rel-delta*n
            correction -= wp.min(1.0, friction*(-cap-delta)/wp.max(1.e-10,wp.length(tangent)))*tangent
            wp.atomic_add(torque,step,-m*(dist[0]*correction[1]-dist[1]*correction[0])/dt)
            wp.atomic_add(area,step,dx*dx*wp.abs(n[2]))
            u = u+correction
            wp.atomic_add(force,step,-m*correction[2]/dt)
    if (i<=3 and u[0]<0.0) or (i>=width+3 and u[0]>0.0):
        u[0] = 0.0
    if (j<=3 and u[1]<0.0) or (j>=width+3 and u[1]>0.0):
        u[1] = 0.0
    if k<=3 and u[2]<0.0:
        wp.atomic_add(bottom,step,-m*u[2]/dt)
        u[2] = 0.0
    # A distinct exterior absorbing-layer experiment. No change to the
    # interior material, end walls, gravity, indenter or contact law.
    if rate>0.0:
        cells = wp.min(wp.min(i-3,width+3-i),wp.min(j-3,width+3-j))
        if side_only==0:
            cells = wp.min(cells,k-3)
        zeta = wp.clamp(1.0-float(cells)*dx/thickness,0.0,1.0)
        if zeta>0.0:
            old = u
            u = u*wp.exp(-rate*zeta*zeta*dt)
            wp.atomic_add(loss,step,wp.vec3(m*(u[2]-old[2]),
                0.5*m*(wp.dot(old,old)-wp.dot(u,u)),m*wp.length(u-old)))
    if blend>0.0:
        prior[a] = u-prior[a]/m
    grid[a] = u


@wp.kernel
def gather(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
           C: wp.array(dtype=wp.mat33), grid: wp.array(dtype=wp.vec3),
           dx: float, dt: float, nx: int, nz: int,
           status: wp.array(dtype=int), vmax: wp.array(dtype=float), step: int,
           sphere_next: wp.vec3, exclusion: float, particle_mass: float,
           reaction: wp.array(dtype=float), dv_grid: wp.array(dtype=wp.vec3), blend: float,
           mid_center: wp.vec3, spring: float, approach: wp.array(dtype=float), affine_blend: float,
           compensated: int, residual_x: wp.array(dtype=wp.vec3)):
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
        if blend>0.0:
            increment = increment + wx[i]*wy[j]*wz[k]*dv_grid[idx]
        arm=wp.vec3(float(i),float(j),float(k))-r
        B = B+wp.outer(wv,arm)
        if affine_blend>0.0:
            dB = dB+wp.outer(wx[i]*wy[j]*wz[k]*dv_grid[idx],arm)
    if blend>0.0:
        # Incremental velocity retains the unresolved particle motion.
        # The PIC residual decays in physical time, not per transfer count.
        vel = vel+blend*(v[p]+increment-vel)
    moved=dt*vel
    if compensated!=0:
        moved=moved-residual_x[p]
    pos_next = x[p]+moved
    # The optional particle law is the only probe reaction in this branch.
    # Project the unconstrained endpoint on the end-of-step exclusion sphere.
    # Apply the same increment to linear momentum and position. The affine
    # APIC field stays local to the particle. The wall impulse is independent.
    if spring>0.0:
        # Independent contact quadrature, k=M*h and m=rho*h^3. No fitted
        # parameter or reaction filter. Integrate the normal at mid-step.
        mid=0.5*(x[p]+pos_next)-mid_center
        rmid=wp.length(mid)
        if rmid<exclusion:
            if rmid<=0.0:
                wp.atomic_max(status,0,3)
                return
            penetration=(exclusion-rmid)/(1.0+0.25*dt*dt*spring)
            dv=(dt*spring*penetration)*(mid/rmid)
            vel=vel+dv
            pos_next=pos_next+0.5*dt*dv
            wp.atomic_add(reaction,step,-particle_mass*dv[2]/dt)
            wp.atomic_max(approach,step,penetration)
    elif exclusion>0.0:
        radial = pos_next-sphere_next
        if compensated!=0:
            radial=(x[p]-sphere_next)+moved
        distance = wp.length(radial)
        if distance<exclusion:
            if distance<=0.0:
                wp.atomic_max(status,0,3)
                return
            dr = (exclusion-distance)*(radial/distance)
            dv = dr/dt
            vel = vel+dv
            pos_next = pos_next+dr
            if compensated!=0:
                moved=moved+dr
                pos_next=x[p]+moved
            wp.atomic_add(reaction,step,-particle_mass*dv[2]/dt)
    cell = pos_next/dx
    if not wp.isfinite(cell) or wp.min(cell)<1.0 or cell[0]>=float(nx-2) or cell[1]>=float(nx-2) or cell[2]>=float(nz-2):
        wp.atomic_max(status,0,2)
        return
    wp.atomic_max(vmax,step,wp.length(vel))
    v[p] = vel
    update = B*(4.0/dx)
    if affine_blend>0.0:
        # Carry an increment of the affine moment with exactly the same
        # relaxation time as the translational velocity. F uses it next step.
        update = update+affine_blend*(C[p]+dB*(4.0/dx)-update)
    C[p] = update
    if compensated!=0:
        residual_x[p]=(pos_next-x[p])-moved
    x[p] = pos_next


def run(device='cpu', dx_mm=4, width_d=6, diameter_mm=44, phi_deg=30, ppc_axis=1, depth_d=2,
        shift=0., dt_scale=1., instrument=None,
        initial="virgin", coverage="nearest", datum="fixed", contact="grid",
        remap="apic", boundary="wall", integrator="standard"):
    compensated=int(integrator=="compensated")
    if compensated and (contact!="particle" or initial!="geostatic" or instrument):
        raise ValueError("compensated hard-particle cycle")
    if (remap!="apic" or boundary!="wall") and (contact=="grid" or initial!="geostatic" or instrument):
        raise ValueError("incremental panel uses the dry geostatic particle law")
    if contact not in ("grid","particle","cell_normal") or (contact!="grid" and (instrument or datum=="relative")):
        raise ValueError("particle contact is only registered for the fixed or unloaded smooth sphere")
    if instrument and datum!="fixed":raise ValueError("distinct metrology protocols")
    # Klár et al. SIGGRAPH 2016, Table 3, "Friction angle" example.
    if (dx_mm not in (1,2,4,8) or width_d not in (3,4,6,10,16) or phi_deg not in (20,25,30,35,40)
            or diameter_mm!=44 or ppc_axis not in (1,2) or depth_d not in (1,2,3,4,6,8)):
        raise ValueError("unsupported panel")
    start = time.monotonic()
    wp.init()
    dev = wp.get_device(device)
    if str(dev)!=device:
        raise RuntimeError("device substitution")
    rho, young, nu = 2200., 3.537e5, .3
    s = math.sin(math.radians(phi_deg))
    alpha = math.sqrt(2./3.) * 2*s/(3.-s)
    lam = young*nu/((1+nu)*(1-2*nu))
    mu = young/(2*(1+nu))
    cp = math.sqrt((lam+2.*mu)/rho)
    D, dx = diameter_mm*.001, dx_mm*.001
    w = round(width_d*D/dx)
    h = round(depth_d*D/dx)
    if abs(w*dx-width_d*D)>1.e-8 or abs(h*dx-depth_d*D)>1.e-8:
        raise ValueError('nonintegral domain')
    nx, nz = w+7,h+7+math.ceil(D/dx)
    n = (w*ppc_axis)**2*(h*ppc_axis)
    nodes = nx*nx*nz
    vol = (dx/ppc_axis)**3
    resident = n*96+nodes*16
    if resident>34*2**30:
        raise ValueError('array footprint exceeds the lane allowance')
    # Step duration scales with grid spacing. Duration of each stroke is physical time.
    dt = dx_mm * 1.e-5 * dt_scale
    # Remap relaxation time is one cell transit of the longitudinal wave.
    blend=math.exp(-dt*cp/dx) if remap in ("increment","affine_increment") else 0.
    affine_blend=blend if remap=="affine_increment" else 0.
    # For a normally incident longitudinal wave, integrate the quadratic
    # velocity sink over an out-and-back trip through a one-D buffer.
    rate=3.*math.log(10.)*cp/(2.*D) if boundary in ("layer","sides") else 0.
    if compensated:resident+=48*n
    if blend:resident+=12*nodes
    if resident>34*2**30:raise ValueError('increment field exceeds memory allowance')
    if dt*cp/dx>.15:
        raise ArithmeticError('elastic CFL')
    per = round(.08/dt)
    wait = round(.04/dt)
    gap = .008
    pen = .008
    z = np.r_[np.full(wait,gap), np.tile(gap-.5*(gap+pen)*(1.-np.cos(
              2.*math.pi*np.arange(per)/per)),1), np.full(wait,gap),
              gap-.5*(gap+pen)*(1.-np.cos(2.*math.pi*np.arange(per)/per)),gap]
    params=instrument or {}
    radius=params.get('radius',D/2)
    if instrument:
        z, lateral, angular = params['path'](dt)
    else:
        lateral = angular = np.zeros_like(z)
    steps = len(z)-1
    if not (len(z)==len(lateral)==len(angular)): raise ValueError('tool clocks')
    if datum=="blank":z[:]=gap+.022
    planned=z.copy()
    starts = [wait,wait*2+per]
    def zeros(count,dtp=float):
        return wp.zeros(count,dtype=dtp,device=dev)
    x,v = zeros(n,wp.vec3),zeros(n,wp.vec3)
    F,C = zeros(n,wp.mat33),zeros(n,wp.mat33)
    mass,grid = zeros(nodes),zeros(nodes,wp.vec3)
    fz,base,peak_v = zeros(steps),zeros(steps),zeros(steps)
    status = zeros(1,int)
    residual_F=zeros(n if compensated else 1,wp.mat33)
    residual_x=zeros(n if compensated else 1,wp.vec3)
    prior=zeros(nodes if blend else 1,wp.vec3)
    loss=zeros(steps,wp.vec3)
    height=zeros(nx*nx)
    torque,area=zeros(steps),zeros(steps)
    # Independent projection checks at the tensile apex, inside the cone and outside the cone.
    ex = np.array([[.07,.01,-.02],[-.01]*3,[.13,-.09,-.1]],np.float32)
    e = wp.array(ex,dtype=wp.vec3,device=dev)
    q = zeros(len(ex),wp.vec3)
    wp.launch(projection_test,dim=len(ex),inputs=[e,q,alpha,mu,lam],device=dev)
    check = q.numpy()
    tr = check[2].sum()
    shear = np.linalg.norm(check[2]-tr/3.)
    if (not np.allclose(check[:2],[[0.,0.,0.],[-.01]*3],atol=1e-7)
            or abs(tr-ex[2].sum())>1e-6 or abs(shear+alpha*(3*lam+2*mu)*tr/(2*mu))>1e-6):
        raise ValueError('DP projection regression')
    wp.launch(particles,dim=n,inputs=[x,F,w*ppc_axis,ppc_axis,dx],device=dev)
    origin = (3.+.5*w+shift)*dx
    surface = (3.+h)*dx
    if initial=="geostatic":
        wp.launch(equilibrium,dim=n,inputs=[x,F,surface,rho,3.*lam+2.*mu],device=dev)
    htrace=wp.full(steps,value=-1.,dtype=float,device=dev)
    span=2*math.ceil(radius/dx)+5
    tool=-1 if contact!="grid" else params.get('tool',0)
    exclusion=radius+dx/(2*ppc_axis) if contact!="grid" else 0.
    spring=(cp*ppc_axis/dx)**2 if contact=="cell_normal" else 0.
    approach=zeros(steps)
    measure_surface=supported_surface if coverage=="cell" else free_surface
    for i in range(steps):
        mass.zero_()
        grid.zero_()
        if blend:prior.zero_()
        wp.launch(scatter,dim=n,inputs=[x,v,F,C,mass,grid,status,dx,dt,nx,rho,vol,alpha,mu,lam,prior,blend,compensated,residual_F],device=dev)
        height.zero_()
        wp.launch(measure_surface,dim=n,inputs=[x,height,dx,nx,.5*dx/ppc_axis],device=dev)
        wp.launch(surface_offset,dim=span*span,inputs=[height,htrace,i,nx,surface,origin,dx,radius,span],device=dev)
        if datum=="relative" and i in starts:
            offset=float(htrace.numpy()[i])
            if not -.5*depth_d*D<offset<gap:raise ArithmeticError("surface not accessible")
            # Same clearance at both ends, same 80 ms duration, nominal 8 mm
            # intrusion relative to the observed local surface at stroke start.
            z[i:i+per]+=offset*.5*(1.-np.cos(2.*np.pi*np.arange(per)/per))
        c = wp.vec3(origin+float(lateral[i]),origin,surface+float(z[i])+radius)
        vz = (z[i+1]-z[i])/dt
        wp.launch(collide,dim=nodes,inputs=[mass,grid,fz,base,dx,dt,nx,w,c,float(vz),radius,i,height,
            tool,params.get('inner',0.),float(angular[i]),params.get('friction',0.),
            torque,area,float((lateral[i+1]-lateral[i])/dt),prior,blend,loss,D,rate,int(boundary=="sides")],device=dev)
        sphere_next=wp.vec3(origin,origin,surface+float(z[i+1])+radius)
        wp.launch(gather,dim=n,inputs=[x,v,C,grid,dx,dt,nx,nz,status,peak_v,i,
                  sphere_next,exclusion,rho*vol,fz,prior,blend,wp.vec3(origin,origin,surface+float((z[i]+z[i+1])*.5)+radius),spring,approach,affine_blend,compensated,residual_x],device=dev)
        if params.get('servo') and (i+1)%params['stride']==0:
            params['servo'](z,planned,i,dt,fz.numpy()[i+1-params['stride']:i+1])
        if i%100==99 or i==steps-1:
            if int(status.numpy()[0])!=0:
                raise ArithmeticError('invalid F or particle left active grid')
    wp.synchronize_device(dev)
    force = fz.numpy().astype(np.float64)
    bottom = base.numpy().astype(np.float64)
    mass_ref = n*vol*rho
    mass_err = abs(mass.numpy().sum(dtype=np.float64)/mass_ref-1.)
    momentum = v.numpy()[:,2].sum(dtype=np.float64)*rho*vol
    layer=loss.numpy().astype(np.float64)
    balance = abs(momentum+mass_ref*9.81*steps*dt-(bottom-force).sum()*dt-layer[:,0].sum())/(mass_ref*9.81*steps*dt)
    cfl = (cp+float(np.max(peak_v.numpy())))*dt/dx
    if (not np.all(np.isfinite(force)) or not balance<5.e-4 or not mass_err<1.e-5 or not cfl<.35):
        raise ArithmeticError(f'nonfinite or mass/vertical momentum/CFL residual: {mass_err}/{balance}/{cfl}')
    if instrument:
        return dict(fz=force,depth=-z[:-1],torque=torque.numpy(),projected_element_area=area.numpy(),
                    surface=height.numpy().reshape(nx,nx)-surface,dt=dt,substeps=steps,cfl=cfl,
                    mass_rel_error=mass_err,momentum_error=balance,settle_v=float(peak_v.numpy()[wait-1]))
    pulses = np.stack([force[s:s+per] for s in starts])
    if per%100!=0:
        raise ValueError('binned clock')
    curves = pulses.reshape(2,100,-1).mean(axis=2)
    no_load = [float(np.max(abs(force[s-wait:s]))) for s in starts]
    impulses = pulses.sum(axis=1)*dt
    peaks = curves.max(axis=1)
    h=htrace.numpy().astype(float)
    vhist=peak_v.numpy()
    trace=[]
    for idx in starts:
        during=slice(idx,idx+per)
        ti=np.flatnonzero(force[during]>1.e-5)
        tail=slice(idx-round(.004/dt),idx)
        trace.append(dict(surface_at_start_mm=float(h[idx]*1000),
            relative_intrusion_mm=float((h[idx]-min(z[during]))*1000),
            minimum_swept_gap_mm=float(np.min(z[during]-h[during])*1000),
            first_reaction_ms=float(ti[0]*dt*1000) if ti.size else None,
            last4ms_vmax_m_s=float(np.max(vhist[tail])),
            last4ms_surface_span_mm=float(np.ptp(h[tail])*1000),
            reaction_samples=int(ti.size)))
    return dict(ok=True,initial=initial,coverage=coverage,datum=datum,metrology=trace,contact=contact,
                remap=remap,boundary=boundary,integrator=integrator,increment_fraction=blend,affine_increment_fraction=affine_blend,buffer_rate_s_inv=rate,
                buffer_thickness_m=D if rate else 0.,buffer_vertical_impulse_Ns=float(layer[:,0].sum()),
                buffer_dissipated_J=float(layer[:,1].sum()),buffer_absolute_impulse_Ns=float(layer[:,2].sum()),
                wall_vertical_impulse_Ns=float(bottom.sum()*dt),tool_work_J=float(-np.dot(force,np.diff(z))),
                net_final_vertical_momentum_Ns=float(momentum),
                particle_support_radius_m=dx/(2*ppc_axis) if contact!='grid' else None,
                normal_stiffness_N_per_m=float(spring*rho*vol),normal_closure_mm=float(1000*approach.numpy().max()),
                contact_scope='finite contact quadrature, not hard-sphere M1' if spring else 'unilateral projection',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                schema='p02x-dp-probe-v1',scope='uncalibrated numerical test, smooth sphere, rigid frictionless walls',
                device=str(dev),warp_version=wp.__version__,dx_mm=dx_mm,width_d=width_d,
                depth_d=depth_d,diameter_mm=diameter_mm,phi_deg=phi_deg,
                young_Pa=young,density_kg_m3=rho,poisson=nu,alpha=alpha,
                points_per_cell=ppc_axis**3,points=n,nodes=nodes,array_bytes_approx=resident,
                dt_s=dt,substeps=steps,wall_s=time.monotonic()-start,stroke_s=.08,wait_s=.04,
                clearance_m=gap,max_penetration_relative_to_initial_plane_m=pen,dp_projection_checks=3,
                cfl=cfl,mass_rel_error=mass_err,gravity_impulse_rel_error=balance,
                pause_force_max_N=no_load,loaded=bool(np.all(impulses>1e-5) and max(no_load)<1.e-5),
                settle_v_m_s=[float(peak_v.numpy()[i-1]) for i in starts],grid_shift=shift,dt_scale=dt_scale,raw_peak_N=pulses.max(axis=1).tolist(),peak_N=peaks.tolist(),impulse_Ns=impulses.tolist(),
                curve_N=curves.tolist(),bin_width_s=.0008,m1=False)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    for key,value in (('dx-mm',4),('width-d',6),('diameter-mm',44),('phi-deg',30),('ppc-axis',1),('depth-d',2)):
        p.add_argument('--'+key, type=int,default=value)
    p.add_argument('--shift',type=float,default=0.)
    p.add_argument('--dt-scale',type=float,default=1.)
    p.add_argument('--initial',choices=('virgin','geostatic'),default='virgin')
    p.add_argument('--coverage',choices=('nearest','cell'),default='nearest')
    p.add_argument('--datum',choices=('fixed','relative','blank'),default='fixed')
    p.add_argument('--contact',choices=('grid','particle','cell_normal'),default='grid')
    p.add_argument('--remap',choices=('apic','increment','affine_increment'),default='apic')
    p.add_argument('--boundary',choices=('wall','layer','sides'),default='wall')
    p.add_argument('--integrator',choices=('standard','compensated'),default='standard')
    result = run(**vars(p.parse_args()))
    print(json.dumps(result,allow_nan=False))

