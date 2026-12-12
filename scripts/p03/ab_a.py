"""Registered contact attribution panel. No promotion to M1 or calibration."""
import itertools
import os
import time
import numpy as np
from p02x.m1 import errors
from .ab import PROBES, MPM, put, probes, sha


def selfcheck():
    from .ab_contact import selfcheck as kernel_check
    return kernel_check()


def contrast(a,b):
    fields = ("raw_peak_N","curve_N","peak_N","impulse_Ns")
    x,y = ({k:np.asarray(row[k],dtype=float) for k in fields} for row in (a,b))
    relative = errors(x,y)
    edge = []
    for i in (0,1):
        sq = (x["curve_N"][i]-y["curve_N"][i])**2
        edge.append(dict(bin_ms=.8*int(np.argmax(sq)),
            leading_bin_share=float(sq.max()/sq.sum()) if sq.sum()>0. else None))
    return dict(relative=relative, largest_curve_difference=edge,
        within_5pct=bool(a["loaded"] and b["loaded"] and
                         all(t is not None and t<=.05 for val in relative.values() for t in val)))


def metrics(data):
    f,ct,d,z = (data[k] for k in ("fz_N","counts","diag","tool_z_m"))
    dt = float(data["dt_s"])
    per,wait = round(.08/dt),round(.04/dt)
    if len(f)!=2*(per+wait) or not np.array_equal(ct[:,:3].sum(1),ct[:,3]):
        raise ArithmeticError("tick or activation count mismatch")
    mismatch = np.max(np.abs(f-d[:,:3].sum(1)))
    if mismatch>1.e-4*max(1.,float(f.max())):
        raise ArithmeticError("reaction partition")
    starts = [wait,2*wait+per]
    pulses = np.stack([f[s:s+per] for s in starts])
    bins = pulses.reshape(2,100,-1).mean(-1)
    no_load = [float(np.max(abs(f[s-wait:s]))) for s in starts]
    impulses = pulses.sum(1)*dt
    details = []
    for j,s in enumerate(starts):
        t = int(s+np.argmax(pulses[j]))
        idx = np.flatnonzero(pulses[j]>1e-5)
        first = int(s+idx[0]) if len(idx) else None
        peak = dict(step=t,endpoint_ms=(t-s+1)*dt*1.e3,
            F_N=float(f[t]),force_parts_N=d[t,:3].tolist(),count_parts=ct[t,:3].tolist(),
            normal_magnitude_Ns=float(d[t,8]),reacted_z_Ns=float(d[t,3]),
            snapshot_complete=bool(ct[t,3]<=2048),
            contact_pressure_mean_Pa=float(d[t,7]/ct[t,3]) if ct[t,3] else None,
            max_projection_m=float(d[t,5]),max_particle_N=float(d[t,6]),
            one_step_Ns=float(f[t]*dt))
        for us in (200,400,1000):
            h = round(us*1.e-6/dt)
            a,b = max(t-h,s),min(t+h+1,s+per)
            peak[f"centered_{us}us"] = dict(n=b-a,impulse_Ns=float(f[a:b].sum()*dt))
        q = slice(s,s+per)
        edge = None
        if first is not None:
            front = slice(first,min(s+per,first+round(.0008/dt)))
            edge = dict(first_step=first, first_reaction_ms=(first-s)*dt*1.e3,
                first_count_parts=ct[first,:3].tolist(), first_F_N=float(f[first]),
                first_800us_Ns=float(f[front].sum()*dt),
                first_800us_parts_Ns=(d[front,:3].sum(0)*dt).tolist())
        details.append(dict(peak=peak,edge=edge,activated_steps=int(len(idx)),
            activation_count=ct[q,:3].sum(0).tolist(),impulse_parts_Ns=(dt*d[q,:3].sum(0)).tolist(),
            initial_surface_mm=float(data["surface_m"][s]*1000),
            tail4ms_surface_span_mm=float(np.ptp(data["surface_m"][s-round(.004/dt):s])*1000),
            tail4ms_vmax_m_s=float(np.max(data["vmax_m_s"][s-round(.004/dt):s]))))
    work = -float(np.dot(f,np.diff(z)))
    return dict(raw_peak_N=pulses.max(1).tolist(),peak_N=bins.max(1).tolist(),curve_N=bins.tolist(),
        impulse_Ns=impulses.tolist(), bin_width_s=.0008, pause_force_max_N=no_load,strokes=details,
        loaded=bool(min(impulses)>1.e-5 and max(no_load)<1.e-5),
        max_reaction_partition_delta_N=float(mismatch),
        tool_work_J=work,projection_particle_dK_J=float(d[:,4].sum()),
        work_minus_projection_dK_J=work-float(d[:,4].sum()),
        energy_scope="contact kinetic jump only. Bulk plastic, gravity and transfer excluded.",
        maximum_local_z_impulse_delta_Ns=float(np.max(abs(d[:,3]-dt*f))),
        grid_tool_impulse_Ns=0.,contact_scope="particle projection only. Grid collision tool=-1",
        wall_vertical_impulse_Ns=float(data["bottom_N"].sum()*dt),
        buffer_loss_J=float(data["layer"][:,1].sum()),buffer_vertical_impulse_Ns=float(data["layer"][:,0].sum()))


def cases():
    # Half a particle spacing (one quarter of dx) avoids translating the indenter
    # by an integer number of particles at two points per coordinate per cell.
    for rep in (1,2):
        for k,h,s in itertools.product((1,2,4),(0,1),(0,1)):
            yield dict(key=f"s{k}-g{32+32*s}-p{h}-r{rep}",factor=k,shift=.25*h,
                       high=bool(s),rep=rep)


def comparisons(done, old):
    pairs = {}
    for t in cases():
        key = t["key"]
        if key not in done:
            continue
        a = done[key]
        if not t["high"] and t["shift"]==0:
            pairs[key+"/original"] = contrast(a,old[t["factor"]])
        options = []
        if t["factor"]<4:
            options.append(("time",key.replace("s"+str(t["factor"]),"s"+str(2*t["factor"]))))
        for axis,lo,hi in (("phase","-p0","-p1"),("precision","-g32","-g64"),("repeat","-r1","-r2")):
            if lo in key:
                options.append((axis,key.replace(lo,hi)))
        for axis,ref in options:
            if ref in done:
                pairs[key+"/"+axis] = dict(reference=ref,**contrast(a,done[ref]))
    groups = {}
    for axis in ("original","time","phase","precision","repeat"):
        group = [v for k,v in pairs.items() if k.endswith("/"+axis)]
        valid = [v["relative"]["raw_peak_N"] for v in group if None not in v["relative"]["raw_peak_N"]]
        groups[axis] = dict(n=len(group),within_5pct=sum(v["within_5pct"] for v in group),
            raw_peak_relative_median=np.median(valid,axis=0).tolist() if valid else None,
            raw_peak_relative_max=np.max(valid,axis=0).tolist() if valid else None)
    return dict(pairs=pairs,groups=groups)


def budgets():
    result=[]
    for dx,w,h in itertools.product((2,1),(10,16),(2,4)):
        nx,nz=44*w//dx,44*h//dx
        particles=(nx*2)**2*(nz*2)
        nodes=(nx+7)**2*(nz+7+44//dx)
        # L1I x,v,F,C,compensated x/F, previous contact. Node m,v,prior.
        resident=148*particles+28*nodes
        trace=round(.24/(dx*1.e-5))*2048*16
        result.append(dict(dx_mm=dx,width_D=w,depth_D=h,points=particles,nodes=nodes,
            array_min_GiB=(resident+trace)/2**30,
            exceeds_40GiB_before_runtime=resident+trace>=40*2**30,
            issued=False,reason="separate common-integrator and domain registration required"))
    return result


def run_a(dest, update):
    from .ab_contact import measure
    old = probes()
    plan = list(cases())
    put(dest/"panel.json",dict(cases=plan, L1I_sha256=PROBES,solver_sha256=MPM,
        scope="DP geostatic, 6D width 2D depth, 2mm dx, 8 particles/cell, rigid probe radius 22mm",
        geometry="32 original, 64 geometry and center only. Same FP32 grid, stress and particle state.",
        shift="x and y in grid cells",factor="20 microseconds divided by factor",
        repetitions="fresh bed allocation, no stochastic seed. Numerical repetitions only.",
        counts=["first","continuation","reactivation","total"],
        diag=["first_N","continuation_N","reactivation_N","opposite_z_particle_dP_Ns",
              "projection_dK_J","max_dr_m","max_particle_N","sum_kirchhoff_pressure_Pa","sum_normal_Ns"],
        snapshots=["particle_index","force_N","kirchhoff_pressure_Pa","velocity_before_z_m_s"],
        layer=["vertical_impulse_Ns","dissipated_J","absolute_impulse_Ns"],
        comparison="raw and binned peak, impulse and binned curve L2. No re-alignment. M1 unchanged.",
        boundary_budget=budgets()))
    update(stage="operator",valid=0)
    operator = selfcheck()
    put(dest/"operator.json",operator)
    done,issues = {},{}
    for t in plan:
        key = t["key"]
        if (dest/("HOLD_"+key)).is_file():
            issues[key]="held before issue"
            continue
        ticket = dest/(key+".issued")
        with ticket.open("x") as f:
            f.write(str(time.time()))
        def ping(step,total,elapsed):
            update(stage="numerical_panel",key=key,valid=len(done),issues=issues,
                   substep=step,planned_substeps=total,elapsed_s=elapsed,
                   physical_s=.24*step/total,total_substeps=sum(r["substeps"] for r in done.values())+step)
        ping(0,12000*t["factor"],0.)
        try:
            raw,meta = measure(t["factor"],t["shift"],t["high"],ping)
            info = metrics(raw)
            path = dest/(key+".npz")
            with path.open("xb") as f:
                np.savez_compressed(f,**raw)
            with np.load(path,allow_pickle=False) as readback:
                if set(readback.files)!=set(raw) or any(not np.array_equal(readback[k],v) for k,v in raw.items()):
                    raise OSError("trace verification")
            r = dict(**t,**meta,**info,trace=path.name,sha256=sha(path),ok=True,M1=False)
            put(dest/(key+".json"),r)
            done[key] = r
            del raw
        except ArithmeticError as exc:
            issues[key] = str(exc)
            put(dest/(key+".issue.json"),dict(case=t,issue=str(exc)))
        summary = comparisons(done,old)
        put(dest/"comparisons.json",summary)
        update(stage="scored",valid=len(done),last=key,issues=issues,summary=summary["groups"])
    summary = comparisons(done,old)
    return dict(ok=len(done)==len(plan), valid=len(done),planned=len(plan),issues=issues,
        numerical_substeps=sum(x["substeps"] for x in done.values()),operator=operator,
        reports={k:sha(dest/(k+".json")) for k in done},groups=summary["groups"],
        source_comparison="original includes GPU reduction variability; inspect repeat alongside it",
        scope="numerical diagnostics only. No domain crossing or promotion to M1.")
