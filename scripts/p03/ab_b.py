"""Load envelope and geometry-matched, single-column TM02 identifiability controls."""
import hashlib
import itertools
import json
import numpy as np
from .ab import ROOT, P2B, PROBES, checked, put, probes, sha

DELAYS = (.4, .9, 1.8, 4., 8., 16.5)
THICKNESS = .05
N_PER_MPA = .001 * .025 * 1e6
HEIGHT_ATOL_M = 1e-9
INPUTS = {
    "L2_cycle": "0520e18b133079fd0b740f473016f0d657732d2e2aac738d99b95f351a5aa1fd",
    "L2_compaction": "6166690bc23f12fc599c6679d6c1af520c5a6a3d4e2bb248b6b1bc9c0f4930cc",
    "L3_extraction": "1c3aa2bbbc1c4747ac37cca2008cf3f4b81dee12602b3110dd3011743cdf21fb",
}


def register(dest):
    cfg = ROOT/"experiments/terrain_memory/p02x/calibration.json"
    slots = json.loads(cfg.read_bytes())["soils"]
    if len(slots) != 3:
        raise ValueError("material slots changed")
    matrix = []
    for soil, prep, age, place, method in itertools.product(
            slots, ("virgin", "compressed", "positive_shear", "negative_shear"),
            DELAYS, ("centre", "rim_16mm"), ("force_N", "displacement_m")):
        matrix.append(dict(soil=soil, preparation=prep, age_s=age, location=place,
                           clock="sham_release" if prep == "virgin" else "actual_unload",
                           control=method, response="depth_m" if method == "force_N" else "impulse_Ns",
                           held_history=prep == "negative_shear", issued=False))
    put(dest/"soil_matrix.json", dict(cases=matrix, observed_parameters=slots,
        calibration_source=sha(cfg), reason="M1, load, independent plate/ring and sealed validation absent",
        required_observations=["residual_profile_m","peak_pressure_Pa","normal_impulse_Ns",
            "tangential_travel_xy_m","last_load_s","interfering_feet","independent_bed","saturation"],
        unknowns=["kc","kphi","n","compact","scale_m","transport","phi_deg","ks_m","c_pa"],
        fit="independent radius-depth plate tests, cyclic unload and positive ring shear",
        held="independent bed and negative shear, no training or model selection"))
    return len(matrix)


def coverage(dest):
    source = {k:checked(P2B/(k+".json"), v) for k,v in INPUTS.items()}
    packet = P2B/"rr5k.npz"
    r = source["L3_extraction"]
    if sha(packet) != r["sha256"] or r["samples"] != 220000:
        raise ValueError("unverified native record")
    items = {}
    with np.load(packet, allow_pickle=False) as data:
        if len(data.files) != 22 or set(data.files) != set(r["force_N"]):
            raise ValueError("missing RR branch")
        for name in data:
            row = data[name].astype(float)
            if (row.shape != (10000,10) or not np.isfinite(row).all() or
                    not np.array_equal(np.rint(row[:,0]*5000),np.arange(35001,45001))):
                raise ValueError(name)
            force = row[:,6]
            active = force >= 1.
            if abs(force.max()-r["force_N"][name]["max"]) > 1e-5:
                raise ValueError("force column")
            events = []
            for i,j in np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2):
                x = row[i:j]
                events.append(dict(onset_s=float(x[0,0]), end_s=float(x[-1,0]),
                    n=int(j-i), continuous_201=bool(j-i >= 201), censored=bool(i==0 or j==len(row)),
                    impulse_Ns=float(x[:,6].sum()*.0002), peak_N=float(x[:,6].max()),
                    start_xyz_m=x[0,1:4].tolist(), min_z_m=float(x[:,3].min()),
                    start_velocity_m_s=x[0,7:].tolist(),
                    xy_path_m=float(np.linalg.norm(np.diff(x[:,1:3],axis=0),axis=1).sum()),
                    tangent_impulse_Ns=(x[:,4:6].sum(0)*.0002).tolist()))
            items[name] = dict(events=events, loaded_p95_N=float(np.quantile(force[active],.95)),
                peak_N=float(force.max()), count_ge60=int(sum(force>=60)), count_ge100=int(sum(force>=100)))
    old = probes()
    put(dest/"rr_observed.json", dict(source_sha256=r["sha256"], branches=items,
       sample_definition=r["channels"], scope="P01 simulated episodes, repeated prefixes, no independent ground calibration"))
    p = max(max(x["raw_peak_N"]) for x in old.values())
    return dict(native_sha256=r["sha256"],branches=len(items),samples=r["samples"],source_files=r["source_files"],
        peak_range_N=[f(x["peak_N"] for x in items.values()) for f in (min,max)],
        loaded_p95_range_N=[f(x["loaded_p95_N"] for x in items.values()) for f in (min,max)],
        L1I_raw_max_N=p, L1I_sha256=PROBES, L1I_peak_over_60N=p/60, L1I_peak_over_100N=p/100,
        measured_force_control_trials=0, independent_soil_calibration=False,
        cycle_evidence={k:source[k] for k in ("L2_cycle","L2_compaction")}, old_source_sha256=INPUTS)


def controls(params, dt):
    """Change applied pressure histories only. Restrict matching to unloaded surface height.

    No foreknowledge of reload forces. The short 95 N half-cosine is fixed. Invert
    long-pulse amplitude using free height only and re-integrate before probing.
    """
    from tm02.s1_material import ReferenceColumns
    law = ReferenceColumns(params)
    max_residual = max_strain = 0.
    def step(e,q,boundary,h,displacement=False):
        nonlocal max_residual, max_strain
        x,y,s,r = law.step(e,q,boundary,h,np.full(len(e),displacement,bool))
        max_residual = max(max_residual,float(r.max()))
        max_strain = max(max_strain,float(np.max(abs(x))))
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(s).all():
            raise ArithmeticError("nonfinite column")
        return x,y,s

    def prepare(amps, short):
        e = np.zeros((len(amps),2)); q = e.copy()
        durations = np.where(short,.14,.22)
        for i in range(round(.22/dt)):
            time = (i+.5)*dt-.22
            pressure = -amps*np.sin(np.pi*np.clip(-time/durations,0.,1.))**2/N_PER_MPA
            e,q,_ = step(e,q,pressure,dt)
        free_dt = dt*10
        snaps = []
        tick = 0
        for age in DELAYS:
            while tick < round(age/free_dt):
                e,q,_ = step(e,q,np.zeros(len(e)),free_dt)
                tick += 1
            snaps.append((e.copy(),q.copy()))
        return snaps

    # Virgin, short pulse, long pulse grid, duplicate short pulse for numerical noise.
    grid = np.linspace(25.,105.,81)
    amps = np.r_[0.,95.,grid,95.]
    short = np.zeros(len(amps),bool)
    short[[1,-1]] = True
    base = prepare(amps,short)
    choices = []
    for e,q in base:
        z = -e[:,0]*THICKNESS
        lo = z[2:-1]
        if np.all(np.diff(lo)>0) and lo[0]<=z[1]<=lo[-1]:
            choices.append(float(np.interp(z[1],lo,grid)))
        else:
            # Free heights have coalesced below the solver's resolution or lack overlap.
            # The fixed reference remains in the record, with mismatch explicitly scored.
            choices.append(60.)
    pair = prepare(np.asarray(choices),np.zeros(len(choices),bool))
    states = []
    for j,((e,q),(x,y)) in enumerate(zip(base,pair)):
        states.append((np.stack([e[0],e[1],x[j],e[-1]]),np.stack([q[0],q[1],y[j],q[-1]])))
    initial_e,initial_q = [np.concatenate(t) for t in zip(*states)]

    def test(kind):
        e,q = initial_e.copy(),initial_q.copy()
        trace = []
        for i in range(round(.16/dt)):
            pulse = np.sin(np.pi*(i+.5)*dt/.16)**2
            if kind == "depth":
                ef,qf,sf = step(e,q,np.zeros(len(e)),dt)
                normal = np.full(len(e),-.00008*pulse/THICKNESS)
                ec,qc,sc = step(e,q,normal,dt,True)
                select = (normal<=ef[:,0]) & (sc[:,0]<0)
                ef[select],qf[select] = ec[select],qc[select]
                e,q = ef,qf
                trace.append(np.where(select,-sc[:,0]*N_PER_MPA,0.))
            else:
                e,q,_ = step(e,q,np.full(len(e),-kind*pulse/N_PER_MPA),dt)
                trace.append(-e[:,0]*THICKNESS)
        return np.array(trace).reshape(-1,len(DELAYS),4)

    force = test("depth")
    impulses = force.sum(0)*dt
    z60,z100 = [test(n).max(0) for n in (60,100)]
    result = []
    for j,age in enumerate(DELAYS):
        e,q = states[j]
        z = -e[:,0]*THICKNESS
        gap = abs(z[1]-z[2])
        effect = impulses[j,2]-impulses[j,1]
        valid = bool(gap<=HEIGHT_ATOL_M and impulses[j,1]>1e-4 and max_strain<=.02 and max_residual<=1e-8)
        result.append(dict(age_s=age,short_N=95.,long_N=choices[j],initial_depth_m=z.tolist(),
            match_error_m=float(gap),matched=valid,unloaded_hidden_q_gap=float(np.linalg.norm(q[1]-q[2])),
            normal_impulse_Ns=impulses[j].tolist(),reaction_peak_N=force[:,j].max(0).tolist(),
            depth_60N_m=z60[j].tolist(),depth_100N_m=z100[j].tolist(),
            duplicate_abs_Ns=float(abs(impulses[j,3]-impulses[j,1])),
            signed_long_minus_short_Ns=float(effect),
            signed_matched_relative=float(effect/impulses[j,1]) if valid else None,
            short_vs_virgin_relative=float(impulses[j,1]/impulses[j,0]-1.) if impulses[j,0]>1e-4 else None))
    return dict(dt_s=dt,zero_stress_dt_s=10*dt,rows=result,
                max_abs_strain=max_strain,max_residual_MPa=max_residual)


def run_b(dest, update):
    n = register(dest)
    update(stage="P01_RR", valid=0, unissued_soil=n)
    loads = coverage(dest)
    put(dest/"load_range.json",loads)
    path = ROOT/"experiments/terrain_memory/w63/materials.json"
    materials = json.loads(path.read_bytes())["splits"]["development"]
    protocol = dict(ages_s=DELAYS,area_m2=.001,h_m=THICKNESS,N_per_MPa=N_PER_MPA,
        histories=["virgin","95N_140ms","height_matched_220ms","duplicate_95N_140ms"],
        geometry_match_m=HEIGHT_ATOL_M, denominator_floor_Ns=1e-4, effect_target=.05,
        timing="sin^2 midpoint pressure history ends at t=0. Common free stress until probe.",
        probe="160ms sin^2, 80um absolute depth, or prescribed 60/100N. Normal response only.",
        time_steps_s=[.001,.0005],matched_law="TM02 ReferenceColumns, uniform single patch",
        domain="W63 development parameters. No held-out materials, robots or calibrated soil.",
        materials_sha256=sha(path), solver_sha256=sha(ROOT/"src/tm02/s1_material.py"))
    put(dest/"controls.json",protocol)
    rows, errors = {}, {}
    for m in materials:
        k = str(m["id"])
        if k not in ("630801","630802","630803"):
            continue
        try:
            params = m["parameters"]
            if hashlib.sha256(json.dumps(params,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=m["sha256"]:
                raise ValueError("TM02 identity")
            block = []
            for dt in protocol["time_steps_s"]:
                update(stage="TM02_identifiability",material=k,dt_s=dt,valid=len(rows))
                block.append(controls(params,dt))
                put(dest/f"tm02-{k}-{round(dt*1e6)}us.json",block[-1])
            eligible = []
            for coarse, fine in zip(block[0]["rows"],block[1]["rows"]):
                if not (coarse["matched"] and fine["matched"]):
                    continue
                a,b = [x["signed_matched_relative"] for x in (coarse,fine)]
                eligible.append(dict(age_s=fine["age_s"],coarse=a,fine=b,step_change=abs(a-b),
                    both_ge_5pct_same_sign=bool(min(abs(a),abs(b))>=.05 and a*b>0)))
            rows[k] = dict(sha256=m["sha256"], eligible=eligible, unmatched=len(DELAYS)-len(eligible))
        except Exception as exc:
            errors[k]=repr(exc)
    return dict(ok=len(rows)==3, valid=len(rows), error_by_material=errors,
        registered_soil_cases=n,unissued_soil_cases=n,calibrated_soil_cases=0,
        scope="TM02 single-column numerical controls. No multi-foot or real soil evidence.",
        controls=protocol,TM02=rows,load=loads)
