"""Rebuild the registered 12-position development panel. No simulator imports."""
from pathlib import Path
import json
import numpy as np

SEED=202612122225
TRAIN=(0,2,3,4,5,6,9,10,14,15,16,17,18,20,23)
TABLE=Path(__file__).with_name("closed_domains.json")

def material(seed):
    return np.random.default_rng(seed).uniform(-.65,.65,4)

def reference(i):
    g=np.random.default_rng(801200+i)
    vy=float(g.uniform(-.01,.01))
    yaw=float(g.uniform(-.008,.008))+(0. if i%2==0 else -0.08726646259971647)
    load=i in (16,17,20)
    return dict(parent=i,case="AB"[i%2],vy=vy,yaw=yaw,mass=.35 if load else 0.,
        offset=[.05,.06 if i%2==0 else -.06,.03] if load else None,
        logs=material(801100+i).tolist())

def generate():
    refs=[reference(i) for i in TRAIN]
    aa=[x for x in refs if x["case"]=="A"]
    low,high=np.asarray([x["logs"] for x in refs]).min(0),np.asarray([x["logs"] for x in refs]).max(0)
    rows=[]
    for i in range(12):
        g=np.random.default_rng(np.random.SeedSequence([SEED,i]))
        tier=("nominal","marginal_interpolation","novel_combination")[i//4]
        yaw=vy=mass=0.;offset=[0.,0.,0.];mu=.50;specimen=None;logs=None
        if i>=4:
            # Independent fresh specimen IDs, sampled by input properties only.
            # Equal material sampling law in both randomized blocks.
            for n in range(10000):
                candidate=1300000+i*10000+int(g.integers(0,10000))
                value=material(candidate)
                if np.all((value>low)&(value<high)):
                    specimen=candidate;logs=value.tolist();break
            if specimen is None:raise ValueError("empty input envelope")
        if 4<=i<8:
            yaw=float(g.uniform(min(x["yaw"] for x in aa),max(x["yaw"] for x in aa)))
            vy=float(g.uniform(min(x["vy"] for x in aa),max(x["vy"] for x in aa)))
            mass=float(g.uniform(.08,.32))
            offset=[.05,float(g.uniform(-.055,.055)),.03]
        if i>=8:
            side=(-1)**(i%2+i//2%2)
            yaw=side*float(g.uniform(.100,.135))
            vy=(-1)**(i%2)*float(g.uniform(.018,.035))
            mass=float(g.uniform(.40,.65))
            offset=[float(g.uniform(.045,.085)),-side*float(g.uniform(.065,.085)),.03]
            mu=float(g.uniform(.34,.44))
        rows.append(dict(parent=i,id=f"P04-dev-DR-{i:02d}",tier=tier,
            case="A",route="reverse" if (i//2)%2 else "forward",
            medium="all_patch" if i%2 else "rigid",entry="in_swing",
            yaw_rad=yaw,vy_m_s=vy,load_kg=mass,load_offset_body_m=offset,
            hard_mu=mu,soft_mu=mu,specimen=specimen,material_log_multipliers=logs,
            random_key=[SEED,i],source_group="nominal-shared" if i<4 else f"random-{i:02d}"))
    return dict(schema="P04-DR-v1",seed=SEED,positions=12,planned_branches=24,
        arms=["ppo_pd9_prep","ppo_student_prep"],policy_seed=6201,force_seed=7651,
        release_after_ticks=250,after_ticks=2000,
        evidence=dict(ppo="W62 collect.py trains from the XML home state. Curve perturbations are evaluation only. No PPO domain-randomization claim.",
          sensor="R1 15 retained training parents from p04/force/force_data.py. Reconstructed with p03/iros_native.py and w63/ab_physics.py.",
          interpolation="A yaw/vy, scalar load and lever marginals and four log multipliers within the R1 training envelope; the joint distribution was not fitted.",
          novel="Deliberately new load, location, yaw, lateral speed and friction combination against those controls. No claim of global novelty.",
          nominal="One deterministic initial state and reference material, four route/cut conditions; four positions are not four independent draws.",
          physics="Offset gravity wrench only, not inertial mass. Hard friction and TM02 kinetic coefficient share the assigned value. Controller constraints unchanged.",
          masks="Actual four-foot mask at entry. Count later exposure separately.",
          observation="No sampled constants or card ID in the actor. Only actual dynamics, sensing and commands vary."),
        training_reference=refs,parents=rows)

if __name__=="__main__":
    print(json.dumps(generate(),indent=2,allow_nan=False))

