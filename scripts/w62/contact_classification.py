"""Resolve fixed Go2 geom/body/foot classifications once per physical model and case."""
import json
import os
from pathlib import Path
import numpy as np
import mujoco


def build_pairs(model, feet, allowed):
    bodies=tuple(int(body) for body in model.geom_bodyid)
    sole=tuple(int(geom) for geom in feet)
    def pair(g1,b1,g2,b2):
        bad=int(b1==0 and b2 not in allowed)+int(b2==0 and b1 not in allowed)
        sign=(1 if b1==0 else -1) if (b1==0)!=(b2==0) else 0
        legs=tuple(i for i,foot in enumerate(sole) if (foot==g1 and b2==0) or (foot==g2 and b1==0))
        return bad,b1,b2,sign,g1 not in sole and g2 not in sole,legs
    return tuple(tuple(pair(g1,b1,g2,b2) for g2,b2 in enumerate(bodies)) for g1,b1 in enumerate(bodies))


def install(descriptor, output):
    import s1_go2_r11_runtime as runtime
    import s1_go2_r11_policy as policy
    previous=(None,None,None)
    pairs=None
    proof_needed=True
    def contact_state(model,data,feet,allowed_bodies,full=False):
        nonlocal previous,pairs,proof_needed
        if previous[0] is not model or previous[1] is not feet or previous[2] is not allowed_bodies:
            pairs=build_pairs(model,feet,allowed_bodies)
            previous=(model,feet,allowed_bodies)
        contact,force=np.zeros(4,dtype=bool),np.zeros((4,3))
        invalid=[]
        total_force,nonfoot_force,nonfoot_contacts=np.zeros(3),np.zeros(3),0
        for k in range(data.ncon):
            con=data.contact[k]
            g1,g2=int(con.geom1),int(con.geom2)
            bad,b1,b2,sign,nonfoot,legs=pairs[g1][g2]
            if bad:
                invalid.append([g1,g2,b1,b2])
                if bad==2:
                    invalid.append([g1,g2,b1,b2])
            if sign:
                wrench=np.zeros(6)
                mujoco.mj_contactForce(model,data,k,wrench)
                world_force=con.frame.reshape(3,3).T@wrench[:3]*sign
                total_force+=world_force
                if nonfoot:
                    nonfoot_force+=world_force;nonfoot_contacts+=1
            for i in legs:
                contact[i]=True
                force[i]+=world_force
        if proof_needed and contact.any():
            path=Path(output)/'w62-contact-classification.json'
            record=dict(source_sha256=descriptor['sha256'],original_function_sha256=descriptor['original_function_sha256'],
                        lease=os.environ['W62_M1_LEASE'],pid=os.getpid(),physics_s=float(data.time),ncon=int(data.ncon),
                        geom_count=len(pairs),foot_geometries=[int(i) for i in feet],allowed_bodies=sorted(int(i) for i in allowed_bodies),
                        contacted_feet=contact.tolist(),force_N=force.tolist(),total_force_N=total_force.tolist())
            tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
            proof_needed=False
        return (contact,force,invalid,total_force,nonfoot_force,nonfoot_contacts) if full else (contact,force,invalid)
    runtime.contact_state=contact_state
    policy.contact_state=contact_state
