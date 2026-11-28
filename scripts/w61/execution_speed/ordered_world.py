"""Batch per-foot arithmetic while preserving the original column reduction order."""
import inspect,textwrap
import mujoco

def material_forces(ground,owner,areas,pressure,velocity,forces,indentation):
    ids=np.flatnonzero(ground.loaded)
    if not len(ids):return
    legs=owner[ids];normal=pressure[ids]*areas[ids]
    denom=np.ones(4)
    for leg in np.unique(legs):
        denom[leg]=np.sqrt(np.dot(velocity[leg,:2],velocity[leg,:2])+.01**2)
    tangential=(-.5*normal[:,None]*velocity[legs,:2])/denom[legs,None]
    np.add.at(forces,legs,np.column_stack((tangential,normal)))
    depth=-ground.e[ids,0]*(ground.h if ground.kind=='tm02_anchor' else 1.)
    np.maximum.at(indentation,legs,depth)

def fast_kinematics(joint):
    joint.bottom=joint.data.geom_xpos[joint.feet].copy()
    joint.bottom[:,2]-=joint.radii+joint.floor_z
    spatial=np.empty(6)
    for i,foot in enumerate(joint.feet):
        mujoco.mj_objectVelocity(joint.model,joint.data,mujoco.mjtObj.mjOBJ_GEOM,int(foot),spatial,0)
        x,y,z=spatial[:3];r=-joint.radii[i];v=joint.velocity[i]
        v[0]=spatial[3]+(y*r-z*0.);v[1]=spatial[4]+(z*0.-x*r);v[2]=spatial[5]+(x*0.-y*0.)
    return joint.bottom,joint.velocity

def world_wrapper(original):
    source=textwrap.dedent(inspect.getsource(original))
    begin=source.index('    for idx in np.flatnonzero(self.loaded):')
    end=source.index('    if log:',begin)
    if 'tangential = -.5*normal*velocity' not in source[begin:end]:raise ValueError('Unknown original contact-force loop')
    source=source[:begin]+'    material_forces(self,owner,areas,pressure,velocity,forces,indentation)\n'+source[end:]
    namespace=dict(original.__globals__,material_forces=material_forces)
    exec(compile(source,original.__code__.co_filename+':ordered-foot-forces','exec'),namespace)
    return namespace['step']

def install():
    from tm02.s1_contact import Ground
    from tm02.s1_material import ReferenceColumns
    from s1_go2_joint_material import JointMaterial
    import s1_w56_f_r58_backend as controller
    Ground.footprint=footprint
    Ground.step=world_wrapper(Ground.step)
    ReferenceColumns.step=grouped_step
    JointMaterial.kinematics=fast_kinematics
    controller.normal_reference=support_reference
