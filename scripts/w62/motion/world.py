"""Shared W62 development and real-query plant. Linux fork clones the full support state."""
import json
import os
from pathlib import Path
import resource
import subprocess
import time
import traceback

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from s1_go2_r11_policy import PolicyMaterial, PolicyStream
from s1_go2_r11_runtime import Mission, contact_state
from s1_w59_f_backend import FController as B3
from s1_w60_cpu_observer import CallMarker
from tm02.s1_material import ReferenceColumns
from w61.material.coupons import conditions
from w62_common import CommonForceControl
from w62.motion.b0 import FootprintB0
from w62.motion.history import FootprintEvents

ROOT = Path(__file__).resolve().parents[3]
BASE = Path('/root/autodl-tmp/MCP-RL-w59')
RID = 'tm-s1-go2-local-readiness-r12'
RESULTS = BASE/'results/terrain_memory/simulation'/RID
RAW = BASE/'outputs/terrain_memory/simulation'/RID
PROTOCOL = ROOT/'experiments/terrain_memory/w62/motion/history-dev-v1.json'
DT = .002
PHYS = .0002


def read(path):
    return json.loads(Path(path).read_text())


def save(path, record):
    with Path(path).with_suffix('.writing').open('w') as stream:
        json.dump(record, stream, allow_nan=False, default=lambda x: x.tolist() if isinstance(x,np.ndarray) else
                  x.item() if isinstance(x,np.generic) else str(x))
        stream.write('\n')
    Path(path).with_suffix('.writing').replace(path)


class Shuttle(Mission):
    def __init__(self, task, protocol):
        super().__init__(dict(task, initial_stand_s=protocol['initial_stand_s'],
                turnaround_xy_m=[protocol['goal_out_x_m'],0.],return_xy_m=[0.,0.]))
        self.protocol = protocol
        self.home = None

    def update(self, t, dt, pos, velocity, ori, omega, standing):
        if t < self.protocol['support_s']+self.protocol['query_turn_s']-1.e-8:
            return super().update(t,dt,pos,velocity,ori,omega,standing)
        if self.phase != 'return':
            self.phase = 'return'
            self.transitions.append(dict(time_s=t,phase='return',xy=pos[:2].copy()))
        goal = self.home
        velocity_reference = np.r_[np.clip(.8*(goal[0]-pos[0]),-self.task['command_speed_m_s'],self.task['command_speed_m_s']),
                                   np.clip(-.8*pos[1],-.12,.12),0.]
        self.v += np.clip(velocity_reference-self.v,-.5*dt,.5*dt)
        self.heading = 0.
        self.w[2] = np.clip(-1.5*ori[2],-.5,.5)
        self.body_target[:2] += self.v[:2]*dt
        return self.body_target.copy(), self.heading


class MotionWorld:
    def __init__(self, out, case, specimen, protocol, controller_mixins):
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True,exist_ok=False)
        self.protocol = dict(protocol)
        self.case, self.specimen = case, specimen
        ref = f'w59-b3-{case.lower()}-original-e30-a01'
        self.ref = ref
        xml = RAW/ref/'model/G1-project-go2.xml'
        resolved = read(RESULTS/'w59/episodes'/(ref+'-resolved.json'))
        c = resolved['r12_configuration']
        source = read(RAW/'jobs'/ref/'execution-contract.json')
        parent = read(RESULTS/'w56/f'/f'F-{case}-r60/job.json')
        speed_weights = BASE/parent['checkpoint']
        r9 = read(ROOT/'experiments/terrain_memory/s1-go2-joint.json')
        r9['pann']['weights_path'] = str(BASE/source['resources']['pann_weights_path'])
        settings = read(ROOT/source['reuse']['runtime_physics_ppo_and_task_settings'])
        source['joint_learning'] = dict(settings['joint_learning'],standard_target_transitions_per_stream=14737,
                                        cross_stream_wait=False)
        source['resources']['torch_device'] = 'cpu'
        source['outputs'] = dict(large_root=str(self.out))
        self.speed = PolicyStream(ROOT,'PANN_PPO_S5',parent['seed'],source,self.out/'w44',training=False,checkpoint=speed_weights)
        window = protocol['support_s']+protocol['query_s']
        self.joint = PolicyMaterial(ROOT,r9,self.speed,0,window,full_recording=True)
        if specimen is not None:
            family = read(ROOT/'experiments/terrain_memory/w61/material/family-v1.json')
            parameters,_ = conditions(specimen,family)
            self.joint.ground.law = ReferenceColumns(parameters)
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model,self.data,self.model.key('home').id)
        entry = protocol['development_cases'][case]
        yaw = entry['yaw_rad']
        self.data.qpos[3:7] = [np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        self.data.qvel[1] = entry['vy']
        mujoco.mj_forward(self.model,self.data)
        meta = resolved['model']
        self.feet = np.array([self.model.geom(n).id for n in meta['foot_geom_names']])
        self.base = self.model.body(meta['base_body_name']).id
        self.allowed = {0}|{self.model.body(n).id for n in meta['allowed_ground_body_names']}
        self.joint.attach(self.model,self.data,self.feet,self.allowed,self.out,mujoco.MjModel.from_xml_path(str(xml)))
        cfg = c['w54_f']
        cfg['w62'] = dict(protocol.get('controller_settings',{}),controller='c0',target_world_key=protocol['world_key'])
        cls = type('W62MotionControl',tuple(controller_mixins)+(CommonForceControl,B3),{})
        self.ctl = cls(self.model,self.data,self.feet,self.base,self.out,cfg)
        if 'first_diagonal' in entry:
            self.ctl.next_pair=np.asarray(entry['first_diagonal'],dtype=int)
        self.ctl.w59_joint = self.joint
        self.mission = Shuttle(dict(c['task'],command_speed_m_s=.215,maximum_episode_s=window),protocol)
        self.ticks = 0
        self.error = None
        self.stop = None
        self.phase = None
        self.footprints = FootprintEvents(protocol['world_key'])
        self.trace, self.actuation, self.support = [], [], []
        self.work_j = self.slip_m = self.force_error_sum = 0.
        self.peak_fz = self.max_x = 0.
        self.force_error_n = 0
        self.aid = self.model.jnt_dofadr[self.model.actuator_trnid[:,0]]
        self.xml = xml
        self.identity = dict(code=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            contract=protocol['id'],case=case,specimen=specimen,reference=ref,controller=[m.__name__ for m in cls.__mro__],
            w44_sha256=parent['checkpoint_sha256'],normalizer_sha256=parent['normalization_sha256'],
            actor_device='cpu',physics_dt_s=self.model.opt.timestep,feedback_dt_s=DT,mujoco=mujoco.__version__,
            cpu_affinity=sorted(os.sched_getaffinity(0)),worker_pid=os.getpid(),
            deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
        save(self.out/'identity.json',self.identity)

    def flush(self):
        self.joint.flush()
        self.ctl.flush()
        self.speed.log.flush(); self.speed.learning.flush()
        if self.actuation:
            np.savez_compressed(self.out/f'actuation-{self.joint.physics_steps:08d}.npz',
                signal=np.array(self.actuation,dtype=np.float32),fields='time_s,qvel_j12,applied_tau12,grf12,foot_v12')
            self.actuation.clear()

    def step(self, support):
        d, model, joint, ctl, mission = self.data,self.model,self.joint,self.ctl,self.mission
        t = float(d.time)
        mujoco.mj_forward(model,d)
        ori = Rotation.from_quat(d.qpos[[4,5,6,3]]).as_euler('xyz')
        contact,grf,_ = joint.contacts(contact_state(model,d,self.feet,self.allowed,True))
        goal,heading = mission.update(t,DT,d.qpos[:3],d.qvel[:3].copy(),ori,d.qvel[3:6].copy(),bool(contact.all()))
        joint.control(t,mission)
        replan = self.ticks%10==0 or self.phase!=mission.phase
        self.phase = mission.phase
        goal_id = model.body_mocapid[model.body('goal').id]
        d.mocap_pos[goal_id] = goal+Rotation.from_euler('z',heading).as_matrix()@model.site('head').pos
        d.mocap_quat[goal_id] = [np.cos(heading/2),0.,0.,np.sin(heading/2)]
        info = dict(force_boundary_bottom=joint.force_boundary_bottom.copy(),force_N=grf.copy(),
            velocity_m_s=joint.velocity.copy(),instantaneous_stiffness_N_m=ctl.cfg['material_stiffness_N_m'],
            material_observer=joint.observer)
        begin=time.perf_counter()
        d.ctrl[:] = ctl.update(t,d,mission,contact,grf,joint.soft.copy(),info,replan)
        latency=time.perf_counter()-begin
        if replan:
            joint.latest_plan = ctl.latest_plan
        self.trace.append(np.r_[t,d.qpos,d.qvel,d.ctrl,d.actuator_force,d.geom_xpos[self.feet].ravel(),
                              grf.ravel(),ctl.last_force.ravel(),contact,ctl.last_plan['contact'][0],joint.soft,latency])
        if support:
            self.support.append(dict(time=t,dt=DT,bottom=info['force_boundary_bottom'][:,2].copy(),
                    xy=info['force_boundary_bottom'][:,:2].copy(),fz=grf[:,2].copy(),soft=joint.soft.copy()))
        for _ in range(10):
            old=float(d.time); serial=joint.ground.event_serial
            if not joint.before_physics(PHYS,self.phase):
                self.stop='physical_material_domain_exit'
                break
            self.footprints.observe(joint,serial)
            mujoco.mj_step(model,d)
            on,actual,invalid,_,_,_ = joint.contacts(contact_state(model,d,self.feet,self.allowed,True),True)
            self.actuation.append(np.r_[d.time,d.qvel[self.aid],d.actuator_force,actual.ravel(),joint.velocity.ravel()])
            joint.after_physics(PHYS,actual)
            joint.observer.completed(old,float(d.time),joint.force_boundary_bottom,joint.velocity,actual[:,2])
            self.work_j += float(np.abs(d.actuator_force*d.qvel[self.aid]).sum())*PHYS
            self.slip_m += float((on*np.linalg.norm(joint.velocity[:,:2],axis=1)).sum())*PHYS
            self.peak_fz = max(self.peak_fz,float(actual[:,2].max()))
            self.force_error_sum += float(np.abs(ctl.last_force[:,2]-actual[:,2]).sum())
            self.force_error_n += 4
            if invalid or d.qpos[2]<.12 or max(abs(ori[:2]))>1.2:
                self.stop='physical_fall/nonfoot'
                break
        self.ticks += 1
        self.max_x=max(self.max_x,float(d.qpos[0]))
        if self.ticks%500==0:
            self.flush()
            save(self.out/'live.json',dict(pid=os.getpid(),steps=joint.physics_steps,physical_s=float(d.time),
                                          decisions=len(ctl.w62_decisions),material_events=joint.ground.event_serial))

    def advance(self, n, support=False):
        try:
            while self.ticks<n and self.stop is None:
                self.step(support)
        except Exception as exc:
            self.error = traceback.format_exc()
            from tm02.s1_contact import StanceReferenceInfeasible
            from s1_w54_f_r52_backend import ControllerNumericalFailure
            self.stop = ('reference_material_infeasible' if isinstance(exc,StanceReferenceInfeasible)
                   else 'numerical_iteration_failure' if isinstance(exc,ControllerNumericalFailure) else 'technical_interruption')
        self.flush()

    def branch_outputs(self, out):
        self.out=Path(out).resolve(); self.out.mkdir(parents=True,exist_ok=False)
        j, ctl, speed = self.joint,self.ctl,self.speed
        j.events_file.close(); j.failures_file.close()
        j.out=self.out
        j.events_file=(self.out/'material-events.jsonl').open('w')
        j.failures_file=(self.out/'material-failures.jsonl').open('w')
        j.chunks=[]
        j.observer.marker=CallMarker(self.out)
        speed.log.close(); speed.learning.close()
        speed.directory = self.out/'w44'
        speed.directory.mkdir()
        speed.episode_root = self.out
        speed.log=(speed.directory/'transitions.jsonl').open('w')
        speed.learning=(speed.directory/'learning.jsonl').open('w')
        ctl.out=self.out
        ctl.record_dir=self.out/'w55-f'
        ctl.record_dir.mkdir()
        ctl._write_manifest()
        self.trace=[]; self.actuation=[]
        self.work_j=self.slip_m=self.peak_fz=self.force_error_sum=0.
        self.force_error_n=0
        self.max_x=float(self.data.qpos[0])
        self.footprints=FootprintEvents(self.protocol['world_key'])
        self.footprints.last_xy=j.force_boundary_bottom[:,:2].copy()
        self.identity=dict(self.identity,worker_pid=os.getpid(),prefix_s=float(self.data.time))
        save(self.out/'identity.json',self.identity)

    def save_trajectory(self):
        np.savez_compressed(self.out/'trajectory.npz',control=np.asarray(self.trace,dtype=np.float32),
              fields='t,qpos19,qvel18,applied_ctrl12,total_torque12,foot_xyz12,grf12,planned_grf12,contact4,planned_contact4,material_mask4,ctl_wall_s')
        save(self.out/'b0-decisions.json',self.ctl.w62_decisions)
        save(self.out/'b0-swings.json',self.ctl.applied_trajectories)


def heldout_protocol(case):
    path=ROOT/'experiments/terrain_memory/w62/motion/history-heldout-v1.json'
    final=read(path)
    protocol=dict(read(ROOT/final['inherits']),id=final['id'],development_cases=final['entry_conditions'])
    return protocol,final['material_instances'][case]


def make_world(out,case,specimen=None,protocol=None,controller_mixins=(FootprintB0,)):
    return MotionWorld(out,case,specimen,read(PROTOCOL) if protocol is None else protocol,controller_mixins)


def run_support(world):
    world.advance(round(world.protocol['support_s']/DT),support=True)
    world.mission.home=world.data.qpos[:2].copy()
    rows=world.support
    np.savez_compressed(world.out/'support.npz',**{k:np.asarray([row[k] for row in rows]) for k in rows[0]} if rows else {})
    world.save_trajectory()
    state=np.empty(mujoco.mj_stateSize(world.model,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(world.model,world.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    g=world.joint.ground
    np.savez_compressed(world.out/'support-end.npz',state=state,keys=np.array(list(g.ids)),e=g.e,
                        q=g.q,stress=g.stress,loaded=g.loaded,owner=g.last_owner,
                        qpos=world.data.qpos,qvel=world.data.qvel)
    save(world.out/'support-result.json',dict(physical_s=float(world.data.time),physical_steps=world.joint.physics_steps,
        support_rows=len(rows),measured_soft_loaded_rows=sum(bool(np.any(r['soft'] & (r['fz']>1.))) for r in rows),
        stop=world.stop,error=world.error,home=world.mission.home))
    return rows


def run_query(world,out,decide=None,history='short'):
    if world.stop:
        raise ValueError(f'Support stopped at {world.data.time}: {world.stop}')
    world.branch_outputs(out)
    if decide is not None:
        world.ctl.w62_decide=lambda t,mission,mq,grf,mask: decide(world.ctl,t,mission,mq,grf,mask)
    start_j=int(world.joint.physics_steps); start=float(world.data.time)
    home=world.mission.home
    wall=time.perf_counter(); cpu=time.process_time()
    world.advance(round((world.protocol['support_s']+world.protocol['query_s'])/DT))
    world.save_trajectory()
    end=float(world.data.time)
    score=world.footprints.score(start,end,history,world.protocol)
    progress=float(world.max_x-home[0]); home_error=float(np.linalg.norm(world.data.qpos[:2]-home))
    window=end-start>=world.protocol['query_s']-1.e-7
    returned=bool(progress>=world.protocol['far_progress_min_m'] and home_error<=world.protocol['home_radius_m'])
    success=bool(world.stop is None and window and returned and score['matches'])
    why=world.stop or ('task_complete' if success else 'task_unmet')
    result=dict(**world.identity,reason=why,error=world.error,success=success,completed_query_window=bool(window),
        query_start_s=start,query_end_s=end,query_steps=int(world.joint.physics_steps)-start_j,history=score,
        progress_m=progress,home_error_m=home_error,route_returned=returned,
        absolute_work_J=world.work_j,slip_m=world.slip_m,max_vertical_force_N=world.peak_fz,
        force_tracking_MAE_N=world.force_error_sum/max(world.force_error_n,1),
        wall_s=time.perf_counter()-wall,cpu_s=time.process_time()-cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        query_decisions=sum(r['time_s']>=start-1e-8 for r in world.ctl.w62_decisions),
        query_swings=sum(r['time_s']>=start-1e-8 for r in world.ctl.applied_trajectories))
    save(world.out/'result.json',result)
    return result
