"""W62 original qualification and the frozen, unchanged legacy 12-target evaluation."""
import argparse
import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace

from s1_go2_r11_policy import PolicyMaterial,PolicyStream
from s1_go2_r11_protocol import case_identity,prerequisite,stable_digest,stage
from s1_go2_r11_runtime import index_file,run
from s1_w59_geometry import mechanism_spec
from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.campaign import head
from w62.learning.collect import BASE,BASE_REL,SOURCE_REL
from w62.learning.policy import ROOT,RUN,RESULT,STUDY

HERE=Path(__file__).resolve().parent
SELF=Path(__file__).resolve()
CONFIG=ROOT/"experiments/terrain_memory/w61/learning/final-evaluator.json"
PLAN=json.loads(CONFIG.read_text())
DATA=(RUN/"final-originals").resolve()
LEDGER=RESULT/"final-evaluation"
BACKEND=ROOT/"scripts/s1_w62_e_backend.py"

def read(p):
    return json.loads(p.read_text())


def evaluation_head(method,seed,kind):
    name=head(method,seed)
    if kind in ("E30","E60","E300","E600") and method in ("Zero-actor","Fixed-B0"):
        return name+"-continuous-v2"
    return name


def ident(method,seed,version,case,kind,condition):
    return f"w62-e-final-{evaluation_head(method,seed,kind)}-v{version:03d}-{case.lower()}-{kind.lower()}-{condition.lower()}"


def native(method,seed,version,case,kind,condition):
    name=ident(method,seed,version,case,kind,condition)
    root=LEDGER/evaluation_head(method,seed,kind)
    ck=(RUN/head(method,seed)/f"policy-{version:03d}.pt").resolve()
    source_ref=f"w59-b3-{case.lower()}-original-e30-a01"
    original=read(BASE/BASE_REL/"w59/episodes"/(source_ref+"-resolved.json"))
    source=read(BASE/SOURCE_REL/"jobs"/source_ref/"execution-contract.json")
    parent=read(BASE/BASE_REL/"w56/f"/f"F-{case}-r60/job.json")
    c=copy.deepcopy(original["r12_configuration"])
    for key in ("case_key","case_identity","predecessor_attempt","control_identity"):
        c.pop(key,None)
    c["task"]["command_speed_m_s"]=.215
    c["r11_stage"]=stage(kind) if kind in ("E30","E60","E300","E600") else dict(level="mechanism_"+kind,
        duration_s=PLAN["mechanism"][kind+"_horizon_s"],task_kind="world_cell_revisit",target_cycles=23,qualification_usable=False)
    evaluation=c["r11_stage"]
    continuous=evaluation["task_kind"]=="continuous_finite"
    c["task"]["maximum_episode_s"]=evaluation["duration_s"]
    if continuous:
        c["long_mission_protocol"].update(duration_s=evaluation["duration_s"],full_round_trips=evaluation["target_circuits"],
            route_completion_deadline_s=evaluation["route_deadline_s"])
    scenario=next((s for s in PLAN["conditions"] if s["id"]==condition),None)
    mode="w62_own_qualification" if scenario is None else kind
    condition_id="nominal" if scenario is None else "w62-"+condition
    if scenario is not None:
        c["single_mission_protocol"]["formal_conditions"].append(dict(id=condition_id,initial_yaw_offset_deg=scenario["yaw_deg"],
            initial_base_linear_velocity_m_s=[0.,scenario["initial_vy_m_s"],0.],initial_base_angular_velocity_rad_s=[0.,0.,0.]))
        task=mechanism_spec("development")
        cell=scenario["target"]["world_key"]
        xy=[(n+.5)*.02 for n in cell]
        task.update(split="legacy-W61-"+condition,world_key=cell,fixed_center_m=xy,
            target_strip_x_m=[cell[0]*.02,(cell[0]+1)*.02],target_strip_y_m=[cell[1]*.02,(cell[1]+1)*.02],
            center_park_x_m=xy[0],body_reversal_x_m=[xy[0]-.4,xy[0]+.4])
        c["w57"]["mechanism"]=task
        c["w54_f"].setdefault("w62",{})["target_world_key"]=list(cell)
    c["w57"]["task_mode"]=mode
    frozen=dict(study=STUDY,method=method,learning_seed=seed,version=version,case=case,
        checkpoint=str(ck),actor_file_sha256=file_digest(ck),condition=scenario,control=("fixed" if method=="Fixed-B0" else ""))
    if scenario is not None:
        registration=ROOT/"experiments/terrain_memory/w62/learning/legacy-public-target.json"
        public=read(registration)
        if c["w54_f"]["w62"]["target_world_key"]!=public["task_to_world_key"][condition]:
            raise ValueError("Published historical task location disagrees with the registered condition")
        frozen.update(legacy_public_goal=public["identity"],public_target_world_key=list(cell),
                      public_target_xy_m=xy,registration_sha256=file_digest(registration),
                      legacy_evaluator_sha256=file_digest(SELF))
    else:
        frozen.update(original_route_evaluator="w62-e-r12-original-continuous-v2",native_evaluator_sha256=file_digest(SELF))
    c["w59"].update(learner_config=None,arm="B3",w62_final=frozen)
    c["w54_f"]["w59"]=c["w59"]
    build="W62-E-frozen-"+stable_digest([frozen,file_digest(CONFIG),file_digest(BACKEND)])[:20]
    c.update(controller_build=build,controller_artifact=build,w54_backend_source=str(BACKEND.relative_to(ROOT)),
        evaluation_workers=1,run_id="tm-s1-go2-local-readiness-r12",stage="S1R12")
    c["w54_f"]["identity"]=build
    c["w54_f"]["backend_source"]=c["w54_backend_source"]
    needed=[str(p.relative_to(ROOT)) for p in (BACKEND,SELF,CONFIG,HERE/"session.py",HERE/"policy.py",HERE/"actions.py",ROOT/"scripts/w62_common.py",ROOT/"scripts/w62_material_force.py",ROOT/"scripts/w62_reduced.py",ROOT/"scripts/w62/motion/b0.py")]
    c["w54_execution_sources"]=sorted(set(c["w54_execution_sources"]+needed))
    c["w54_execution_source_names"]=sorted(set(c["w54_execution_source_names"]+[n.removeprefix("scripts/") for n in needed if n.endswith(".py")]))
    c["outputs"]["root"]=str(root.relative_to(ROOT))
    source["w57"]=c["w57"]
    source["w59"]=c["w59"]
    source["w57_raw_root"]=str(DATA)
    source["reuse"].update(active_controller_build=build,controller_artifact=build)
    source["outputs"].update(compact_root=str(root.relative_to(ROOT)),large_root=str(RUN))
    source["learning"].update(phase_id="W62-E-frozen",stream_id="W62-E-frozen")
    source["joint_learning"]=dict(read(ROOT/source["reuse"]["runtime_physics_ppo_and_task_settings"])["joint_learning"],
        standard_target_transitions_per_stream=14737,cross_stream_wait=False)
    c["r12_contract"]=source
    c["window"]=dict(task="W62-E-frozen",execution_mode="frozen_policy_evaluation",started_unix_s=time.time(),
        run_deadline_unix_s=None,hard_deadline_unix_s=None)
    speed=PolicyStream(ROOT,"PANN_PPO_S5",parent["seed"],source,RUN/"final-cap-records"/name,training=False,checkpoint=BASE/parent["checkpoint"])
    r9=read(ROOT/"experiments/terrain_memory/s1-go2-joint.json")
    r9["pann"]["weights_path"]=str(BASE/source["resources"]["pann_weights_path"])
    material=PolicyMaterial(ROOT,r9,speed,0,c["r11_stage"]["duration_s"],full_recording=True)
    case_config=copy.deepcopy(c)
    case_config.pop("window")
    case_config.pop("r12_contract")
    identity,_=case_identity(case_config,"PANN_PPO_S5",parent["seed"],condition_id,BASE/parent["checkpoint"],speed.normalization)
    identity.update(w61_study=STUDY,frozen_actor_sha256=frozen["actor_file_sha256"],
        scenario=condition,kind="prerequisite_original" if scenario is None else kind,workers=1,
        material_source_parameters="original TM02" if scenario is None else scenario["parameters"])
    c["case_identity"]=identity
    c["case_key"]=stable_digest(identity)
    root.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    if scenario is None:
        with index_file(root,c) as ix: c["predecessor_attempt"]=prerequisite(c,ix,"formal","tm02_anchor")
    assets=BASE/"work/assets"
    args=SimpleNamespace(config=str(CONFIG.relative_to(ROOT)),stage="G1",purpose="formal",condition=condition_id,arm="F",
        mission="long" if continuous else "single",cohort=STUDY,attempt=name,workers=1,author_source=str(BASE/"work/r11-frozen/S5-r41"),
        original_robot_dir=str(assets/"go2"),original_scene=str(assets/"scene_flat.xml"),
        original_resolved=str(assets/"rigid-T1R-resolved.json"),agent_server=None)
    try:
        result=run(args,c,material)
    finally:
        speed.log.close()
        speed.learning.close()
    physical=dict(head=head(method,seed),case=case,stage=kind,condition=condition,actor_sha256=frozen["actor_file_sha256"],
        stage_status=result["stage_status"],qualification_usable=result.get("qualification_usable",scenario is None),
        case_key=c["case_key"],physical_s=result["simulation_s"],return_credit=(result.get("w62_frozen_actor") or {}).get("original_task_credit"),
        success=result.get("success"),reason=result.get("reason"),error=result.get("error"),qualification=result.get("qualification"),
        mechanism=result.get("mechanism"),raw=str(DATA/name),physical_samples=result.get("physical_samples",0),used_training_events=0)
    if scenario is None:
        physical.update(evaluator_identity=frozen["original_route_evaluator"],execution_receipt_sha256=frozen["native_evaluator_sha256"],
            issued_mission=result.get("mission"),required_roundtrips=evaluation.get("target_circuits"),
            route_deadline_s=evaluation.get("route_deadline_s"),completed_roundtrips=result.get("completed_round_trips"),
            legal_roundtrips=(result.get("stage_progress") or {}).get("legal_material_roundtrips"),first_completion_s=result.get("first_completion_s"),
            final_hold_s=(result.get("hold") or {}).get("final_stable_s"),
            mission_configuration={k:c["long_mission_protocol"][k] for k in ("duration_s","full_round_trips","route_completion_deadline_s")} if continuous else None)
    if scenario is not None:
        events=DATA/name/"events.jsonl"
        observed=set()
        if events.is_file():
            for text in events.read_text().splitlines():
                event=json.loads(text)
                tgt=event["response_context"].get("target")
                if tgt is not None:observed.add(tuple(tgt))
        physical.update(evaluator_identity=frozen["legacy_public_goal"],public_target_world_key=list(cell),
            public_target_xy_m=xy,observed_actor_target_xy_m=[list(v) for v in sorted(observed)],
            actual_public_goal_observed=tuple(xy) in observed,execution_receipt_sha256=frozen["legacy_evaluator_sha256"])
    atomic_json(root/(name+"-physical.json"),physical)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("method")
    p.add_argument("seed",type=int)
    p.add_argument("version",type=int)
    p.add_argument("case",choices=["A","B"])
    p.add_argument("stage",choices=["E30","E60","E300","E600","short","recovered"])
    p.add_argument("condition",choices=["nominal","U1","U2"])
    a=p.parse_args()
    native(a.method,a.seed,a.version,a.case,a.stage,a.condition)
