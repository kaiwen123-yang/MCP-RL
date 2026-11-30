"""Record an immutable X, B0, materials, evaluator and learning runtime before first formal sampling."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import mujoco
import osqp
import torch

from s1_w59_learner_critic import atomic_json,file_digest
from w62.learning.policy import CONFIG,ROOT,RUN,RESULT,SPEC,STUDY
from w62.learning.collect import BASE,BASE_REL,SOURCE_REL

XSOURCES=["scripts/w62_common.py","scripts/w62_material_force.py","scripts/w62_reduced.py"]


def parse(path):
    return json.loads(path.read_text())


def freeze(x_directory,development):
    evidence=parse(development)
    if evidence["status"]!="interface_observed":
        raise ValueError("B0 event-mode development observations incomplete")
    runtime=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if evidence["runtime"]!=runtime:
        raise ValueError("B0 evidence belongs to another runtime")
    fingerprint={name:file_digest(ROOT/name) for name in XSOURCES}
    availability={}
    inputs={}
    for case in ("A","B"):
        contract=next(x_directory.glob(f"*-{case.lower()}-e30-contract.json"))
        source=parse(contract)
        if source["w62"]["controller"]!="c0" or any(source["w57_execution_sources"][k]!=v for k,v in fingerprint.items()):
            raise ValueError("Qualification and collector common controller source digests differ")
        prefix=contract.name.removesuffix("-e30-contract.json")
        raw={}
        for stage in ("e30","e60"):
            p=x_directory/"episodes"/f"{prefix}-{stage}.json"
            if not p.exists():
                return None
            r=parse(p)
            raw[stage]=dict(path=str(p),sha256=file_digest(p),status=r["stage_status"],case_key=r["case_key"],sim_s=r["simulation_s"])
            if r["stage_status"]!="passed":
                atomic_json(RESULT/"admission.json",dict(status="blocked_common_qualification",case=case,required=stage,
                    evidence=raw[stage],formal_distinct_used=0))
                return False
        if raw["e30"]["case_key"]!=raw["e60"]["case_key"]:
            raise ValueError("Qualification stages differ in case identity")
        availability[case]=raw
        ref=f"w59-b3-{case.lower()}-original-e30-a01"
        parent=parse(BASE/BASE_REL/"w56/f"/f"F-{case}-r60/job.json")
        original=BASE/SOURCE_REL/"jobs"/ref/"execution-contract.json"
        archived=parse(original)
        ck=BASE/parent["checkpoint"]
        inputs[case]=dict(frozen_cap=str(ck),cap_sha256=file_digest(ck),normalizer_sha256=parent["normalization_sha256"],
            reference_contract_sha256=file_digest(original),source=ref,
            nominal_material_weights_sha256=file_digest(BASE/archived["resources"]["pann_weights_path"]),
            model_sha256=file_digest(BASE/SOURCE_REL/ref/"model/G1-project-go2.xml"))
    paths=[CONFIG,ROOT/"scripts/s1_w62_e_backend.py",ROOT/"scripts/w62/motion/b0.py",
        ROOT/"experiments/terrain_memory/w61/learning/final-evaluator.json",*sorted(CONFIG.parent.glob("*")),
        *sorted((ROOT/"scripts/w62/learning").glob("*.py"))]
    raw_names=subprocess.check_output(["git","ls-files","experiments/terrain_memory/w62","scripts/w62/motion"],cwd=ROOT,text=True).splitlines()
    paths += [ROOT/n for n in raw_names]
    record=dict(study=STUDY,status="formal_interface_frozen",runtime=runtime,root=str(ROOT),config_sha256=file_digest(CONFIG),
        sources={str(p.relative_to(ROOT)):file_digest(p) for p in paths if p.is_file()},X_sources=fingerprint,X=availability,
        B0_development=dict(path=str(development),sha256=file_digest(development)),physical_inputs=inputs,
        software=dict(torch=torch.__version__,mujoco=mujoco.__version__,osqp=osqp.__version__),
        physics_dt_s=SPEC["physics_s"],control_dt_s=SPEC["control_s"],atomic_slots=2,explicit_native_workers_per_collector=1,
        planned_distinct_training=SPEC["planned_distinct_training_events"],initial_distinct_used=0,
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    atomic_json(RUN/"formal-freeze.json",record)
    atomic_json(RESULT/"formal-freeze.json",record)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("x_results",type=Path)
    p.add_argument("development",type=Path)
    a=p.parse_args()
    while not (RUN/"formal-freeze.json").is_file():
        if a.development.exists():
            outcome=freeze(a.x_results,a.development)
            if outcome is True:
                break
            if outcome is False:
                raise SystemExit(3)
        time.sleep(30)

