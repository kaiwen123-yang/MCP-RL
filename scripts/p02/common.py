"""P02 read-only inputs. No world, policy or scheduler entry point."""
import json
from pathlib import Path
from p01.protocol import ROOT, R, sha, read, require

CFG = ROOT/'experiments/terrain_memory/p02/offline.json'
PLAN = read(CFG)
OUT = ROOT/'results/terrain_memory/p02/offline-20261210'
JOBS = ROOT.parent/'MCP-RL-w63/work/w63/jobs'


def publish(name, module, **values):
    OUT.mkdir(parents=True,exist_ok=True)
    doc = dict(source_sha256=sha(Path(module)),registration_sha256=sha(CFG),
               new_physics_steps=0,new_model_steps=0,training_updates=0,admitted_to_robot=False,**values)
    (OUT/(name+'.json')).write_text(json.dumps(doc,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    print(json.dumps(doc['summary'],ensure_ascii=False,allow_nan=False),flush=True)
