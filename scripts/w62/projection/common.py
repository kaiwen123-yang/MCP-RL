import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
FROOT=Path('/root/autodl-tmp/MCP-RL-w62/work/w62/w62-f16-world-response-v4')
OWNER=Path('/root/autodl-tmp/MCP-RL-w62-gpu-projection')
WORK=OWNER/'work/w62/gpu-projection'
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/gpu-projection')
CONF=ROOT/'experiments/terrain_memory/w62/projection/cf-batched-rhs.json'
CFG=json.loads(CONF.read_text())
RID='tm-s1-go2-local-readiness-r12'
BASE=Path('/root/autodl-tmp/MCP-RL-w59')
TAU=np.asarray(json.loads((ROOT/'experiments/terrain_memory/w61/material/family-v1.json').read_text())
               .get('tau_s',[]))

def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.writing')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+'\n')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
