#!/bin/bash
# Run once in the detached, frozen runtime. All referenced assets remain read-only.
set -eo pipefail
base=/root/autodl-tmp
sha=$(git rev-parse HEAD)
[[ "$PWD" == "$base/MCP-RL-p02x-${sha:0:12}" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
p01=$base/MCP-RL-p01-runtime
dev=$base/MCP-RL-p02x-develop
mkdir -p work/{envs,upstreams,assets,w56-r60,w57-m,r11-frozen,p02x}
ln -s "$dev/work/envs/d57" work/envs/d57
for name in upstreams/mujoco_mpc assets/B_random1000--ideal-potentials.npz w56-r60/columns.so w57-m/material.so; do
  ln -s "$(readlink -e "$p01/work/$name")" "work/$name"
done
ln -s "$base/MCP-RL-w42/work/r11-frozen/S5-r41" work/r11-frozen/S5-r41
ln -s "$base/MCP-RL-w55-f/work/terrain-memory" work/terrain-memory
cp -n experiments/terrain_memory/p02x/consumers.json work/p02x/consumers.json
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s scripts/p02x -t scripts -p 'test_*.py' 2>&1 | tee work/p02x/test.log
python -B -m p02x.material_fit | tee work/p02x/fit-self.json
python -B -m p02x.ladder check >work/p02x/predecessors.json
export P02_SERIES=follow
python -B -m p02x.resident check >work/p02x/registration.json
python -B - <<'PY'
from p02x.resident import DATA,read,POOL,head,graph,digest,FLAGS
from w61.lease import current_capacity
from collections import Counter
import shutil,numpy,scipy,threadpoolctl,sklearn,warp,mujoco
g=graph();doc=dict(sha=head(),tasks=g,**FLAGS)
assert read(DATA/'registration.json')['tasks']==g and read(DATA/'predecessors.json')['passed']
assert not list((POOL/'jobs').glob('p02x-'+digest(doc)[:12]+'-*.json'))
assert warp.__version__=='1.20.0' and mujoco.__version__=='3.2.3' and shutil.which('lsof')
print(head(),digest(doc),current_capacity(),Counter(x['lane'] for x in g.values()))
PY
