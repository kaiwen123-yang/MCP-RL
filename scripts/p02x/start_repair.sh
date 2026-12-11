#!/bin/bash
# From the matching detached D57 runtime. No Git mutation, no Codex hook.
set -eo pipefail
export CODEX_HOOK=0
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
series=$1
case "$series" in controls|bed|placement|recount|evaluation|contact|vector|bounded|crossing|search|early|clock|slab|balance|phase5|domain5|support5|contact5|coupling5|path5|focus6|tail6|strain7|stride7|return7|chart7|footlog7|native7|seal7) ;; *) exit 2;; esac
sha=$(git rev-parse HEAD)
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p02x-$(git rev-parse --short=12 HEAD)" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
export P02_SERIES="$series"
if [[ "$2" != --inside ]];then
  base=/root/autodl-tmp
  if tmux -L s1-p2-r2 has-session -t "=$series" 2>/dev/null; then exit 2;fi
  mkdir -p work/{envs,upstreams,assets,w56-r60,w57-m,r11-frozen,p02x}
  if [[ ! -e work/envs/d57 ]];then
    ln -s "$base/MCP-RL-p02x-develop/work/envs/d57" work/envs/d57
    for f in upstreams/mujoco_mpc assets/B_random1000--ideal-potentials.npz w56-r60/columns.so w57-m/material.so;do
      ln -s "$(readlink -e "$base/MCP-RL-p01-runtime/work/$f")" "work/$f"
    done
    ln -s "$base/MCP-RL-w42/work/r11-frozen/S5-r41" work/r11-frozen/S5-r41
    ln -s "$base/MCP-RL-w55-f/work/terrain-memory" work/terrain-memory
    cp -n experiments/terrain_memory/p02x/consumers.json work/p02x/
  fi
  source scripts/autodl_d57_env.sh
  export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
  python -B -m p02x.resident check >work/p02x/registered.json
  python -B - <<'PY'
import graphlib,collections
from p02x.resident import *
from p02x.storage import check
t=graph()
check(read(DATA/'registered.json')['tasks']==t,'registration')
check(all(set(v['gate'])<=set(v['after'])<=t.keys() for v in t.values()),'dependencies')
list(graphlib.TopologicalSorter({k:v['after'] for k,v in t.items()}).static_order())
h=digest(dict(sha=head(),tasks=t,**FLAGS))
print(head(),h,collections.Counter(v['lane'] for v in t.values()))
if not (DATA/'state.json').exists():
    check(not list((POOL/'jobs').glob('p02x-'+h[:12]+'-*.json')),'unresolved submission')
PY
  if [[ "$series" == controls && ! -e work/p02x/owner.json ]];then
    python -B -m p02x.turns
  fi
  if [[ "$series" == early && ! -e work/p02x/handoff.json ]];then
    python -B -m p02x.early claim
  fi
  if [[ "$series" == focus6 && ! -e work/p02x/owned.json ]];then
    python -B -m p02x.focus claim
  fi
  env -i HOME=/root PATH=/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin TERM=xterm-256color LANG=C.UTF-8 \
   tmux -L s1-p2-r2 new-session -d -s "$series" -c "$PWD" -e CODEX_HOOK=0 -e "P02_SOURCE=$sha" bash "$PWD/scripts/p02x/start_repair.sh" "$series" --inside
  exit
fi
exec >>work/p02x/runner.log 2>&1
[[ -n "$TMUX" && "$P02_SOURCE" == "$sha" ]]
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python -B -u -m p02x.resident serve
