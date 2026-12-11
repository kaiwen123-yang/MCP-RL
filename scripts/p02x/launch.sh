#!/usr/bin/env bash
set -eo pipefail
export CODEX_HOOK=0
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
socket=s1-p2-stable
if [[ "${1:-}" != --inside ]]; then
  [[ "$PWD" == /root/autodl-tmp/MCP-RL-p02x-* ]]
  [[ -z "$(git status --porcelain --untracked-files=no)" ]]
  [[ -f work/envs/d57/bin/activate ]]
  [[ -f /root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/capacity.json ]]
  mkdir -p work/p02x
  if [[ ! -e work/p02x/consumers.json ]]; then
    cp -n experiments/terrain_memory/p02x/consumers.json work/p02x/consumers.json
  fi
  if tmux -L "$socket" has-session -t p02x 2>/dev/null; then
    echo 'Existing p02x session, use tmux -L s1-p2 attach -t p02x'
    exit 2
  fi
  env -i HOME="$HOME" PATH="/usr/local/bin:/usr/bin:/bin:/root/miniconda3/bin:/usr/local/cuda/bin" LANG=C.UTF-8 LC_ALL=C.UTF-8 TERM=xterm-256color CUDA_VISIBLE_DEVICES=0 \
    tmux -L "$socket" new-session -d -s p02x -c "$PWD" -e "CODEX_HOOK=0" -e "P02_SOURCE=$(git rev-parse HEAD)" bash "$PWD/scripts/p02x/launch.sh" --inside
  printf '%s\n' 'Check work/p02x/runner.log, work/p02x/state.json and W61 grants before claiming dispatch.'
  exit
fi
exec >>work/p02x/runner.log 2>&1
[[ -n "$TMUX" && "$P02_SOURCE" == "$(git rev-parse HEAD)" ]]
source scripts/autodl_d57_env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1
unset PYTHONOPTIMIZE
python -B -m unittest discover -s scripts/p02x -t scripts -p 'test_*.py'
export P02_SERIES=follow
exec python -B -u -m p02x.resident serve
