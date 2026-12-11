#!/bin/bash
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
source scripts/autodl_d57_env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PYTHONPATH" CODEX_HOOK=0
export GH_PROMPT_DISABLED=1 GIT_TERMINAL_PROMPT=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=$(git rev-parse --short=12 HEAD)
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p02x-$src" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
exec >>work/p02x/delivery.log 2>&1
if [[ "$1" == focus6 || "$1" == tail6 || "$1" == strain7 || "$1" == stride7 || "$1" == return7 || "$1" == chart7 || "$1" == seal7 ]]; then
  export P02_UPLOADS="$1"
elif [[ "$1" == base ]]; then
  export P02_UPLOADS=base
else
  python -B -m p02x.cutover
fi
exec python -B scripts/w61/lease.py --runtime "$PWD" --job p02x-fast-release-"$src" --slots 1 --cores 1 \
  --ram-gib 4 --gpu-mib 0 --scratch-gib 5 -- python -B -u -m p02x.fast_delivery serve
