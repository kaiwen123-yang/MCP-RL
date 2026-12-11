#!/bin/bash
# D57 only. The older publisher must be retired before this lease is submitted.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
source scripts/autodl_d57_env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PYTHONPATH" CODEX_HOOK=0
export GH_PROMPT_DISABLED=1 GIT_TERMINAL_PROMPT=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
src=$(git rev-parse --short=12 HEAD)
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p02x-$src" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
python -B - <<'END'
from p02x.release_queue import *
previous=read(POOL/'jobs'/('p02x-r2-release-'+CFG['predecessor']+'.json'))
check(previous['state']=='ended','prior L8 publisher still active')
for k in PARENTS:source(k)
END
exec python -B scripts/w61/lease.py --runtime "$PWD" --job p02x-r4-release-"$src" --slots 1 --cores 1 \
  --ram-gib 4 --gpu-mib 0 --scratch-gib 4 -- python -B -u -m p02x.release_queue serve >>work/p02x/delivery.log 2>&1
