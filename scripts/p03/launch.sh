#!/bin/bash
set -eo pipefail
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMEXPR_NUM_THREADS=1
export W61_POOL=/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool
job=$1; cores=$2; ram=$3; gpu=$4; scratch=$5; shift 5
[[ "$(git rev-parse HEAD)" == "$P03_SHA" && -z "$(git status --porcelain --untracked-files=no)" ]]
[[ "$job" == P03-dev-* && ! -e "$W61_POOL/jobs/$job.json" ]]
mkdir -p work/p03
(set -C; echo "$P03_SHA" > "work/p03/$job.issued")
exec >> "work/p03/$job.log" 2>&1
slots=$(((cores+2)/3))
python -B scripts/w61/lease.py --runtime "$PWD" --job "$job" --slots "$slots" --cores "$cores" --ram-gib "$ram" --gpu-mib "$gpu" --scratch-gib "$scratch" -- python -B -u -m "$@"
