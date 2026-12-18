#!/bin/bash
set -eo pipefail
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMEXPR_NUM_THREADS=1
export W61_POOL=/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool
job=$1; cores=$2; ram=$3; gpu=$4; scratch=$5; shift 5
[[ "$(git rev-parse HEAD)" == "$P04_SHA" && -z "$(git status --porcelain --untracked-files=no)" ]]
[[ "$job" == P04-dev-PX13* && ! -e "$W61_POOL/jobs/$job.json" ]]
export P11_WAKE=1
mkdir -p work/p04
(set -C; echo "$P04_SHA" > "work/p04/$job.issued")
exec >> "work/p04/$job.log" 2>&1
slots=$cores
[[ "$cores" -le 2 ]]
exec python -B scripts/w61/lease.py --runtime "$PWD" --job "$job" --slots "$slots" --cores "$cores" --ram-gib "$ram" --gpu-mib "$gpu" --scratch-gib "$scratch" -- python -B -u -m "$@"
