#!/bin/bash
set -eo pipefail
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMEXPR_NUM_THREADS=1
[[ -n "$TMUX" && "$(git rev-parse HEAD)" == "$2" && -z "$(git status --porcelain --untracked-files=no)" ]]
exec python -B -u -m p07j.queue "$1" >> "work/p04/p07j-$1.log" 2>&1
