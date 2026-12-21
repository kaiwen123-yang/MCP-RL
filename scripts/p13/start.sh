#!/usr/bin/env bash
set -eo pipefail
case "$1" in c|r|r1|g|h|l|l1|l2|j|d) export P13_TRACK="$1";; *) exit 2;; esac
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES=''
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
D="$PWD/work/p04/P13${1^^}"
T=p13-$1
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p04-$(git rev-parse HEAD | cut -c1-12)" ]]
case "$2" in
    --check) python -B -m p13.entry --check;;
    --start)
        if tmux has-session -t "=$T" 2>/dev/null; then echo "$T exists"; exit 0; fi
        [[ ! -e "$D/complete.json" ]]
        tmux has-session -t '=p04-delivery'
        python -B -m p13.entry --check
        mkdir -p "$D"
        tmux new-session -d -s "$T" -n schedule -c "$PWD" "exec bash scripts/p13/start.sh $1 controller"
        tmux new-window -d -t "$T" -n storage -c "$PWD" "exec bash scripts/p13/start.sh $1 storage"
        ;;
    controller) exec python -B -u -m p13.entry >>"$D/controller.log" 2>&1;;
    storage) exec ionice -c 3 nice -n 19 taskset -c 18 python -B -u -m p13.entry storage >>"$D/storage.log" 2>&1;;
    *) exit 2
esac
