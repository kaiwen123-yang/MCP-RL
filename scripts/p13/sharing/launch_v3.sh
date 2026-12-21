#!/usr/bin/env bash
set -eo pipefail
case "$1" in
    l2) rev=632c42d6f6f829c91ab4f7403d98e3a054d580bd;;
    j|d) rev=13094c84189d3250c129b7527944b879a3ddd224;;
    *) exit 2;;
esac
tag="$1"
pid="$2"
ops=/root/autodl-tmp/P13-maint-20261221
cd "/root/autodl-tmp/MCP-RL-p04-${rev:0:12}"
[[ "$(git rev-parse HEAD)" == "$rev" ]]
[[ "$(sha256sum "$ops/share_v3.py" | cut -d' ' -f1)" == "e7c73760d728f9dfb16eb93c684a52252effabfd0e1d9438e29ef2d921cf5f20" ]]
set -eo pipefail
export P13_TRACK=$tag CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES=''
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
T=p13-$tag
D="$PWD/work/p04/P13${tag^^}"
tmux has-session -t '=p04-delivery'
tmux has-session -t "=$T"
case "$3" in
    --start)
        [[ ! -e "$D/sharing/transfer-v3.json" ]]
        if tmux list-windows -t "=$T" -F '#W' |grep -qx 'concurrent'; then echo 'already present'; exit 0; fi
        python -B "$ops/share_v3.py" --check "$tag" "$pid"
        tmux new-window -d -t "=$T" -n concurrent -c "$PWD" "exec bash '$ops/launch_v3.sh' '$tag' '$pid' run >>'$D/concurrent-controller.log' 2>&1"
        ;;
    run)
        exec python -B -u "$ops/share_v3.py" --takeover "$tag" "$pid";;
    *) exit 2;;
esac
