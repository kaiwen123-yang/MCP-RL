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
[[ "$(sha256sum "$ops/share.py" | cut -d' ' -f1)" == "33b8cf648e4932f9f48e4d1d4b6f8b29e69fbf6cd1c2bf2d032a3703dfb43c63" ]]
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
        [[ ! -e "$D/sharing/transfer.json" ]]
        if tmux list-windows -t "=$T" -F '#W' |grep -qx 'sharing'; then echo 'already present'; exit 0; fi
        python -B "$ops/share.py" --check "$tag" "$pid"
        tmux new-window -d -t "=$T" -n sharing -c "$PWD" "exec bash '$ops/launch.sh' '$tag' '$pid' run >>'$D/sharing-controller.log' 2>&1"
        ;;
    run)
        exec python -B -u "$ops/share.py" --takeover "$tag" "$pid";;
    *) exit 2;;
esac
