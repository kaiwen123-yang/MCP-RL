#!/usr/bin/env bash
# In the isolated, freshly checked out P11H tree. Never operates on the V3 tmux session.
set -eo pipefail
export P11_WAKE=1 CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES=''
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
W="$PWD/work/p04"
D="$W/P11H"
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p04-$(git rev-parse HEAD | cut -c1-12)" ]]
case "$1" in
    --check)
        python -B -m p11.controller --check
        ionice -c 3 nice -n 19 taskset -c 18 python -B -m p11.health
        ;;
    --start)
        if tmux has-session -t '=p11h-closed' 2>/dev/null; then
            echo "Existing p11h-closed, leaving it in place"
            exit 0
        fi
        [[ ! -e "$D/complete.json" ]]
        tmux has-session -t '=p04-delivery'
        python -B -m p11.controller --check
        mkdir -p "$D"
        tmux new-session -d -s p11h-closed -n schedule -c "$PWD" 'exec bash scripts/p11/start_hint.sh controller'
        tmux new-window -d -t p11h-closed -n storage -c "$PWD" 'exec bash scripts/p11/start_hint.sh reclaim'
        tmux list-panes -a -F '#{session_name} #{window_name} #{pane_pid}' | grep '^p11h-closed '
        ;;
    controller)
        [[ -n "$TMUX" ]]
        exec python -B -u -m p11.controller >>"$D/controller.log" 2>&1
        ;;
    reclaim)
        [[ -n "$TMUX" ]]
        exec ionice -c 3 nice -n 19 taskset -c 18 python -B -u -m p11.storage >>"$D/reclaim.log" 2>&1
        ;;
    *)
        echo 'Use --check or --start' >&2
        exit 2
        ;;
esac
