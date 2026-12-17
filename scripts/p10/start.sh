#!/usr/bin/env bash
# In the isolated, freshly checked out P10 tree. Never operates on the V3 tmux session.
set -eo pipefail
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES=''
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
W="$PWD/work/p04"
D="$W/P10"
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p04-$(git rev-parse HEAD | cut -c1-12)" ]]
case "$1" in
    --check)
        python -B -m p10.controller --check
        ionice -c 3 nice -n 19 taskset -c 18 python -B -m p10.control_health
        ;;
    --start)
        if tmux has-session -t '=p10-parallel' 2>/dev/null; then
            echo "Existing p10-parallel, leaving it in place"
            exit 0
        fi
        [[ ! -e "$D/complete.json" ]]
        tmux has-session -t '=p04-delivery'
        python -B -m p10.controller --check
        mkdir -p "$D"
        tmux new-session -d -s p10-parallel -n schedule -c "$PWD" 'exec bash scripts/p10/start.sh controller'
        tmux new-window -d -t p10-parallel -n storage -c "$PWD" 'exec bash scripts/p10/start.sh reclaim'
        tmux list-panes -a -F '#{session_name} #{window_name} #{pane_pid}' | grep '^p10-parallel '
        ;;
    controller)
        [[ -n "$TMUX" ]]
        exec python -B -u -m p10.controller >>"$D/controller.log" 2>&1
        ;;
    reclaim)
        [[ -n "$TMUX" ]]
        exec ionice -c 3 nice -n 19 taskset -c 18 python -B -u -m p10.reclaim >>"$D/reclaim.log" 2>&1
        ;;
    *)
        echo 'Use --check or --start' >&2
        exit 2
        ;;
esac
