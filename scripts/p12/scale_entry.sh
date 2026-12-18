#!/usr/bin/env bash
# From the D57 N or M root. Leaves the dataset, worker code and release services unchanged.
set -eo pipefail
export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 CUDA_VISIBLE_DEVICES=""
case "$1" in
    n) track=n; sourceId=0627f10af5b93795aa352f5ef420e0155ffb0380 ;;
    m) track=m; sourceId=4ffd1d9e6d932aacf62d2088e3403672cf728b97 ;;
    *) exit 2 ;;
esac
export P12_TRACK="$track"
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p04-${sourceId:0:12}" && "$(git rev-parse HEAD)" == "$sourceId" ]]
ops=/root/autodl-tmp/P12-maint-20261218
dir="$PWD/work/p04/P12${track^^}"
case "$2" in
    --status)
        if [[ -e "$dir/scale/fault.json" ]]; then cat "$dir/scale/fault.json"; exit 1; fi
        if [[ -f "$dir/scale/latest.json" && ! -f "$dir/scale/handover.json" ]]; then
            cat "$dir/scale/latest.json"
        else
            cat "$dir/latest.json"
        fi
        ;;
    --check|--start)
        # The first launch requires the original live scheduler. Never start a second instance.
        [[ ! -f "$dir/scale/launch.json" && ! -f "$dir/complete.json" ]]
        [[ "$(sha256sum "$ops/cpu_scale.py" | cut -d' ' -f1)" == 04ca71f45d020e2b64a206626a9d515209c50097c7929e803c0510d69419ef7f ]]
        source scripts/autodl_d57_env.sh
        export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        python -B "$ops/cpu_scale.py" --check
        if [[ "$2" == "--start" ]]; then
            tmux has-session -t '=p04-delivery'
            tmux new-window -d -t "p12-$track" -n cpu -c "$PWD" "exec bash $ops/scale_entry.sh $track run"
        fi
        ;;
    run)
        [[ -n "$TMUX" && ! -f "$dir/scale/launch.json" ]]
        [[ "$(sha256sum "$ops/cpu_scale.py" | cut -d' ' -f1)" == 04ca71f45d020e2b64a206626a9d515209c50097c7929e803c0510d69419ef7f ]]
        source scripts/autodl_d57_env.sh
        export PYTHONPATH="$PWD/scripts:$PYTHONPATH" NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
        exec python -B -u "$ops/cpu_scale.py" --start >>"$dir/cpu-scale.log" 2>&1
        ;;
    *) exit 2 ;;
esac
