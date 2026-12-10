#!/usr/bin/env bash
# One tmux server per phase, pinned worktree. No watchdog or wall-time cut-off.
set -eo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
mode=$1
case "$mode" in check|beds|d57) ;; *) echo 'use check, beds or d57' >&2; exit 2 ;; esac
sock="s1-p01-$mode"
if [[ "$2" == --foreground && "$mode" != d57 ]]; then
    mkdir -p "work/p01/$mode"
    export P01_COMMIT="$(git rev-parse HEAD)"
elif [[ "$2" != --inside ]]; then
    mkdir -p "work/p01/$mode"
    export P01_COMMIT="$(git rev-parse HEAD)"
    tmux -L "$sock" new-session -d -s "$sock" -c "$PWD" bash "$PWD/scripts/p01/launch.sh" "$mode" --inside
    echo "tmux -L $sock attach -t $sock"
    echo "work/p01/$mode/runner.log"
    exit 0
fi
exec >>"work/p01/$mode/runner.log" 2>&1
trap 'rc=$?; printf "launcher_exit=%s\n" "$rc"' EXIT
[[ "$P01_COMMIT" == "$(git rev-parse HEAD)" ]]
[[ -n "$TMUX" || ( "$2" == --foreground && "$mode" != d57 ) ]]
if [[ "$mode" == d57 ]]; then
    source scripts/autodl_d57_env.sh
    export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
else
    export PYTHONPATH="$PWD/scripts:$PWD/src:$PYTHONPATH"
    export MUJOCO_GL=disable
fi
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GIT_TERMINAL_PROMPT=0 GH_PROMPT_DISABLED=1 PYTHONDONTWRITEBYTECODE=1
python -B -u -m p01.runner "$mode"
