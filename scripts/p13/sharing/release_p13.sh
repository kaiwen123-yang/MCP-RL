#!/usr/bin/env bash
set -eo pipefail
export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/work/upstreams/mujoco_mpc/python"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
[[ -n "$TMUX" && "$PWD" == /root/autodl-tmp/MCP-RL-p04-632c42d6f6f8 ]]
[[ "$(git rev-parse HEAD)" == 632c42d6f6f829c91ab4f7403d98e3a054d580bd && -z "$(git status --porcelain --untracked-files=no)" ]]
dir=/root/autodl-tmp/P04-release-20261212-d57
script=/root/autodl-tmp/P13-maint-20261221/p13_release_recovery.py
echo "39b0812d59fb777de5215087968eef0022d916f833d0502cf5339533aeb90456  $script" | sha256sum -c -
if [[ "$1" == "--transfer" ]]; then
    [[ "$(tmux display-message -p -t p04-delivery:release '#{pane_pid}')" == 7992 ]]
    [[ "$(readlink -f /proc/7992/cwd)" == "$PWD" && "$(readlink -f /proc/7992/fd/3)" == "$dir/writer.lock" ]]
    [[ "$(tr '\0' ' ' </proc/7992/cmdline)" == "work/envs/d57/bin/python -B -u -m p13.publisher " ]]
    marker="$dir/retire-${PWD##*/}"
    (set -C; echo "$$" > "$marker")
    while [[ -d /proc/7992 ]]; do sleep 1; done
    [[ "$(cat "$marker")" == "$$" ]]
    unlink "$marker"
    tmux rename-window -t "$TMUX_PANE" release
fi
exec work/envs/d57/bin/python -B -u "$script" >>work/p04/release.log 2>&1
