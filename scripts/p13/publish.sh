#!/usr/bin/env bash
set -eo pipefail
export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD/src:$PWD/work/upstreams/mujoco_mpc/python"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
[[ "$PWD" == "/root/autodl-tmp/MCP-RL-p04-$(git rev-parse HEAD | cut -c1-12)" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
exec work/envs/d57/bin/python -B -u -m p13.publisher "$@"
