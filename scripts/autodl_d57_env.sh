#!/usr/bin/env bash
# Source this file to enter the D57 project environment; it does not start a job.
MPC_RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$MPC_RL_ROOT/work/envs/d57/bin/activate"
export PYTHONPATH="$MPC_RL_ROOT/src:$MPC_RL_ROOT/work/upstreams/mujoco_mpc/python"
unset LD_LIBRARY_PATH
case "${P13_TRACK:-}" in
    l2|j|d)
        # The frozen controller, evaluator and reclaimer use local inputs only.
        unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
        export HF_HUB_OFFLINE=1
        ;;
    *) source /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_egress.sh || return 1 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
export MUJOCO_GL=egl
cd "$MPC_RL_ROOT"
