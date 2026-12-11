#!/bin/bash
set -eo pipefail
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -B scripts/w61/lease.py --runtime "$PWD" --job p02x-tail-cpus-$(git rev-parse --short=12 HEAD) --slots 2 --cores 2 --ram-gib 1 --scratch-gib 1 --gpu-mib 0 -- python -B -u -m p02x.tail_cpu >>work/p02x/loan.log 2>&1
