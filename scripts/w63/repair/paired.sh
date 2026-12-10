#!/usr/bin/env bash
set -e
source scripts/autodl_d57_env.sh >/dev/null
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 W63_REPAIR_SOURCE="$3"
exec python -B -u scripts/w61/lease.py --runtime "$PWD" --job "w63-$2" --slots 2 --cores 2 --ram-gib 9 --gpu-mib 0 --scratch-gib 6 -- python -B -u -m w63.repair.branch "$1" >"work/w63/jobs/$2/runner.log" 2>&1
