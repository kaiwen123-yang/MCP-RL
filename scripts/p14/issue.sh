#!/bin/bash
set -eo pipefail
umask 077
source scripts/p14/env.sh
job=$1; cores=$2; ram=$3; gpu=$4; scratch=$5; shift 5
[[ "$(git rev-parse HEAD)" == "$P04_SHA" && -z "$(git status --porcelain --untracked-files=no)" ]]
[[ "$job" == P04-dev-PX14* && ! -e "$W61_POOL/jobs/$job.json" ]]
(set -C; echo "$P04_SHA" > "work/p04/$job.issued")
exec >> "work/p04/$job.log" 2>&1
exec python -B scripts/w61/lease.py --runtime "$PWD" --job "$job" --slots 1 --cores "$cores" --ram-gib "$ram" --gpu-mib "$gpu" --scratch-gib "$scratch" -- python -B -u -m "$@"
