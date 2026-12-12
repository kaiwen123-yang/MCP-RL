#!/bin/bash
# One GPU lane, ABBA order. A failed arm cannot remove the others.
set -uo pipefail
for entry in straight-7311 speed-7311 speed-7312 straight-7312; do
    job="P03-dev-E02-$entry"
    if [[ -f "work/p03/$job.issued" ]]; then
        echo "$job already issued, skipped"
        continue
    fi
    bash scripts/p03/launch.sh "$job" 2 6 31568 2 p03.rigid "${entry%-*}" "${entry#*-}"
    echo "$job rc=$?"
done
