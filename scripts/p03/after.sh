#!/bin/bash
# Hold no compute lease while a predecessor still owns its W61 ticket.
set -eo pipefail
source scripts/autodl_d57_env.sh
export CODEX_HOOK=0
ticket=/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs/$1.json
shift
python -B - "$ticket" <<'PY'
import sys,time,json
from pathlib import Path
p=Path(sys.argv[1])
while True:
    d=json.loads(p.read_bytes())
    if d['state']=='ended':break
    if d['state'] not in ('waiting','running') or not Path(f"/proc/{d['owner_pid']}").exists():
        raise RuntimeError('predecessor lease must be reconciled')
    time.sleep(30)
PY
exec bash scripts/p03/launch.sh "$@"
