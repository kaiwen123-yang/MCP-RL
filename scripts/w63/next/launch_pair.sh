set -e
source scripts/autodl_d57_env.sh >/dev/null
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
job="next-b1-timed-${1#rv3-value-}"
mkdir -p "work/w63/jobs/$job"
exec python -B -u scripts/w61/lease.py --runtime "$PWD" --job "w63-$job" --slots 2 --cores 2 --ram-gib 8 --gpu-mib 0 --scratch-gib 4 -- python -B -u -m w63.next.b1_pair "$1" >"work/w63/jobs/$job/runner.log" 2>&1
