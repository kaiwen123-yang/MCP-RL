#!/usr/bin/env bash
set -eu
owner=$(git rev-parse --show-toplevel)
base=/root/autodl-tmp/MCP-RL-w62
rev=$(git -C "$owner" rev-parse HEAD)
rt="$base/work/w62/f16-runtime-${rev:0:12}"
if ! test -e "$rt/.git"; then
 git -C "$owner" worktree add --quiet --detach --no-checkout "$rt" "$rev"
 git -C "$rt" sparse-checkout set --cone scripts src experiments
 git -C "$rt" checkout --quiet --detach "$rev"
fi
mkdir -p "$rt/work/r11-frozen"
for n in envs upstreams assets w56-r60 w57-m terrain-memory; do
 test -e "$rt/work/$n" || ln -s "/root/autodl-tmp/MCP-RL-w59/work/$n" "$rt/work/$n"
done
test -e "$rt/work/r11-frozen/S5-r41" || ln -s /root/autodl-tmp/MCP-RL-w59/work/r11-frozen/S5-r41 "$rt/work/r11-frozen/S5-r41"
config=f16-v4.json
id=$("$rt/work/envs/d57/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"])' "$rt/experiments/terrain_memory/w62/joint/$config")
dir="$base/work/w62/$id"
mkdir -p "$dir"
name="w62-f16-mixed-${rev:0:8}"
if ! tmux has-session -t "=$name" 2>/dev/null; then
 tmux new-session -d -s "$name" -c "$rt" "source scripts/autodl_d57_env.sh && export PYTHONPATH=$rt/scripts:$rt/scripts/w61/learning:$rt/src:$rt/work/upstreams/mujoco_mpc/python W62_F_CONFIG=$config && exec python -u -m w62.joint.campaign manager >> $dir/dispatcher.log 2>&1"
fi
echo "$name $rt $dir"
