#!/usr/bin/env bash
set -eu
base=/root/autodl-tmp/MCP-RL-w62
rev=$(git -C "$base" rev-parse HEAD)
rt="$base/work/w62/f16-runtime-${rev:0:12}"
if ! test -e "$rt/.git"; then
  git -C "$base" worktree add --quiet --detach --no-checkout "$rt" "$rev"
  git -C "$rt" sparse-checkout set --cone scripts src experiments
  git -C "$rt" checkout --quiet --detach "$rev"
fi
mkdir -p "$rt/work/r11-frozen"
for name in envs upstreams assets w56-r60 w57-m terrain-memory; do
  test -e "$rt/work/$name" || ln -s "/root/autodl-tmp/MCP-RL-w59/work/$name" "$rt/work/$name"
done
test -e "$rt/work/r11-frozen/S5-r41" || ln -s /root/autodl-tmp/MCP-RL-w59/work/r11-frozen/S5-r41 "$rt/work/r11-frozen/S5-r41"
dir="$base/work/w62/w62-f16-world-response-v2"
mkdir -p "$dir"
tmux new-session -d -s "w62-f16-${rev:0:8}" -c "$rt" "source scripts/autodl_d57_env.sh && export PYTHONPATH=$rt/scripts:$rt/scripts/w61/learning:$rt/src:$rt/work/upstreams/mujoco_mpc/python && python -u -m w62.joint.campaign manager >> $dir/dispatcher.log 2>&1"
