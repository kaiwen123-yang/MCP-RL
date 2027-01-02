#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source scripts/p14/env.sh
case "$1" in a|b|r|t|u|v|e|f|g|i|j|k|l|m|n|n2|o|p|p2|s|p3|q|y|s2|z|x|x2|p4|q2|x3|p5|z2|s3|a2|s4|j2|b2|c2|v2|v3|z3|v4|z4|v5|j3|d2|d3|g2|w2|g3|w3|w4|d4|e4|j4|b4|d5|w5|z5|e5|t4|l4|g4|e6|h4|a5|d6|u5|k5|h5|c6|k6|u6|k7|b5|t5|h7|k8|j8|r8|v8|m8|n8|o8|p8|q8|r9|t9) export P14_LANE="$1";; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=''
export P14_CPU_WORKERS="${2:-12}"
[[ $P14_CPU_WORKERS =~ ^[0-9]+$ && $P14_CPU_WORKERS -gt 0 && $P14_CPU_WORKERS -le 16 ]]
tmux has-session -t '=p04-delivery'
name="p14-$1"
D="work/p04/P14${1^^}"
epoch=${P14_EPOCH:-0}
[[ $epoch =~ ^[0-9]+$ ]]
if ((epoch));then D="$D-$(printf 'e%03d' "$epoch")";fi
mkdir -p "$D"
[[ ! -e "$D/complete.json" ]]
! tmux has-session -t "=$name" 2>/dev/null || exit 3
python -B -m p14.queue --check
rev=$(git rev-parse HEAD)
launch="source scripts/p14/env.sh; export P14_EPOCH=$epoch P04_SHA=$rev CUDA_VISIBLE_DEVICES='' P14_LANE=$1 P14_CPU_WORKERS=$P14_CPU_WORKERS; exec python -B -u -m p14.queue"
tmux new-session -d -s "$name" -n controller -c "$PWD" "$launch >> $D/controller.log 2>&1"
tmux new-window -d -t "$name" -n storage -c "$PWD" "$launch storage >> $D/storage.log 2>&1"
if [[ "$1" == g || "$1" == i || "$1" == j || "$1" == k || "$1" == l || "$1" == m || "$1" == n || "$1" == n2 || "$1" == o || "$1" == p || "$1" == p2 || "$1" == s || "$1" == p3 || "$1" == q || "$1" == y || "$1" == s2 || "$1" == z || "$1" == x || "$1" == x2 || "$1" == p4 || "$1" == q2 || "$1" == x3 || "$1" == p5 || "$1" == z2 || "$1" == s3 || "$1" == a2 || "$1" == s4 || "$1" == j2 || "$1" == b2 || "$1" == c2 || "$1" == v2 || "$1" == v3 || "$1" == z3 || "$1" == v4 || "$1" == z4 || "$1" == v5 || "$1" == j3 || "$1" == d2 || "$1" == d3 || "$1" == g2 || "$1" == w2 || "$1" == g3 || "$1" == w3 || "$1" == w4 || "$1" == d4 || "$1" == e4 || "$1" == j4 || "$1" == b4 || "$1" == d5 || "$1" == w5 || "$1" == z5 || "$1" == e5 || "$1" == t4 || "$1" == l4 || "$1" == g4 || "$1" == e6 || "$1" == h4 || "$1" == a5 || "$1" == d6 || "$1" == u5 || "$1" == k5 || "$1" == h5 || "$1" == c6 || "$1" == k6 || "$1" == u6 || "$1" == k7 || "$1" == b5 || "$1" == t5 || "$1" == h7 || "$1" == k8 || "$1" == j8 || "$1" == r8 || "$1" == v8 || "$1" == m8 || "$1" == n8 || "$1" == o8 || "$1" == p8 || "$1" == q8 || "$1" == r9 || "$1" == t9 ]]; then
    tmux new-window -d -t "$name" -n collection -c "$PWD" "source scripts/p14/env.sh; export P14_EPOCH=$epoch CUDA_VISIBLE_DEVICES='' P14_LANE=$1; exec nice -n 15 python -B -u -m p14.s6_publication >> $D/collection.log 2>&1"
fi
