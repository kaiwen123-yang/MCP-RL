#!/usr/bin/env bash
# D57 MPC-RL delivery is authorized only on AutoDL's official academic accelerator.
# Legacy callers may still pass a route name; no alternative service is started.
source /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_egress.sh || return 1
