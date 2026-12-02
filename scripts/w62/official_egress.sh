# Source only for MPC-RL external network operations. Never select a personal/PC proxy.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY no_proxy NO_PROXY
if ! source /etc/network_turbo >/dev/null || [ -z "${https_proxy:-}" ]; then
    echo 'MPC-RL: official AutoDL academic network unavailable; external request not sent.' >&2
    return 1
fi
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1
export W62_EFFECTIVE_EGRESS=autodl-academic
