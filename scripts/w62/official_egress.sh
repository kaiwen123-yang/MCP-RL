# Source only for MPC-RL external network operations. Never select a personal/PC proxy.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY no_proxy NO_PROXY
if ! source /etc/network_turbo >/dev/null || [ -z "${https_proxy:-}" ]; then
    echo 'MPC-RL: official AutoDL academic network unavailable; external request not sent.' >&2
    return 1
fi
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export no_proxy=localhost,127.0.0.1,::1 NO_PROXY=localhost,127.0.0.1,::1
export W62_EFFECTIVE_EGRESS=autodl-academic
# The pinned H discovery supervisor predates the project's CLI directory in PATH.
if [[ "$0" == w62-release && "$PWD" == /root/autodl-tmp/MCP-RL-w62-control ]]; then
    mapfile -d '' -t w62_request_owner < "/proc/$PPID/cmdline"
    if [[ "${#w62_request_owner[@]}" == 3 && "${w62_request_owner[1]}" == -u && "${w62_request_owner[2]}" == /root/autodl-tmp/.mcp-rl-w62-closed-20261130/runtimes/9ad2704d99739d535e6c075270457630f6371464/closed.py ]]; then
        export PATH="/root/autodl-tmp/MCP-RL/work/envs/d57/bin:$PATH"
    fi
    unset w62_request_owner
fi

# The W62 integrator can start outside the project virtual environment. Let its
# stock gh keep fast-forward and object requests on the tested native TLS path.
if [ "$PWD" = /root/autodl-tmp/MCP-RL-w62-publish ]; then
    export no_proxy="$no_proxy,api.github.com,github.com" NO_PROXY="$NO_PROXY,api.github.com,github.com"
fi
