#!/bin/bash
if [ "$PWD" = /root/autodl-tmp/MCP-RL-w62-publish ]; then
    for arg in "$@"; do
        case "$arg" in
            push|fetch|ls-remote)
                export NO_PROXY="${NO_PROXY:+$NO_PROXY,}github.com" no_proxy="${no_proxy:+$no_proxy,}github.com"
                exec /usr/bin/git -c http.https://github.com/.proxy= -c remote.origin.proxy= "$@"
                ;;
        esac
    done
fi
case "$PWD $*" in
    *MCP-RL*|*.mcp-rl-*)
        for arg in "$@"; do
            case "$arg" in
                push|fetch|pull|clone|ls-remote)
                    source /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_egress.sh || exit 69
                    i=${GIT_CONFIG_COUNT:-0}
                    export "GIT_CONFIG_KEY_$i=http.https://github.com/.proxy" "GIT_CONFIG_VALUE_$i=$https_proxy"
                    i=$((i+1))
                    export "GIT_CONFIG_KEY_$i=remote.origin.proxy" "GIT_CONFIG_VALUE_$i=$https_proxy" "GIT_CONFIG_COUNT=$((i+1))"
                    break ;;
            esac
        done ;;
esac
exec /usr/bin/git "$@"
