#!/bin/bash
case "$PWD $*" in
    *MCP-RL*|*.mcp-rl-*) source /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_egress.sh || exit 69 ;;
esac
# Keep the single W62 worktree's git-object operations on first-party GitHub.
# Catalog reads with a known endpoint can use the same native HTTPS connection.
case "$PWD" in
    /root/autodl-tmp/MCP-RL-w62-publish)
        case "$1 $2" in
            "api repos/kaiwen123-yang/MCP-RL/git/"*)
                export no_proxy="${no_proxy:+$no_proxy,}api.github.com" NO_PROXY="${NO_PROXY:+$NO_PROXY,}api.github.com"
                ;;
        esac ;;
esac
if [ "$1" = api ] && [ "$2" = -H ] && [ "$3" = 'Cache-Control: no-cache' ]; then
    case "$4" in
        repos/kaiwen123-yang/MCP-RL/releases/*)
            export no_proxy="${no_proxy:+$no_proxy,}api.github.com" NO_PROXY="${NO_PROXY:+$NO_PROXY,}api.github.com"
            ;;
    esac
fi
# Consume the original same-publisher POST acknowledgement once. Other callers retain live GETs.
handoff=/root/autodl-tmp/MCP-RL-w62/work/w62/production/post-response-handoffs/$PPID.json
if [ -f "$handoff" ]; then
    case "$4" in
        repos/kaiwen123-yang/MCP-RL/releases/assets/[0-9]*)
            if [ "$1" = api ] && [ "$2" = -H ] && [ "$3" = 'Cache-Control: no-cache' ] && [ "$5" = --jq ]; then
                exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/post_response_handoff.py "$@"
            fi
            ;;
    esac
    rm -f -- "$handoff"
fi
if [ "$1" = api ] && [ "$2" = --method ] && [ "$3" = POST ] && [ "$W62_EFFECTIVE_EGRESS" = autodl-academic ]; then
    case "$4" in
        https://uploads.github.com/repos/kaiwen123-yang/MCP-RL/releases/*/assets\?name=w62-E-*)
            exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/d57_local_asset_post.py "$@"
            ;;
        https://uploads.github.com/repos/kaiwen123-yang/MCP-RL/releases/*/assets\?name=*)
            exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/official_asset_post.py "$@"
            ;;
    esac
fi
# Only W62's exact paginated asset-directory query uses the parallel reader.
if [ "$#" -eq 7 ] && [ "$1" = api ] && [ "$2" = -H ] && [ "$3" = 'Cache-Control: no-cache' ] && [ "$5" = --paginate ] && [ "$6" = --jq ]; then
    case "$4" in
        repos/kaiwen123-yang/MCP-RL/releases/*/assets\?per_page=100)
            exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/release_inventory_pass.py "$@"
            ;;
    esac
fi
if [ "$#" -eq 6 ] && [ "$1" = api ] && [ "$2" = -H ] && [ "$3" = 'Cache-Control: no-cache' ] && [ "$5" = --jq ] && [ "$6" = '{id,tag_name,html_url,target_commitish}' ]; then
    case "$4" in
        repos/kaiwen123-yang/MCP-RL/releases/[0-9]*)
            exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/release_inventory_pass.py "$@"
            ;;
    esac
fi
exec /usr/local/bin/gh "$@"

