#!/bin/sh
# Only W62's exact paginated asset-directory query uses the parallel reader.
if [ "$#" -eq 7 ] && [ "$1" = api ] && [ "$2" = -H ] && [ "$3" = 'Cache-Control: no-cache' ] && [ "$5" = --paginate ] && [ "$6" = --jq ]; then
    case "$4" in
        repos/kaiwen123-yang/MCP-RL/releases/*/assets\?per_page=100)
            exec /root/autodl-tmp/MCP-RL/work/envs/d57/bin/python /root/autodl-tmp/MCP-RL-w62/scripts/w62/release_asset_pages.py "$@"
            ;;
    esac
fi
exec /usr/local/bin/gh "$@"

