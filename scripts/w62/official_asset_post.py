"""Record the effective official D57 egress for accepted GitHub Release uploads."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


def main(args):
    if os.environ.get('W62_EFFECTIVE_EGRESS') != 'autodl-academic' or not os.environ.get('https_proxy'):
        raise RuntimeError('AutoDL academic environment is required')
    child=subprocess.run(['/usr/local/bin/gh',*args],capture_output=True,close_fds=False)
    if child.returncode==0:
        asset=json.loads(child.stdout)
        from post_response_handoff import stage_post_receipt
        stage_post_receipt(args, child.stdout)
        if isinstance(asset,dict) and asset.get('id') and asset.get('digest'):
            record=dict(at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                        uploader_pid=os.getppid(),asset_id=asset['id'],name=asset.get('name'),
                        size=asset.get('size'),digest=asset['digest'],actual_route='autodl_academic')
            log=Path('/root/autodl-tmp/MCP-RL-w62/work/w62/production/official-asset-acks.jsonl')
            with log.open('a') as out:
                out.write(json.dumps(record)+'\n')
    sys.stdout.buffer.write(child.stdout)
    sys.stderr.buffer.write(child.stderr)
    return child.returncode


if __name__=='__main__':
    sys.exit(main(sys.argv[1:]))

