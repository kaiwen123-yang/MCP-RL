"""Hand an old publisher its own already-verified upload response on its next matching read."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import parse_qs, unquote, urlsplit

WORK = Path('/root/autodl-tmp/MCP-RL-w62/work/w62')
PENDING = WORK/'production/post-response-handoffs'
REPO = 'kaiwen123-yang/MCP-RL'
FIELDS = '{id,name,state,size,digest,browser_download_url,updated_at,uploader:.uploader.login}'


def ticks(pid):
    return int(Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19])


def claim_path(name):
    return WORK/'release-volumes/claims'/(hashlib.sha256(name.encode()).hexdigest()+'.json')


def stage_post_receipt(args, response):
    if args[:3] != ['api','--method','POST'] or args[-2:] != ['--jq', FIELDS]:
        return
    endpoint = urlsplit(args[3])
    name = parse_qs(endpoint.query).get('name', [''])[0]
    if endpoint.hostname != 'uploads.github.com' or not name.startswith('w62-'):
        return
    asset = json.loads(response)
    if not isinstance(asset, dict):
        return
    parent = os.getppid()
    path = claim_path(name)
    if not path.is_file():
        return
    claim_content = path.read_bytes()
    claim = json.loads(claim_content)
    if claim.get('pid') != parent or claim.get('name') != name:
        return
    if endpoint.path != f"/repos/{REPO}/releases/{claim['release_id']}/assets":
        return
    url = urlsplit(asset.get('browser_download_url') or '')
    if (type(asset.get('id')) is not int or asset['id'] <= 0 or asset.get('name') != name
            or asset.get('state') != 'uploaded' or asset.get('size') != claim['size']
            or asset.get('digest') != claim['digest'] or url.scheme != 'https' or url.netloc != 'github.com'
            or unquote(url.path) != f"/{REPO}/releases/download/{claim['release_tag']}/{name}"):
        return
    PENDING.mkdir(parents=True, exist_ok=True)
    item = dict(parent=parent, start_ticks=ticks(parent), asset=asset,
                claim_sha256=hashlib.sha256(claim_content).hexdigest(), at=time.time())
    pending = PENDING/f'{parent}.{os.getpid()}.new'
    pending.write_text(json.dumps(item))
    pending.replace(PENDING/f'{parent}.json')


def consume(args):
    parent = os.getppid()
    pending = PENDING/f'{parent}.json'
    # An atomic take prevents separate children from claiming the same acknowledgement.
    taken = PENDING/f'{parent}.{os.getpid()}.read'
    try:
        pending.replace(taken)
    except FileNotFoundError:
        return False
    try:
        item = json.loads(taken.read_bytes())
    finally:
        taken.unlink()
    asset = item['asset']
    exact = ['api', '-H', 'Cache-Control: no-cache', f"repos/{REPO}/releases/assets/{asset['id']}", '--jq', FIELDS]
    if args != exact or ticks(parent) != item['start_ticks']:
        return False
    path = claim_path(asset['name'])
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != item['claim_sha256']:
        return False
    rec = dict(at=time.time(), parent=parent, asset_id=asset['id'], name=asset['name'],
               size=asset['size'], digest=asset['digest'], browser_download_url=asset['browser_download_url'],
               verification_source='github_upload_post_response', avoided_exact_id_get=True)
    with (WORK/'production/consumed-post-response.jsonl').open('a') as stream:
        stream.write(json.dumps(rec)+'\n')
    print(json.dumps(asset))
    return True


if __name__ == '__main__':
    if not consume(sys.argv[1:]):
        os.execv('/usr/local/bin/gh', ['/usr/local/bin/gh', *sys.argv[1:]])

