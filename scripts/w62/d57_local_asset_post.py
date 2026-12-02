"""Route W62 Release payloads through the D57 loopback service and record accepted bytes."""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

WORK = Path('/root/autodl-tmp/MCP-RL-w62/work/w62')
PORT = 17962
PROXY = f'http://127.0.0.1:{PORT}'
OFFICIAL = Path(__file__).with_name('official_asset_post.py')


def socket_observed(pid):
    ports = {f'{host}:{PORT:04X}' for host in ('0100007F', '0000000000000000FFFF00000100007F')}
    try:
        fds = {os.readlink(f) for f in (Path('/proc') / str(pid) / 'fd').iterdir()}
    except (FileNotFoundError, ProcessLookupError):
        return False
    for table in ('tcp', 'tcp6'):
        for row in Path('/proc/net', table).read_text().splitlines()[1:]:
            columns = row.split()
            if columns[2] in ports and 'socket:[' + columns[9] + ']' in fds:
                return True
    return False


def append_log(filename, row):
    with (WORK / 'production' / filename).open('a') as out:
        out.write(json.dumps(row) + '\n')


def main(args):
    endpoint = urlsplit(args[3])
    name = parse_qs(endpoint.query)['name'][0]
    release_id = int(endpoint.path.split('/')[-2])
    key = sha256(name.encode()).hexdigest()
    claims = WORK / 'release-volumes' / 'claims'
    receipts = WORK / 'production' / 'd57-local-interruptions'
    receipts.mkdir(exist_ok=True)
    interrupted = receipts / key
    parent = Path('/proc', str(os.getppid()), 'cmdline').read_bytes().split(b'\0')
    module = b'w62.learning.parallel_final_delivery'
    local_lane = module in parent and parent[parent.index(module) + 2:parent.index(module) + 3] == [b'3']
    if not local_lane or interrupted.exists():
        os.execv(sys.executable, [sys.executable, str(OFFICIAL), *args])
    route = dict(os.environ)
    for var in ('all_proxy', 'ALL_PROXY'):
        route.pop(var, None)
    for var in ('http_proxy', 'HTTP_PROXY', 'https_proxy', 'HTTPS_PROXY'):
        route[var] = PROXY
    route.update(no_proxy='localhost,127.0.0.1,::1', NO_PROXY='localhost,127.0.0.1,::1',
                 W62_EFFECTIVE_EGRESS='d57-local-release')
    claim = json.loads((claims / (key + '.json')).read_bytes())
    if claim['name'] != name or claim['release_id'] != release_id:
        raise ValueError('W62 release reservation differs from the POST URL')
    command = ['/usr/local/bin/gh', *args]
    child = subprocess.Popen(command, env=route, stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=False)
    observed = False
    while True:
        try:
            out, err = child.communicate(timeout=None if observed else .35)
            break
        except subprocess.TimeoutExpired:
            observed = socket_observed(child.pid)
    record = dict(at=datetime.now().astimezone().isoformat(timespec='seconds'), uploader_pid=os.getppid(),
                  child_pid=child.pid, name=name, release_id=release_id, local_port=PORT, loopback_peer_observed=observed,
                  actual_route='d57_local_mihomo')
    if child.returncode == 0:
        r = json.loads(out)
        if (r['name'], r['size'], r['digest'], r['state']) != (name, claim['size'], claim['digest'], 'uploaded'):
            raise ValueError('GitHub response differs from the W62 Release reservation')
        record.update(asset_id=r['id'], size=r['size'], digest=r['digest'])
        from post_response_handoff import stage_post_receipt
        stage_post_receipt(args, out)
        append_log('d57-local-asset-acks.jsonl', record)
    else:
        interrupted.write_text(str(child.returncode) + '\n')
        record['returncode'] = child.returncode
        message = err.decode('utf8', 'replace').lower()
        causes = ('connection refused', 'connection reset', 'tls handshake timeout', 'context deadline exceeded',
                  'http 401', 'http 403', 'http 404', 'http 422', 'http 429', 'http 502', 'http 503',
                  'http 504', 'i/o timeout', 'eof')
        record['transport_observation'] = next((c for c in causes if c in message), 'other')
        append_log('d57-local-asset-interruptions.jsonl', record)
    sys.stdout.buffer.write(out)
    sys.stderr.buffer.write(err)
    return child.returncode


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
