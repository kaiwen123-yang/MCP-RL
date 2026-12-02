"""Send one W62 production lane through the server-local egress using GitHub's Release POST."""
from datetime import datetime
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

WORK = Path('/root/autodl-tmp/MCP-RL-w62/work/w62')
PORT = 7890
OFFICIAL = Path(__file__).with_name('official_asset_post.py')
FIELDS = ('id', 'name', 'state', 'size', 'digest', 'browser_download_url', 'updated_at')


def append_log(filename, row):
    with (WORK / 'production' / filename).open('a') as out:
        out.write(json.dumps(row) + '\n')


def reserve_native_slot():
    slots = WORK / 'production' / 'native-release-slots'
    slots.mkdir(exist_ok=True)
    for index in range(22):
        lock = (slots / str(index)).open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        os.set_inheritable(lock.fileno(), True)
        return lock
    return None


def main(args):
    endpoint = urlsplit(args[3])
    name = parse_qs(endpoint.query)['name'][0]
    release_id = int(endpoint.path.split('/')[-2])
    key = sha256(name.encode()).hexdigest()
    interrupted = WORK / 'production' / 'd57-local-interruptions' / key
    parent = Path('/proc', str(os.getppid()), 'cmdline').read_bytes().split(b'\0')
    module = b'w62.learning.parallel_final_delivery'
    lane = int(parent[parent.index(module) + 2]) if module in parent else None
    ready_revision = os.environ.get('W62_NATIVE_READY_PARTS')
    ready_part = ready_revision == '93c793039076' and name.startswith('w62-E-93c793039076-')
    joint = b'w62.publish_material_joint' in parent and name.startswith('w62-f16-v4-')
    local_lane = lane == 11
    native_lanes = {2, 3, 5, 6, 7, 8, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22}
    listener = Path('/root/.config/mihomo/config.yaml')
    state = WORK / 'production' / 'd57-local-upstream-tls.json'
    profile_revision = (listener.stat().st_mtime_ns, Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    unavailable = json.loads(state.read_bytes()) if local_lane and state.exists() else {}
    native = joint or ready_part or lane in native_lanes or (local_lane and unavailable.get('profile_revision') == list(profile_revision))
    native_block = WORK / 'production' / 'd57-native-release-unavailable.json'
    if native:
        interrupted = WORK / 'production' / 'd57-native-interruptions' / key
    if (not local_lane and not native) or interrupted.exists() or (native and native_block.exists()):
        os.execv(sys.executable, [sys.executable, str(OFFICIAL), *args])
    if native:
        permit = reserve_native_slot()
        if permit is None:
            os.execv(sys.executable, [sys.executable, str(OFFICIAL), *args])
    interrupted.parent.mkdir(exist_ok=True)
    claim = json.loads((WORK / 'release-volumes' / 'claims' / (key + '.json')).read_bytes())
    if claim['name'] != name or claim['release_id'] != release_id:
        raise ValueError('W62 release reservation differs from the POST URL')
    token = subprocess.check_output(['/usr/local/bin/gh', 'auth', 'token', '--hostname', 'github.com']).strip()
    body = args[args.index('--input') + 1]
    metrics = ('remote_ip', 'remote_port', 'http_connect', 'http_code', 'size_upload', 'time_appconnect', 'time_total')
    transfer = (['--proxy', '', '--noproxy', '*', '--connect-timeout', '20', '--http1.1'] if native else
                ['--http1.1', '--tlsv1.2', '--tls-max', '1.2', '--proxy', f'http://127.0.0.1:{PORT}', '--noproxy', ''])
    command = ['curl', '--disable', '--silent', '--show-error', '--fail-with-body', *transfer,
               '--config', '-', '--header', 'Accept: application/vnd.github+json',
               '--header', 'Content-Type: application/octet-stream', '--header', 'Expect:',
               '--upload-file', body, '--request', 'POST',
               '--write-out', '%{stderr}\nW62_CURL|' + '|'.join('%{' + k + '}' for k in metrics) + '\n', args[3]]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=False)
    response, diagnostics = child.communicate(b'header = "Authorization: Bearer ' + token + b'"\n')
    message, _, values = diagnostics.decode('utf8', 'replace').rpartition('W62_CURL|')
    obs = dict(zip(metrics, values.strip().split('|')))
    record = dict(at=datetime.now().astimezone().isoformat(timespec='seconds'), uploader_pid=os.getppid(),
                  child_pid=child.pid, name=name, release_id=release_id, local_port=PORT,
                  actual_route='d57_local_mihomo', http_version='1.1', tls_config='TLS 1.2',
                  loopback_peer_observed=(obs.get('remote_ip') == '127.0.0.1' and obs.get('remote_port') == str(PORT)),
                  connect_status=obs.get('http_connect'), github_status=obs.get('http_code'),
                  payload_B_sent=int(float(obs.get('size_upload') or '0')),
                  tls_s=float(obs.get('time_appconnect') or '0'), total_s=float(obs.get('time_total') or '0'))
    if native:
        record.update(actual_route='d57_github_direct', github_peer=obs.get('remote_ip'), local_port=None,
                      loopback_peer_observed=False, tls_config='system trust store')
    prefix = 'd57-native' if native else 'd57-local'
    if child.returncode:
        interrupted.write_text(str(child.returncode) + '\n')
        record.update(returncode=child.returncode, transport_observation=message.strip()[-300:])
        append_log(prefix + '-asset-interruptions.jsonl', record)
        if native and record['github_status'] == '000' and record['payload_B_sent'] == 0:
            success = WORK / 'production' / 'd57-native-asset-acks.jsonl'
            attempts = WORK / 'production' / 'd57-native-asset-interruptions.jsonl'
            last_success = json.loads(success.read_text().splitlines()[-1])['at'] if success.exists() else None
            failed = [json.loads(line) for line in attempts.read_text().splitlines()[-6:]]
            if not last_success or (len(failed) == 6 and all(row['at'] > last_success for row in failed)):
                native_block.write_text(json.dumps(record) + '\n')
        if (not native and record['connect_status'] == '200' and record['github_status'] == '000'
                and record['tls_s'] == 0 and record['payload_B_sent'] == 0 and child.returncode == 35):
            failure = dict(profile_revision=profile_revision, failed=record,
                           status='Two saved D57 upstreams failed before GitHub TLS. Using the active official route.')
            temp = state.with_suffix('.writing')
            temp.write_text(json.dumps(failure) + '\n')
            temp.replace(state)
        print(('error connecting: ' if obs.get('http_code') in ('000', None) else '') + message.strip(), file=sys.stderr)
        return child.returncode
    asset = json.loads(response)
    if (asset['name'], asset['size'], asset['digest'], asset['state']) != (name, claim['size'], claim['digest'], 'uploaded'):
        raise ValueError('GitHub response differs from the W62 Release reservation')
    record.update(asset_id=asset['id'], size=asset['size'], digest=asset['digest'])
    append_log(prefix + '-asset-acks.jsonl', record)
    if not joint:
        revision = ready_revision if ready_part else parent[parent.index(module) + 1].decode()
        result = Path('/root/autodl-tmp/MCP-RL-w62-learning/results/terrain_memory/simulation/'
                      'tm-s1-go2-local-readiness-r12/w62/learning/w62-e-b0-execution-v1/runs') / revision
        request_route = 'ready_parts' if ready_part else parent[parent.index(module) + 3].decode()
        actual = dict(record, requested_route=request_route,
                      release_tag=claim['release_tag'], url=asset['browser_download_url'])
        route_file = 'direct-release-posts.jsonl' if native else 'private-release-posts.jsonl'
        with (result / route_file).open('a') as published:
            published.write(json.dumps(actual) + '\n')
    reported = {**{k: asset[k] for k in FIELDS}, 'uploader': asset['uploader']['login']}
    encoded = json.dumps(reported)
    from post_response_handoff import stage_post_receipt
    stage_post_receipt(args, encoded)
    print(encoded)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
