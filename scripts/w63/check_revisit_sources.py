"""Read-only comparison of a W63 job tree with published examination hashes.
Covers the listed members only. Online mode verifies matching remote bytes via
HTTP range requests without extracting a second tree. Never uploads or deletes.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT/'docs/research/20261210-s1-native'
INDEX = ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/index.json'
PREFIX = 'https://github.com/kaiwen123-yang/MCP-RL/releases/download/w63-simulation-originals-'


def remote(asset, offset, n, member):
    url = asset['browser_download_url']
    if not url.startswith(PREFIX) or not 512 <= offset <= asset['size']-n:
        raise ValueError('Invalid source metadata')
    buf = subprocess.check_output(['curl','-fsSL','--retry','2','--proto','=https',
                                   '--max-filesize',str(n+512),'--range',
                                   f'{offset-512}-{offset+n-1}',url])
    head = tarfile.TarInfo.frombuf(buf[:512], 'utf8', 'strict')
    if not head.isfile() or head.name != member or head.size != n or len(buf)!=n+512:
        raise ValueError('Mismatched tar header/length')
    return hashlib.sha256(memoryview(buf)[512:]).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=['rv3','p2'])
    p.add_argument('--jobs', type=Path, help='Original jobs root, or subset extracted with job/ wrapper')
    p.add_argument('--online', action='store_true', help='Check remote payload without writing a copy')
    p.add_argument('--job', help='Limit to an exact job ID')
    p.add_argument('--member', help='Limit to an exact TAR path including job/')
    args = p.parse_args()
    if not (args.jobs or args.online):
        p.error('Choose a local tree and/or --online')
    idx = json.loads(INDEX.read_bytes())['jobs']
    name = 'rv3-members.csv' if args.dataset=='rv3' else 'P2-physical.csv'
    count = size = 0
    with (EVIDENCE/name).open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            if args.dataset == 'rv3':
                job, member = r['relative_path'].split('/', 1)
                expected = r['sha256']
            else:
                job, member = r['id'], 'job/'+r['arm']+'/trajectory.npz'
                expected = r['trajectory_sha256']
            if (args.job and job!=args.job) or (args.member and member!=args.member):
                continue
            if Path(job).name!=job or not member.startswith('job/') or '..' in Path(member).parts:
                raise ValueError('Unexpected member name')
            n = int(r['bytes'])
            if args.jobs:
                folder = args.jobs/job
                path = folder/(member if (folder/'job').is_dir() else member[4:])
                if not path.resolve().is_relative_to(args.jobs.resolve()) or not path.is_file():
                    raise ValueError(f'Missing or outside root: {job} {member}')
                with path.open('rb') as body:
                    got = hashlib.file_digest(body,'sha256').hexdigest()
                if got!=expected or path.stat().st_size!=n:
                    raise ValueError(f'Local mismatch: {job} {member}')
            if args.online:
                asset, = (a for a in idx[job]['verified_assets'] if a['id']==int(r['asset_id']))
                if remote(asset, int(r['offset_bytes']), n, member)!=expected:
                    raise ValueError(f'GitHub mismatch: {job} {member}')
            count += 1
            size += n
    if count==0:
        raise ValueError('No selected data')
    print(json.dumps(dict(members=count,bytes=size,local=bool(args.jobs),remote=args.online,
                          dependencies_checked=False,deletion_authority=False)))


if __name__=='__main__':
    main()
