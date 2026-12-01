"""Resolve released files with a lane owner's exact current manifest and verified GitHub identities."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import time
from pathlib import Path
import zipfile

PROOF=Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130/release-member-evidence')
PROOF.mkdir(exist_ok=True)


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p,value):
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(value,separators=(',',':'))+'\n')
    tmp.replace(p)


@lru_cache(None)
def _release_api():
    # The source selector and every retirement batch keep the Git-revision-pinned
    # Release verifier. Direct analysis from a checkout uses that checkout's source.
    if Path(__file__).with_name('release_volume_identity.py').is_file():
        import release_volume_identity
        return release_volume_identity
    from w62 import release_volumes
    return release_volumes


@lru_cache(maxsize=2)
def _github_inventory(window):
    release_volumes=_release_api()
    try:return release_volumes.snapshot()
    except release_volumes.TransportFailure:return None


@lru_cache(maxsize=2048)
def _github_asset(window,asset_id):
    release_volumes=_release_api()
    try:return release_volumes.get(f"{release_volumes.API}/releases/assets/{asset_id}",'--jq',release_volumes.ASSET_FIELDS,optional=True)
    except release_volumes.TransportFailure:return None


CONFIRMED={}


def verified_publication(delivered):
    release_volumes=_release_api()
    window=int(time.monotonic()//30)
    inv=_github_inventory(window)
    if inv is None or not release_volumes.verified_receipt(delivered,inv):return False
    accepted={}
    assets = delivered['assets']
    asset_ids = [a.get('asset_id', a.get('id')) for a in assets]
    # The inventory and every per-ID GET remain independently required.
    # These reads share the existing 30-second verification window.
    with ThreadPoolExecutor(max_workers=4) as fetch:
        rows = list(fetch.map(lambda asset_id: _github_asset(window, asset_id), asset_ids))
    for a, asset_id, row in zip(assets, asset_ids, rows, strict=True):
        source=inv['assets'][a['name']]
        if row is None or row['state']!='uploaded' or (row['id'],row['name'],row['size'],row['digest'],row['browser_download_url'])!=(
                source['id'],source['name'],source['size'],source['digest'],source['browser_download_url']):return False
        accepted[asset_id]=source
    CONFIRMED.update(accepted)
    return True


def part_identity(delivered,part):
    row=next(a for a in delivered['assets'] if a['name']==part['asset'])
    actual=CONFIRMED[row.get('asset_id',row.get('id'))]
    return dict(part,asset_id=actual['id'],release_id=actual['release_id'],release_tag=actual['release_tag'],
                release=actual['release'],asset_url=actual['browser_download_url'])


def protected(notice):
    return ([Path(x['exact_source_directory']) for x in notice.get('explicit_holds',[])]
            +[Path(x) for x in notice.get('other_protected',[])])


@lru_cache(None)
def missing_case_digest(label,summary):
    print('H source kept online: reachability case digest missing',label,summary,flush=True)


def successor_valid(c):
    files=[*c.get('preserved_successor_inputs',[]),*c.get('A2_dependency_receipts',[])]
    if not all(Path(x['path']).is_file() and sha(Path(x['path']))==x['sha256'] for x in files):return False
    if 'preserved_summary' in c:
        summary=Path(c['preserved_summary'])
        expected=c.get('archived_case_sha256')
        if not expected:
            missing_case_digest(c['label'],str(summary))
            return False
        if not summary.is_file() or sha(summary)!=expected or read(summary).get('status')!='evaluations_closed':return False
    if 'A2_dependency_receipts' in c:
        publications=c['A2_dependency_receipts']
        metric=next((Path(x['path']) for x in publications if Path(x['path']).name=='short-response.json'),None)
        if metric is None:return False
        result=read(metric);source=Path(c['exact_source_directory'])/'trajectory.npz'
        if result.get('heldout_status')!='completed' or result['fit_sources'].get(str(source))!=c['fit_trajectory_sha256']:return False
        ck=Path(result['checkpoint'])
        if not ck.is_file() or sha(ck)!=result['sha256']:return False
        if any(read(Path(x['path'])).get('status')!='verified' for x in publications if Path(x['path'])!=metric):return False
    if c.get('archive_path_prefix')=='e-exec-s6202/train-000-A/':
        # This exceptional raw stream was separately pinned for four actual timing branches.
        receipt=Path(c['release_receipt']);dest=receipt.parent.parent
        measured=dest/'release-margin-development.json'
        proof=receipt.with_name(receipt.name.split('-matched-first-physics-originals')[0]+'-release-margin-development.json')
        if not measured.is_file() or not proof.is_file() or read(proof).get('status')!='verified':return False
        branches=read(measured).get('branches',[])
        if len(branches)!=4 or any(b.get('physical_steps',0)<=0 for b in branches):return False
    return True


def direct_videos(delivered):
    assets=[a for a in delivered.get('assets',[]) if a['name'].endswith('-full.mp4')]
    if not assets:return {}
    by_size={a['size']:a for a in assets}
    matches={}
    for src in map(Path,delivered['roots'].values()):
        files=src.rglob('*.mp4') if src.is_dir() else [src] if src.is_file() and src.suffix.lower()=='.mp4' else []
        for p in files:
            if p.is_symlink():continue
            try: a=by_size.get(p.stat().st_size)
            except FileNotFoundError:continue
            if a is not None and sha(p)==a['digest'][7:]:
                matches[str(p)]=dict(member=a['name'],asset=a['name'],asset_sha256=a['digest'][7:],size=a['size'],sha256=a['digest'][7:])
    return matches


def original_branch_cache(notice_file,package):
    """An earlier H batch removed most files; read only still-present members from the verified original ZIP."""
    document=read(notice_file)
    checks={}
    groups=[x for x in document['candidates'] if x['label'].startswith('mode-') and x.get('archive_member_prefix')]
    receipt=notice_file
    while receipt.name!='results':receipt=receipt.parent
    receipt=receipt.parent/groups[0]['release_receipt']; delivery=read(receipt)
    [asset]=delivery['assets']
    if asset['size']!=package.stat().st_size or asset['digest']!='sha256:'+sha(package):raise ValueError('Original ZIP signature mismatch')
    with zipfile.ZipFile(package) as z:
        for c in groups:
            src=Path(c['exact_source_directory'])
            for f in src.rglob('*'):
                if not f.is_file() or f.is_symlink():continue
                member=c['archive_member_prefix']+f.relative_to(src).as_posix()
                with z.open(member) as stream:dig=hashlib.file_digest(stream,'sha256').hexdigest()
                if dig!=sha(f) or z.getinfo(member).file_size!=f.stat().st_size:raise ValueError('Remaining branch file differs from the released member')
                checks[str(f)]=dict(member=member,asset=asset['name'],asset_sha256=asset['digest'][7:],size=f.stat().st_size,sha256=dig)
    write(PROOF/(sha(receipt)+'-direct.json'),checks)
    return len(checks)


@lru_cache(None)
def content_parts(receipt,manifest_sha,live_members_func):
    d=read(receipt);sig=sha(Path(receipt))
    manifest=Path(d['roots']['manifest.json'])
    if sha(manifest)!=manifest_sha:raise ValueError('Owning source manifest digest changed')
    ck=PROOF/(sig+'-objects.json')
    if ck.is_file():
        cached=read(ck)
        if cached['manifest_sha256']!=manifest_sha:raise ValueError('Content map does not belong to this source manifest')
        return read(manifest)['files'],cached['parts']
    m=read(manifest)
    members=live_members_func(receipt)
    objects={p['member'][len('objects/'):]:p for p in members.values() if p['member'].startswith('objects/')}
    expected={item['sha256'] for item in m['files'].values()}
    if not objects or expected != set(objects):
        raise ValueError('First physics Release part membership does not cover the original manifest')
    write(ck,dict(manifest_sha256=manifest_sha,receipt_sha256=sig,parts=objects))
    return m['files'],objects


def resolve(c,live_members_func):
    root=Path(c['exact_source_directory']);receipt=c['release_receipt']
    delivered=read(receipt)
    if not verified_publication(delivered):return {}
    if not successor_valid(c):return {}
    if 'archive_path_prefix' in c:
        d=read(c['local_evidence'])['first_physics_path_manifest']
        manifest=Path(d['path'])
        if Path(delivered['roots']['manifest.json'])!=manifest:raise ValueError('Source manifest disagrees with Release')
        prefix=c['archive_path_prefix']
        if (manifest.parent.parent/prefix).resolve()!=root.resolve():raise ValueError('Original directory differs from prefix in content manifest')
        files,objects=content_parts(receipt,d['sha256'],live_members_func)
        return {str(root/k[len(prefix):]):dict(**part_identity(delivered,objects[v['sha256']]),sha256=v['sha256'],size=v['size'])
                for k,v in files.items() if k.startswith(prefix) and len(k)>len(prefix)}
    declared=c['archive_member_prefix']
    prefix,qualifier,description=declared.partition(' plus ')
    sources=delivered['roots']
    # Nested paths can identify one closed subdirectory of a shared branch bundle.
    eligible=False
    for k,p in sources.items():
        archive_root=k.rstrip('/')+'/'
        if prefix.startswith(archive_root):
            relative=prefix[len(archive_root):].rstrip('/')
            if (Path(p)/relative).resolve()==root.resolve():eligible=True;break
    if not eligible:return {}
    members=live_members_func(receipt)
    if not members:
        cached=PROOF/(sha(Path(receipt))+'-direct.json')
        if cached.is_file():members=read(cached)
    selected={f:a for f,a in members.items() if a['member'].startswith(prefix) and Path(f).is_relative_to(root)}
    if qualifier:
        selected.update({p:m for p,m in direct_videos(delivered).items() if Path(p).is_relative_to(root)})
    return {f:part_identity(delivered,a) for f,a in selected.items()}
