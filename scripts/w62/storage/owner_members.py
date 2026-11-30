"""Resolve released files with a lane owner's exact current manifest and verified GitHub identities."""
from functools import lru_cache
import hashlib
import json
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


def protected(notice):
    return ([Path(x['exact_source_directory']) for x in notice.get('explicit_holds',[])]
            +[Path(x) for x in notice.get('other_protected',[])])


def successor_valid(c):
    return all(Path(x['path']).is_file() and sha(Path(x['path']))==x['sha256']
               for x in c.get('preserved_successor_inputs',[]))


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
    if delivered.get('status')!='verified' or not delivered['release'].endswith('/w62-research'):return {}
    if not successor_valid(c):return {}
    if 'archive_path_prefix' in c:
        d=read(c['local_evidence'])['first_physics_path_manifest']
        manifest=Path(d['path'])
        if Path(delivered['roots']['manifest.json'])!=manifest:raise ValueError('Source manifest disagrees with Release')
        prefix=c['archive_path_prefix']
        if (manifest.parent.parent/prefix).resolve()!=root.resolve():raise ValueError('Original directory differs from prefix in content manifest')
        files,objects=content_parts(receipt,d['sha256'],live_members_func)
        return {str(root/k[len(prefix):]):dict(**objects[v['sha256']],sha256=v['sha256'],size=v['size'])
                for k,v in files.items() if k.startswith(prefix) and len(k)>len(prefix)}
    prefix=c['archive_member_prefix']
    has_video=prefix=='episode/ plus the separately published full MP4'
    if has_video:prefix='episode/'
    members=live_members_func(receipt)
    if not members:
        cached=PROOF/(sha(Path(receipt))+'-direct.json')
        if cached.is_file():members=read(cached)
    selected={f:a for f,a in members.items() if a['member'].startswith(prefix) and Path(f).is_relative_to(root)}
    if has_video:
        movie=root/'full-mission-material-overlay.mp4'
        a=next(x for x in delivered['assets'] if x['name']==delivered['label']+'-full.mp4')
        selected[str(movie)]=dict(member=a['name'],asset=a['name'],asset_sha256=a['digest'][7:],
                                  size=a['size'],sha256=a['digest'][7:])
    return selected
