"""One D57 namespace for W62 GitHub assets, with per-asset upload and capacity leases."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import quote, unquote, urlparse
from zoneinfo import ZoneInfo

REPO = 'kaiwen123-yang/MCP-RL'
PRIMARY = 'w62-research'
PRIMARY_ID = 463527757
LIMIT = 1000
ORIGIN = 'https://github.com/' + REPO
API = 'repos/' + REPO
ADMIN = Path('/root/autodl-tmp/MCP-RL-w62-control')
WORK = Path('/root/autodl-tmp/MCP-RL-w62/work/w62/release-volumes')
PUBLIC_REL = Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/release-volumes.json')
INDEX = ADMIN / PUBLIC_REL
ASSET_FIELDS = '{id,name,state,size,digest,browser_download_url,updated_at,uploader:.uploader.login}'
RELEASE_FIELDS = '{id,tag_name,html_url,target_commitish}'


class TransportFailure(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+'.pending-'+str(os.getpid()))
    tmp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(path)


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def digest(path):
    with path.open('rb') as stream:
        return 'sha256:'+hashlib.file_digest(stream,'sha256').hexdigest()


def tag(number):
    return PRIMARY if number==1 else f'{PRIMARY}-{number:03d}'


def valid_tag(name):
    if name==PRIMARY:return True
    m=re.fullmatch(re.escape(PRIMARY)+r'-([0-9]{3,})',name)
    return bool(m and int(m[1])>=2 and tag(int(m[1]))==name)


def name_key(name):
    return hashlib.sha256(name.encode()).hexdigest()


@contextmanager
def lock(kind, name='shared'):
    folder=WORK/kind
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(name_key(name)+'.lock')).open('a+b') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield handle


def network(route, args, fds=()):
    # Hold the per-name flock in an uploading gh child too, including if its parent exits.
    cmd=['bash','-c','source scripts/autodl_network.sh "$1" >/dev/null && shift && exec gh "$@"','w62-release',route,*map(str,args)]
    return subprocess.run(cmd,cwd=ADMIN,capture_output=True,text=True,pass_fds=tuple(fds),
                          env={**os.environ,'GH_PROMPT_DISABLED':'1'})


def transient(error):
    return any(t in error.lower() for t in ('eof','http2: server sent goaway','timed out','timeout','connection reset','connection refused',
        "invalid character '<' looking for beginning of value",'network is unreachable','error connecting','http 500','http 502','http 503','http 504'))


def get(endpoint, *flags, optional=False, lines=False):
    args=['api','-H','Cache-Control: no-cache',endpoint,*flags]
    for route in ('academic','direct','clash'):
        row=network(route,args)
        if not row.returncode:
            return [json.loads(line) for line in row.stdout.splitlines() if line] if lines else json.loads(row.stdout)
        if optional and 'HTTP 404' in row.stderr:return None
        if 'rate limit' in row.stderr.lower():raise TransportFailure(row.stderr.strip())
        if not transient(row.stderr):raise RuntimeError(row.stderr.strip())
    raise TransportFailure(row.stderr.strip())


def canonical_meta(number,row):
    wanted=tag(number)
    if row['tag_name']!=wanted or row['html_url']!=ORIGIN+'/releases/tag/'+wanted or (number==1 and row['id']!=PRIMARY_ID):
        raise ValueError('Unexpected release identity for '+wanted)
    return dict(number=number,tag=wanted,id=row['id'],url=row['html_url'],target=row['target_commitish'])


def release_meta(number,known_id=None,optional=False):
    endpoint=f'{API}/releases/{known_id}' if known_id else API+'/releases/tags/'+tag(number)
    row=get(endpoint,'--jq',RELEASE_FIELDS,optional=optional)
    return canonical_meta(number,row) if row is not None else None


def asset_rows(volume):
    return get(f"{API}/releases/{volume['id']}/assets?per_page=100",'--paginate','--jq','.[] | '+ASSET_FIELDS+' | @json',lines=True)


def reconcile_catalog(volumes):
    topology=[{k:v[k] for k in ('number','tag','id','url','target')} for v in volumes]
    old=read(INDEX) if INDEX.exists() else {}
    if old.get('volumes')!=topology:
        write(INDEX,dict(schema='w62_github_release_volumes_v1',repository=REPO,primary=topology[0]['url'],
            registered_at=timestamp(),maximum_assets_per_release=LIMIT,volumes=topology,
            scientific_index='index.json',asset_identity_fields=['asset_id','release_id','release_tag','size','digest','url'],
            allocation='Per necessary asset. Existing names remain on their original release; a successor is created only after GitHub reports 1000 assets on the current release.'))


def snapshot_locked(force=False):
    path=WORK/'inventory.json'
    prior=read(path) if path.exists() else {}
    if prior and not force and time.time()-prior['checked_unix']<25:
        return prior
    registered={v['number']:v['id'] for v in read(INDEX)['volumes']} if INDEX.exists() else {1:PRIMARY_ID}
    previous=prior.get('volumes',[])
    volumes=[];meta=release_meta(1,PRIMARY_ID);assets={}
    while meta is not None:
        if volumes and meta['target']!=volumes[0]['target']:
            raise ValueError('W62 volume has a different target commit: '+meta['tag'])
        # Earlier full volumes are immutable to this publisher during ordinary work.
        # Exact-ID evidence is still checked on reuse. Capacity decisions that might
        # allocate a new release always enumerate every existing volume afresh.
        sealed=(not force and meta['number']<len(previous) and
                previous[meta['number']-1]['id']==meta['id'] and previous[meta['number']-1]['observed_count']>=LIMIT)
        rows=([r for r in prior['assets'].values() if r['release_id']==meta['id']] if sealed else asset_rows(meta))
        meta['observed_count']=len(rows)
        for r in rows:
            if r['name'] in assets:raise ValueError('Asset name occurs on multiple W62 releases: '+r['name'])
            r.update(release_id=meta['id'],release_tag=meta['tag'],release=meta['url'])
            assets[r['name']]=r
        volumes.append(meta);next_number=len(volumes)+1
        meta=release_meta(next_number,registered.get(next_number),optional=next_number not in registered)
    inv=dict(checked_unix=time.time(),volumes=volumes,assets=assets)
    write(path,inv);reconcile_catalog(volumes)
    return inv


def snapshot(force=False):
    with lock('capacity'):
        return snapshot_locked(force)


def local_inventory():
    # The D57 writers atomically replace this catalog after every accepted asset.
    path=WORK/'inventory.json'
    return read(path) if path.exists() else None


def refresh_release(release_id):
    # An ambiguous POST can only affect its named target release.
    with lock('capacity'):
        inv=local_inventory() or snapshot_locked()
        volume=next(v for v in inv['volumes'] if v['id']==release_id)
        rows=asset_rows(volume)
        assets={name:r for name,r in inv['assets'].items() if r['release_id']!=release_id}
        for row in rows:
            if row['name'] in assets:
                raise ValueError('Asset name occurs on multiple W62 releases: '+row['name'])
            row.update(release_id=release_id,release_tag=volume['tag'],release=volume['url'])
            assets[row['name']]=row
        volume['observed_count']=len(rows)
        inv['assets']=assets
        write(WORK/'inventory.json',inv)
        return inv


def existing_assets():
    inv=local_inventory() or snapshot()
    primary=inv['volumes'][0]
    return dict(databaseId=primary['id'],tagName=primary['tag'],url=primary['url'],targetCommitish=primary['target']),inv['assets']


def create_successor(inv):
    current=inv['volumes'][-1]
    if any(v['observed_count']<LIMIT for v in inv['volumes']):raise ValueError('Every registered release must actually be full before creation')
    number=current['number']+1; label=tag(number);primary=inv['volumes'][0]
    body=('Continuation of W62 Go2 terrain-memory originals from D57. '
          f'[Primary release]({primary["url"]}). '
          f'[Volume index]({ORIGIN}/blob/main/{PUBLIC_REL.as_posix()}).')
    args=['api','--method','POST',API+'/releases','-f',f'tag_name={label}','-f',f'target_commitish={primary["target"]}',
          '-f',f'name=W62 Go2 research originals, volume {number}','-f','body='+body,
          '-F','draft=false','-F','prerelease=false','-f','make_latest=false','--jq',RELEASE_FIELDS]
    for route in ('direct','academic','clash'):
        response=network(route,args)
        # A dropped response after POST may already have created this exact tag.
        actual=(release_meta(number,json.loads(response.stdout)['id']) if not response.returncode else release_meta(number,optional=True))
        if actual:
            if actual['target']!=primary['target']:raise ValueError('New volume target identity mismatch')
            reconcile_catalog([*inv['volumes'],actual])
            return actual
        if not response.returncode or not transient(response.stderr):raise RuntimeError('Volume creation not confirmed: '+response.stderr.strip())
    raise TransportFailure('GitHub has not confirmed new W62 release '+label)


def live_claims(volume, known, skip):
    names=set()
    for p in (WORK/'claims').glob('*.json'):
        try:
            c=read(p)
        except FileNotFoundError:
            continue  # The publishing worker completed this reservation.
        if c['name']==skip or c['release_id']!=volume['id'] or c['name'] in known:continue
        marker=WORK/'names'/(name_key(c['name'])+'.lock')
        with marker.open('a+b') as held:
            try:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:names.add(c['name'])
    return names


def available(inv,name):
    for volume in reversed(inv['volumes']):
        if volume['observed_count']>=LIMIT:continue
        outstanding=live_claims(volume,inv['assets'],name)
        if volume['observed_count']+len(outstanding)<LIMIT:
            return volume
    return None


def reserve(name,size,checksum):
    while True:
        with lock('capacity'):
            inv=local_inventory() or snapshot_locked();row=inv['assets'].get(name)
            if row:return row,None
            volume=available(inv,name)
            if volume is None:
                # A local claim alone never causes creation of another release.
                inv=snapshot_locked(True);row=inv['assets'].get(name)
                if row:return row,None
                volume=available(inv,name)
                if volume is None and all(v['observed_count']>=LIMIT for v in inv['volumes']):
                    create_successor(inv)
                    inv=snapshot_locked(True);volume=available(inv,name)
            if volume is not None:
                write(WORK/'claims'/(name_key(name)+'.json'),dict(name=name,size=size,digest=checksum,release_id=volume['id'],release_tag=volume['tag'],pid=os.getpid(),at=timestamp()))
                return None,volume
        time.sleep(2)


def uploaded(raw,volume,name,size,checksum):
    if (raw['name']!=name or raw['state']!='uploaded' or raw['size']!=size or raw.get('digest')!=checksum):
        raise ValueError(f'GitHub asset {raw["id"]} differs from the expected size, digest, name or completion state: {name}')
    u=urlparse(raw['browser_download_url'])
    if u.scheme!='https' or u.hostname!='github.com' or unquote(u.path)!=f'/{REPO}/releases/download/{volume["tag"]}/{name}':
        raise ValueError('Verified asset has an unexpected release URL: '+name)
    return dict(name=name,size=size,digest=checksum,url=raw['browser_download_url'],asset_id=raw['id'],
                release=volume['url'],release_id=volume['id'],release_tag=volume['tag'],verified_unix_s=time.time())


def other_native_upload(name):
    for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
        try:argv=[os.fsdecode(s) for s in cmdline.read_bytes().split(b'\0') if s]
        except (PermissionError,FileNotFoundError,ProcessLookupError):continue
        if not argv or Path(argv[0]).name!='gh':continue
        if 'upload' in argv and any(Path(a).name==name for a in argv):return True
        if any('/assets?name='+quote(name,safe='') in a for a in argv):return True
    return False


def retire_failed_starter(row,name,size,checksum):
    """Preserve an interrupted, same-account starter. All live native transfers retain their name."""
    while other_native_upload(name):time.sleep(2)
    fresh=get(f"{API}/releases/assets/{row['id']}",'--jq',ASSET_FIELDS,optional=True)
    if fresh is None or fresh['state']!='starter' or fresh['name']!=name:return
    age=time.time()-datetime.fromisoformat(fresh['updated_at'].replace('Z','+00:00')).timestamp()
    if age<30:
        time.sleep(min(30,30-age+.1));return
    claim_path=WORK/'claims'/(name_key(name)+'.json')
    claim=read(claim_path) if claim_path.exists() else {}
    if (claim.get('name'),claim.get('size'),claim.get('digest'),claim.get('release_id'))!=(name,size,checksum,row['release_id']):
        # This worker has no matching provenance for a legacy or external starter. Wait for its
        # owner to finish; a timestamp alone cannot authorize changing another upload's name.
        time.sleep(3)
        return
    if fresh.get('digest') or fresh['size'] not in (0,size) or fresh['uploader']!=REPO.split('/')[0]:
        raise ValueError('Unfinished remote asset identity requires reconciliation: '+name)
    renamed=f"{Path(name).stem}-incomplete-upload-{row['id']}{Path(name).suffix}"
    response=network('direct',['api','--method','PATCH',f"{API}/releases/assets/{row['id']}",'-f','name='+renamed,'--jq',ASSET_FIELDS])
    proof=get(f"{API}/releases/assets/{row['id']}",'--jq',ASSET_FIELDS)
    if proof['name']==name and proof['state']=='uploaded':return
    if proof['name']!=renamed:
        error='GitHub did not confirm preservation of interrupted starter: '+response.stderr.strip()
        if response.returncode and transient(response.stderr):
            raise TransportFailure(error)
        raise RuntimeError(error)
    write(WORK/'interruptions'/f"{row['id']}.json",dict(original=name,remote=proof,release_id=row['release_id'],expected_sha256=checksum,expected_size=size))


def remember(raw,volume):
    with lock('capacity'):
        p=WORK/'inventory.json'
        inv=read(p)
        r=dict(raw,release_id=volume['id'],release_tag=volume['tag'],release=volume['url'])
        if raw['name'] not in inv['assets']:
            for v in inv['volumes']:
                if v['id']==volume['id']:v['observed_count']+=1
        inv['assets'][raw['name']]=r
        write(p,inv)


def publish_file(path,name=None):
    path=Path(path);name=name or path.name
    if not name or Path(name).name!=name:raise ValueError('GitHub release requires one asset filename')
    n=path.stat().st_size
    if n>=2**31:raise ValueError(f'Asset exceeds GitHub per-file size: {name}')
    checksum=digest(path)
    with lock('names',name) as guard:
        # A stale, interrupted claim or a legacy uploader may have succeeded without its receipt.
        old_claim=WORK/'claims'/(name_key(name)+'.json')
        if old_claim.is_file():
            refresh_release(read(old_claim)['release_id'])
        elif other_native_upload(name):
            snapshot(True)
        route_order = ('academic','direct','clash') if os.environ.get('W62_E_RELEASE_UPLOAD_ROUTE') == 'academic' else ('direct','academic','clash')
        routes=iter(route_order)
        while True:
            r,volume=reserve(name,n,checksum)
            if r is not None:
                v=dict(id=r['release_id'],tag=r['release_tag'],url=r['release'])
                fresh=get(f"{API}/releases/assets/{r['id']}",'--jq',ASSET_FIELDS,optional=True)
                if fresh is None or fresh['name']!=name:
                    refresh_release(r['release_id']);continue
                if fresh['state']=='starter':
                    retire_failed_starter(r,name,n,checksum);refresh_release(r['release_id']);continue
                result=uploaded(fresh,v,name,n,checksum)
                (WORK/'claims'/(name_key(name)+'.json')).unlink(missing_ok=True)
                return result
            route=next(routes,None)
            if route is None:raise TransportFailure('No D57 transfer route confirmed the asset: '+name)
            endpoint=f"https://uploads.github.com/{API}/releases/{volume['id']}/assets?name={quote(name,safe='')}"
            send=network(route,['api','--method','POST',endpoint,'-H','Content-Type: application/octet-stream',
                                '--input',path,'--jq',ASSET_FIELDS],(guard.fileno(),))
            if not send.returncode:
                # uploads.github.com returns the canonical asset metadata in the successful POST.
                try:
                    reported=json.loads(send.stdout)
                except json.JSONDecodeError as exc:
                    raise TransportFailure('Incomplete upload response; retain the existing claim: '+name) from exc
                if not isinstance(reported,dict) or type(reported.get('id')) is not int or reported['id'] < 1:
                    raise TransportFailure('Upload response has no asset ID; retain the existing claim: '+name)
                source='github_upload_post_response'
                if any(reported.get(k) is None for k in ('name','state','size','digest','browser_download_url')):
                    partial=reported
                    reported=get(f"{API}/releases/assets/{partial['id']}",'--jq',ASSET_FIELDS)
                    identity=('id','name','state','size','digest','browser_download_url')
                    if any(partial.get(k) is not None and partial[k] != reported.get(k) for k in identity):
                        raise ValueError('Exact-ID metadata conflicts with the upload response: '+name)
                    source='github_exact_id_after_incomplete_post_response'
                result=uploaded(reported,volume,name,n,checksum)
                result.update(transfer_route=route, verification_source=source)
                remember(reported,volume)
                claim=WORK/'claims'/(name_key(name)+'.json')
                claim.unlink(missing_ok=True)
                return result
            # Reconcile only the volume targeted by the interrupted request.
            inv=refresh_release(volume['id'])
            if name in inv['assets']:continue
            saturated=next(x for x in inv['volumes'] if x['id']==volume['id'])['observed_count']>=LIMIT
            if not saturated and not transient(send.stderr):raise RuntimeError(send.stderr.strip())


def receipt_volumes(items, primary):
    unique={}
    for item in items:
        u=urlparse(item.get('release') or primary)
        key=u.path.rsplit('/',1)[-1]
        if valid_tag(key):
            unique[key]=dict(tag=key,url=u.geturl(),id=item.get('release_id',PRIMARY_ID if key==PRIMARY else None))
    return list(unique.values())


def verified_receipt(delivered, inventory=None):
    if delivered.get('status')!='verified':return False
    assets=delivered.get('assets',[])
    if not assets:return False
    try:inv=inventory if inventory is not None else snapshot()
    except TransportFailure:return False
    present=set()
    known={v['id']:v for v in inv['volumes']}
    urls={v['url'] for v in inv['volumes']}
    if delivered.get('release') not in urls or delivered.get('primary_release',ORIGIN+'/releases/tag/'+PRIMARY)!=ORIGIN+'/releases/tag/'+PRIMARY:return False
    for item in assets:
        row=inv['assets'].get(item['name'])
        if not row or row['state']!='uploaded' or row['release_id'] not in known:return False
        v=known[row['release_id']];present.add(v['id'])
        if row['release']!=v['url'] or row['release_tag']!=v['tag']:return False
        if (row['id']!=item.get('asset_id',item.get('id')) or row['size']!=item['size'] or row['digest']!=item['digest']
               or row['browser_download_url']!=item.get('url',item.get('browser_download_url')) or
               item.get('release_id',v['id'])!=v['id'] or item.get('release_tag',v['tag'])!=v['tag']
               or item.get('release',v['url'])!=v['url']):return False
    declared=delivered.get('release_volumes')
    if declared is not None:
        if {r.get('id') for r in declared}!=present:return False
        if any(known[r['id']]['url']!=r.get('url') or known[r['id']]['tag']!=r.get('tag') for r in declared):return False
    return True

