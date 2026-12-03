"""Read both archive endpoints' receipts before permitting the post-retirement W63 generation."""
import hashlib
import json
from pathlib import Path

ARCHIVE=Path('/root/autodl-tmp/.mcp-rl-w63-h-20261203')
INDEPENDENT=Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130/batch-0239')
REQUIRED={'legacy','w62','w62-control','w62-extra','w63','w63-jobs'}
SERIAL='6063F4DA'
PHASE='H_verified_D57_retired'
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as body:return hashlib.file_digest(body,'sha256').hexdigest()
def cohort(directory,entry):
    meta=read(directory/'manifest-meta.json');h=read(directory/'H-client-final.json')
    complete=read(directory/'complete-H-proof.json');server=read(directory/'D57-final.json')
    key=meta['sha256'];n=meta['files'];size=meta['logical_bytes']
    counts=server['counts']
    observed=[digest(directory/'source-manifest.jsonl.gz'),h['source_manifest_sha256'],server['manifest_sha256'],complete['manifest_sha256'],entry['manifest_sha256']]
    if set(observed)!={key}:raise ValueError('Source manifest mismatch: '+directory.name)
    if not h.get('authorized') or h.get('phase')!=PHASE or complete['serial']!=SERIAL or not complete['all_readback']:
        raise ValueError('Incomplete H readback or D57 retirement: '+directory.name)
    if h['files']!=n or server['files']!=n or [complete[k] for k in ('files','bytes','objects')]!=[n,size,meta['objects']]:
        raise ValueError('Source object counts mismatch: '+directory.name)
    if sum(r[1] for r in counts)!=n or sum(r[2] for r in counts)!=size or any(r[0]=='selected' for r in counts):
        raise ValueError('D57 retirement does not close original files: '+directory.name)
    if h['outcomes']!=counts or not h['H_final_sha256'] or h['H_final_sha256']!=entry['H_final_sha256'] or not h['D57_final_sha256']==entry['D57_final_sha256']==digest(directory/'D57-final.json'):
        raise ValueError('H/D57 terminal digest mismatch: '+directory.name)
    return dict(name=entry['name'],manifest_sha256=key,files=n,bytes=size,freed_bytes=sum(r[3] for r in counts),
                H_final_sha256=h['H_final_sha256'],D57_final_sha256=h['D57_final_sha256'])
def verify():
    final=ARCHIVE/'completion.json'
    if not final.is_file():raise RuntimeError('Archive aggregate has not closed: '+str(final))
    r=read(final)
    if r['phase']!=PHASE or r['serial']!=SERIAL:raise ValueError('Wrong archive phase/drive')
    scopes=r['scopes']
    if not REQUIRED.issubset(scopes) or len(set(scopes))!=len(scopes):raise ValueError('Missing original archive scopes')
    names=[]
    for scope in scopes:
        if Path(scope).name!=scope:raise ValueError('Invalid archive scope')
        names.extend(read(ARCHIVE/(scope+'-cohorts.json')))
    listed={x['name']:x for x in r['cohorts']}
    if len(names)!=len(set(names)) or len(listed)!=len(names) or set(names)!=set(listed):raise ValueError('Independent cohort lists disagree')
    rows=[cohort(ARCHIVE/n,listed[n]) for n in names]
    independent=r['independent_0239']
    if independent['name']!='migration-20261130-w62-closed-0239':raise ValueError('Independent 0239 identity mismatch')
    item=cohort(INDEPENDENT,independent)
    if item['files']!=independent['files'] or item['bytes']!=independent['logical_bytes'] or read(INDEPENDENT/'D57-final.json')['counts']!=independent['outcomes']:
        raise ValueError('Independent 0239 receipt totals differ')
    total=sum(x['files'] for x in rows);freed=sum(x['freed_bytes'] for x in rows)
    if (total,freed)!=(r['total_source_files'],r['total_freed_bytes']):raise ValueError('Archive batch totals differ')
    return dict(path=str(final),sha256=digest(final),scopes=scopes,cohorts=len(rows),source_files=total,freed_bytes=freed,
                serial=SERIAL,phase=PHASE,independent_0239=item)
