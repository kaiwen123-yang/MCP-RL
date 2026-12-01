"""Resolve owner's closed-source manifests to verified Release ZIP members on the live D57 node."""
from functools import lru_cache
import re
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

BASE=Path('/root/autodl-tmp')
CONTROL=BASE/'MCP-RL-w62-control'
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
DATA=CONTROL/REL/'control'
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
sys.path.insert(0,str(CONTROL/'scripts'))
from s1_w57_release_parts import groups_for,source_signature
from disturbance_closure import groups as disturbance_groups, nominal_pin
import owner_members


@lru_cache(maxsize=8)
def _owner_notice(path, identity):
    return json.loads(path.read_bytes())


def read(p):
    path = Path(p)
    if path.name == 'retirement-candidates.json':
        st = path.stat()
        # The owner atomically replaces notices as dependencies change. Each new
        # identity is parsed independently; every original retains its own checks.
        return _owner_notice(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return json.loads(path.read_bytes())

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@lru_cache(None)
def published_members(receipt):
    d=read(receipt)
    if not owner_members.verified_publication(d):return {}
    sources=[(key,Path(value)) for key,value in d['roots'].items()]
    parts=[a for a in d['assets'] if '-originals-' in a['name'] and a['name'].endswith('.zip')]
    # The same renderer publishes native missions, B0 developments and history shuttles
    # under different filenames; the returned remote video digest binds the actual file.
    videos=[Path(p) for p in owner_members.direct_videos(d)]
    material_first = d.get('archive_order') == 'material_chunks_first'
    for excluded in [*videos,None]:
        try:groups,n=groups_for(sources,excluded,512*1024**2,material_first=material_first)
        except FileNotFoundError:return {}
        if n!=d['original_file_count'] or len(groups)!=len(parts):continue
        members={}
        for group,part in zip(groups,parts,strict=True):
            if source_signature(group)!=part['source_signature'] or not part['digest'].startswith('sha256:'):break
            for member,p in group:
                members[str(p)]=owner_members.part_identity(d,{'member':member,'asset':part['name'],'asset_sha256':part['digest'][7:]})
        else:
            return members
    return {}



def evidence_for_control():
    out=[]
    by_key={}
    for f in (DATA/'attempts').glob('*.json'):
        record=read(f)
        name=record['attempt'];lease=POOL/(name+'.json');receipt=DATA/'delivery'/(name+'.json')
        if not receipt.is_file() or read(receipt)['status']!='verified' or read(lease)['state']!='ended':continue
        parts=name.split('-');role=parts[1]
        if role not in ('c0','reduced','d'):continue
        if role in ('c0','reduced') and record['stage_status']!='passed':continue
        case,stage=parts[-2:]
        method=role if role!='d' else 'd'
        label=tuple(parts[2:-3]) if role=='d' else ()
        by_key[(method,case,stage,label)]=record
    # Compute the previously registered matched full qualification observations before
    # retiring their raw rows. E/D gates read the retained result and resolved case identity.
    for (method,case,stage,label),rec in list(by_key.items()):
        if method not in ('c0','reduced'):continue
        other=by_key.get(('c0' if method=='reduced' else 'reduced',case,stage,()))
        if not other:continue
        name=rec['attempt'];receipt=DATA/'delivery'/(name+'.json')
        raw=Path(rec['raw'])
        matched=DATA/'comparisons'/f'X-{case}-{stage}.json'
        if not matched.exists():
            matched.parent.mkdir(exist_ok=True,parents=True)
            def one(a):
                f=Path(a['raw'])/'trajectory.npz'
                with np.load(f) as z:
                    times=z['time'];phase=z['phase'];forces=z['actual_grf'];feet=z['feet']
                    dt=np.diff(times); ref=z['command_velocity'];q=z['qpos'];v=z['qvel']
                    soft=(feet[:,:,0]>=.8+np.sqrt(.001)/2)&(feet[:,:,0]<=2.2-np.sqrt(.001)/2)&(np.abs(feet[:,:,1])<=.6-np.sqrt(.001)/2)
                    per=[]
                    for p in np.unique(phase):
                        mask=phase[:-1]==p
                        per.append(dict(phase=int(p),duration_s=float(dt[mask].sum()),
                            soft_loaded_foot_time_s=float((dt[mask,None]*(soft[:-1][mask]&(forces[:-1,:,2][mask]>1))).sum()),
                            tracking_ise=float((dt[mask]*np.sum((v[:-1,:2][mask]-ref[:-1,:2][mask])**2,axis=1)).sum()),
                            min_base_z_m=float(q[:-1,2][mask].min()) if np.any(mask) else None))
                return dict(attempt=a['attempt'],stage_status=a['stage_status'],physics_s=a['clock_s'],phase=per,
                            full_moving=a['video'],control=a['control'],source_trajectory_sha256=sha(f))
            vals={x['attempt'].split('-')[1]:one(x) for x in (rec,other)}
            tmp=matched.with_suffix('.pending');tmp.write_text(json.dumps(dict(case=case,stage=stage,by_controller=vals),indent=2)+'\n');tmp.replace(matched)
        out.append(dict(exact_source_directory=str(raw),release_receipt=str(receipt),release_receipt_sha256=sha(receipt),
                       archive_member_prefix='episode/',closed_consumers=['same-case X execution comparison','stage qualification; own compact prerequisite retained',
                       'measured soft-force coverage, normal bounds and terminal records','500Hz trajectory and phase comparison','post-release video and PTS'],current_downstream_dependencies=[],
                       local_evidence=str(matched),qualification=rec['stage_status']))
    for rec,receipt,comparison in disturbance_groups(DATA):
        out.append(dict(exact_source_directory=rec['raw'],release_receipt=str(receipt),release_receipt_sha256=sha(receipt),
             archive_member_prefix='episode/',closed_consumers=['original stage evaluation',
             'all eligible methods measured on same physical clock','complete stored video and Release'],
             current_downstream_dependencies=[],local_evidence=str(comparison),qualification=rec['stage_status']))
    # Release whole original-run chunk groups progressively; each case's published
    # part signatures remain verifiable until that complete group is accepted by H.
    bd_out=[]
    for matched in (DATA/'comparisons').glob('BD-original-*.json'):
        table=read(matched)['by_method']
        if len(table)!=4:continue
        for d in table.values():
            name=d['attempt'];raw=Path(d['raw']);rec=Path(d['release_receipt'])
            if not any(raw.glob('material-[0-9][0-9][0-9][0-9].npz')):continue
            if read(POOL/(name+'.json'))['state']!='ended' or d['status']!='passed' or sha(rec)!=d['release_receipt_sha256']:continue
            bd_out.append((d['initial_eligible_native_chunks_allocated_B'],name,dict(
                exact_source_directory=str(raw),release_receipt=str(rec),release_receipt_sha256=sha(rec),
                archive_member_prefix='episode/',closed_consumers=['Completed original E30/E60/E300/E600 ladder for all eight case/combination pairs',
                      'Full common-stage matched motion and stored video/PTS, original trajectory and model retained'],
                current_downstream_dependencies=[],local_evidence=str(matched),qualification='passed',numbered_bd_chunks=True)))
    bd_size=0
    for size,name,candidate in sorted(bd_out):
        if bd_size and bd_size+size>8*1024**3:break
        out.append(candidate);bd_size+=size
    return out


def is_numbered_chunk(path,root):
    return re.fullmatch(r'(?:material|physical|w55-f/control)-[0-9]+\.npz',path.relative_to(root).as_posix()) is not None


def owner_documents():
    # Every lane can publish the same per-root consumer closure record. Input paths outside
    # its W62 checkout, checkpoints and explicitly retained roots stay on the execution node.
    docs=[]
    for repo in [BASE/'MCP-RL-w62',BASE/'MCP-RL-w62-learning',BASE/'MCP-RL-w62-motion',CONTROL]:
        local=repo/REL
        for p in local.glob('**/retirement-candidates.json'):
            if not p.is_file():continue
            if repo.name=='MCP-RL-w62' and (BASE/'MCP-RL-w62-learning'/p.relative_to(repo)).is_file():continue
            notice=read(p)
            protected=owner_members.protected(notice)
            for candidate in notice.get('candidates',[]):
                x=dict(candidate)
                root=Path(x['exact_source_directory'])
                if not any(root.is_relative_to(base) for base in [BASE/'MCP-RL-w62-learning',BASE/'MCP-RL-w62-motion',BASE/'MCP-RL-w62',CONTROL]):continue
                if any(root.is_relative_to(held) or held.is_relative_to(root) for held in protected):continue
                receipt=repo/x['release_receipt']
                if not receipt.is_file() or x.get('current_downstream_dependencies')!=[] or not x.get('closed_consumers'):continue
                x.update(release_receipt=str(receipt),local_evidence=str(p))
                docs.append(x)
    return docs


def condition(candidate):
    path=Path(candidate['local_evidence'])
    if not path.is_file():return False
    if path.name=='retirement-candidates.json':
        for x in read(path).get('candidates',[]):
            if (x.get('exact_source_directory')==candidate['exact_source_directory'] and x.get('current_downstream_dependencies')==[]
                and x.get('release_receipt_sha256')==candidate['release_receipt_sha256']):return True
        return False
    facts=read(path)
    return candidate.get('qualification')=='passed' and ('by_method' in facts or all(v['stage_status']=='passed' for v in facts['by_controller'].values()))


def list_candidates():
    published_members.cache_clear()
    rows=[]
    latest_owner_state.cache_clear()
    owned_members.cache_clear()
    for d in [*evidence_for_control(),*owner_documents()]:
        root=Path(d['exact_source_directory'])
        receipt=Path(d['release_receipt'])
        if (not root.is_dir() or root.is_symlink() or not receipt.is_file() or sha(receipt)!=d['release_receipt_sha256'] or not condition(d)):continue
        if not any(p.is_file() and not p.is_symlink() for p in root.rglob('*')):continue
        owned=Path(d['local_evidence']).name=='retirement-candidates.json'
        members=owner_members.resolve(d,published_members) if owned else published_members(str(receipt))
        release=read(receipt)['release']
        for path,part in members.items():
            p=Path(path)
            if not p.is_relative_to(root) or not p.is_file() or p.is_symlink():continue
            if not owned and not part['member'].startswith(d['archive_member_prefix']):continue
            if d.get('numbered_bd_chunks') and not is_numbered_chunk(p,root):continue
            if (p.suffix in ('.pt','.pth','.safetensors') or p.name.startswith('resume-state')) and not (owned and p.name=='rng-end.pt'):continue
            row=dict(path=path,kind='verified_closed_W62_native_source',source=str(receipt),
                     directory=str(root),owner_notice=d,part=part,release=release)
            if 'sha256' in part:row.update(sha256=part['sha256'],size=part['size'])
            rows.append(row)
    return rows


@lru_cache(None)
def latest_owner_state(receipt,notice_hash,evidence,root):
    if not Path(receipt).is_file() or sha(receipt)!=notice_hash or not Path(evidence).is_file():return False
    if Path(evidence).name=='retirement-candidates.json':
        notice=read(evidence)
        if any(Path(root).is_relative_to(held) or held.is_relative_to(Path(root)) for held in owner_members.protected(notice)):return False
        return any(d.get('exact_source_directory')==root and d.get('current_downstream_dependencies')==[] and
              d.get('release_receipt_sha256')==notice_hash and owner_members.successor_valid(dict(d,release_receipt=receipt)) for d in notice.get('candidates',[]))
    facts=read(evidence)
    return 'by_method' in facts or all(v['stage_status']=='passed' for v in facts['by_controller'].values())


@lru_cache(None)
def owned_members(evidence,root,rec):
    entry=next(x for x in read(evidence)['candidates'] if x['exact_source_directory']==root)
    entry=dict(entry,local_evidence=evidence,release_receipt=rec)
    return owner_members.resolve(entry,published_members)


def valid_row(row):
    d=row['owner_notice'];p=Path(row['path'])
    if d.get('numbered_bd_chunks') and not is_numbered_chunk(p,Path(row['directory'])):return False
    return (not nominal_pin(p,DATA/'comparisons') and p.is_relative_to(row['directory']) and
            latest_owner_state(row['source'],d['release_receipt_sha256'],d['local_evidence'],row['directory']) and
            (owned_members(d['local_evidence'],row['directory'],row['source']) if Path(d['local_evidence']).name=='retirement-candidates.json' else published_members(row['source'])).get(row['path'])==row['part'])

