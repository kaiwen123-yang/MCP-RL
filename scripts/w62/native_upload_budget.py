"""Enumerate canonical W62 learned native ZIPs and charge only their unsigned members."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
import re
from pathlib import Path
from statistics import median
import time

from s1_w57_release_parts import groups_for, source_signature
from w62.afternoon_delivery import additional_originals

OWNER=Path('/root/autodl-tmp/MCP-RL-w62')
LEARN=OWNER.parent/'MCP-RL-w62-learning'
REV='93c793039076'
STUDY='w62-e-b0-execution-v1'
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning')/STUDY
SNAP=LEARN/'work/w62/snapshots'/REV
LEDGER=SNAP/REL
RAW=SNAP/'work/w62/learning'/STUDY
PUB=LEARN/REL/'runs'/REV
PREFIX='w62-E-'+REV+'-'
INV=OWNER/'work/w62/release-volumes/inventory.json'

def read(p):
    return json.loads(p.read_bytes())

def clock(t):
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec='seconds')

def scanned():
    prepared={}
    for p in Path('/dev/shm').glob('w59-parts-*/*.zip.source.json'):
        try: s=read(p)
        except FileNotFoundError: continue
        prepared[p.name.removesuffix('.source.json')]=s
    return prepared

def remote_acks():
    inventory=read(INV)
    signed={n:a for n,a in inventory['assets'].items() if a['state']=='uploaded' and a.get('digest')}
    return inventory,signed

def case_rows():
    rows=[]
    for p in LEDGER.glob('final-evaluation/*/*-v032-*-physical.json'):
        label=p.name.removesuffix('-physical.json')
        r=read(p);raw=Path(r['raw']);receipt=PUB/'delivery'/(PREFIX+label+'.json')
        s=read(receipt) if receipt.is_file() else {}
        media=p.with_name(label+'-media.json')
        mov=Path(read(media)['path']) if media.is_file() else None
        paths=[('episode',raw),('receipt.json',p)]
        for suffix in ('.json','-resolved.json'):
            q=p.with_name(label+suffix)
            if q.is_file():paths.append(('native/'+q.name,q))
        rows.append((label,r,s,mov,paths))
    return rows

def account():
    now=time.time()
    prepared=scanned()
    inv,signed=remote_acks()
    claims={}
    for claim_path in (INV.parent/'claims').glob('*.json'):
        try:
            claim=read(claim_path)
        except FileNotFoundError:
            continue
        if claim.get('size',0)>0 and claim.get('digest','').startswith('sha256:'):
            claims[claim['name']]=claim

    rows=case_rows()
    done_archives=defaultdict(list)
    cases={}; ratios=defaultdict(list); partrows=[];invalid=[];missing=[]
    remote_asset_ids=set()
    for label,r,s,mov,paths in rows:
        key=PREFIX+label
        ref={a['name']:a for a in s.get('assets',[]) if a.get('asset_id') and a.get('digest')}
        verified=s.get('status')=='verified'
        stage=r['stage'].lower()
        meta=dict(stage=stage,case=r['case'],status=s.get('status','none'),full_label_verified=verified,
                  raw_directory=str(paths[0][1]),raw_exists=paths[0][1].is_dir(),movie_receipt=mov is not None,
                  order=s.get('archive_order','default'),receipt_assets=len(ref),receipt_B=sum(a['size'] for a in ref.values()))
        cases[key]=meta
        remote_asset_ids.update(a['asset_id'] for a in ref.values())
        if verified:
            if r['stage_status']!='technical_interruption':done_archives[(r['case'],stage)].append(meta['receipt_B'])
            continue
        if not (paths[0][1]/'trajectory.npz').is_file() or mov is None or not mov.is_file():
            missing.append(dict(label=key,reason='Source directory or expected movie unavailable',roots=meta))
            continue
        groups,count=groups_for(paths,mov,512*1024**2,material_first=meta['order']=='material_chunks_first')
        meta.update(expected_zip_parts=len(groups),expected_original_files=count)
        for i,g in enumerate(groups,1):
            name=f'{key}-originals-{i:03d}.zip'
            sizes=[p.stat().st_size for _,p in g]
            rawbytes=sum(sizes)
            kind='material' if sum(n for (k,p),n in zip(g,sizes) if re.fullmatch(r'episode/material-\d{4}\.npz',k))>rawbytes*.85 else 'mixed'
            a=ref.get(name); remote=signed.get(name)
            ss=source_signature(g)
            if a and a.get('source_signature')!=ss:
                invalid.append(dict(name=name,detail='accepted receipt membership differs from D57 source membership'))
            if a and remote and (a['asset_id'],a['size'],a['digest'])!=(remote['id'],remote['size'],remote['digest']):
                invalid.append(dict(name=name,detail='accepted receipt conflicts with current inventory'))
            sig=a or remote
            if remote:remote_asset_ids.add(remote['id'])
            z=prepared.get(name)
            measured=(z['bytes'] if z and z['source']==ss else None)
            wire_source='prepared_ZIP_source_signature' if measured is not None else None
            claim=claims.get(name)
            if claim and measured is None:
                # reserve() records the actual bytes and hash of the already produced upload,
                # independently of whether its HTTP POST is acknowledged or interrupted.
                measured=claim['size']
                wire_source='last_prepared_name_claim'
            if sig and not (a and a.get('source_signature')!=ss):
                ratios[stage,kind].append([rawbytes,sig['size']])
            bound=sum(n+(n>>12)+(n>>14)+(n>>25)+13+2*len(k.encode())+512 for (k,p),n in zip(g,sizes))+1024
            partrows.append(dict(label=key,name=name,stage=stage,kind=kind,members=len(g),source_B=rawbytes,
                                 wire_if_prepared_B=measured,wire_size_source=wire_source,signed_B=sig['size'] if sig else None,
                                 accepted_by='label' if a else 'inventory' if remote else None,
                                 expected_source_signature=ss,upper_B=bound))
        name=key+'-full.mp4';a=ref.get(name);remote=signed.get(name);sig=a or remote
        if remote:remote_asset_ids.add(remote['id'])
        partrows.append(dict(label=key,name=name,stage=stage,kind='video',members=1,source_B=mov.stat().st_size,
                             wire_if_prepared_B=mov.stat().st_size,wire_size_source='completed_MP4',signed_B=sig['size'] if sig else None,
                             accepted_by='label' if a else 'inventory' if remote else None,upper_B=mov.stat().st_size))
    sample=[p for values in ratios.values() for p in values]
    def ratio(values):
        return sum(v[1] for v in values)/sum(v[0] for v in values)
    for a in partrows:
        if a['signed_B'] is not None:continue
        reference=ratios[a['stage'],a['kind']] or sample
        a['forecast_wire_B']=a['wire_if_prepared_B'] if a['wire_if_prepared_B'] is not None else round(a['source_B']*ratio(reference))
    pending=[a for a in partrows if a['signed_B'] is None]
    staged=[a for a in pending if a['wire_if_prepared_B'] is not None]
    for part in partrows:
        case=cases[part['label']]
        if part['accepted_by']=='inventory':
            case.setdefault('inventory_only_signed',[]).append(part['name'])
        if part['signed_B'] is None:
            case['unsigned_count']=case.get('unsigned_count',0)+1
            case['unsigned_member_B']=case.get('unsigned_member_B',0)+part['source_B']
            case['forecast_wire_B']=case.get('forecast_wire_B',0)+part['forecast_wire_B']

    other=additional_originals(LEDGER,RAW,PUB)
    pool=OWNER.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
    active=[read(f) for f in pool.glob('w62-e-final-*-v032-*.json') if read(f)['state']=='running']
    open_cases=[]
    for r in active:
        case,stage,condition=r['command'][-3:]
        key=PREFIX+r['job'].rsplit('-',1)[0]
        sent=sum(a['size'] for name,a in signed.items() if name.startswith(key+'-originals-') or name==key+'-full.mp4')
        samples=done_archives[case,stage.lower()]
        live=read(RAW/'final-originals'/r['job'].rsplit('-',1)[0]/'live.json')
        expected=round(median(samples))
        group_index=int(live['physical_time_s'])-1
        filename=f'material-{group_index:04d}.npz'
        anchor=(RAW/'final-originals'/r['job'].rsplit('-',1)[0]/filename)
        tails=[]
        for lease_file in pool.glob('w62-e-final-*-v032-*.json'):
            other=read(lease_file)
            if other.get('exit_code')!=0 or other['command'][-3:-1]!=r['command'][-3:-1]:
                continue
            same=RAW/'final-originals'/other['job'].rsplit('-',1)[0]/filename
            if same.is_file():
                seconds=datetime.fromisoformat(other['ended']).timestamp()-same.stat().st_mtime
                if seconds>0:
                    tails.append(seconds)
        timing={}
        if tails and anchor.exists():
            captured=anchor.stat().st_mtime
            timing=dict(anchor=filename,peer_count=len(tails),peer_min=clock(captured+min(tails)),
                        peer_median=clock(captured+median(tails)),peer_max=clock(captured+max(tails)),
                        method='Same case and stage: timestamp of the closed native material block to actual lease end.')
        open_cases.append(dict(label=key,case=case,stage=stage,physical_s=live['physical_time_s'],
                               signed_B=sent,full_archive_reference_count=len(samples),forecast_total_B=expected,physical_completion=timing,
                               forecast_pending_B=max(0,expected-sent)))
    missing_wire=sum(max(0,round(median(done_archives[meta['roots']['case'],meta['roots']['stage']]))-meta['roots']['receipt_B']) for meta in missing)
    other_B=sum(v['remaining_B'] for v in other.values())
    closed=sum(a['forecast_wire_B'] for a in pending)
    total=closed+sum(q['forecast_pending_B'] for q in open_cases)+other_B+missing_wire
    horizon=datetime.fromtimestamp(now).astimezone().replace(hour=6,minute=0,second=0,microsecond=0)
    if horizon.timestamp()<=now:horizon+=timedelta(days=1)
    window=(horizon.timestamp()-now)/3600
    rates={}
    for m in (10,30,60,120,240):
        a=[d for d in signed.values() if now-m*60<=datetime.fromisoformat(d['updated_at'].replace('Z','+00:00')).timestamp()<=now]
        amount=sum(x['size'] for x in a)
        rates[str(m)]=dict(assets=len(a),signed_B=amount,GB_h=amount/1e9*60/m,
                           finish_if_sustained=clock(now+total/amount*m*60) if amount else None)
    return dict(observed=clock(now),catalog_at=clock(inv['checked_unix']),target=horizon.isoformat(),hours_left=window,
          expected_learned_labels=240,closed_labels=len(rows),case_status=dict(Counter(x['status'] for x in cases.values())),
          distinct_receipt_or_inventory_assets_for_closed_labels=len(remote_asset_ids),closed_pending_parts=len(pending),
          unsigned_ZIP_count=sum(x['kind']!='video' for x in pending),unsigned_video_count=sum(x['kind']=='video' for x in pending),
          unsigned_source_B=sum(a['source_B'] for a in pending),signed_wire_B_within_partial_or_ungrouped=sum(a['signed_B'] or 0 for a in partrows),
          prepared_pending_count=len(staged),known_pending_wire_B=sum(a['wire_if_prepared_B'] for a in staged),
          closed_pending_forecast_B=closed,closed_pending_deflate_upper_B=sum(a['upper_B'] for a in pending),
          active_cases=open_cases,other_closed_pending=other,missing_sources=missing,invalid=invalid,
          same_stage_ratio={s+'/'+t:dict(samples=len(v),weighted_ratio=ratio(v)) for (s,t),v in ratios.items() if v},
          total_forecast_B=total,required_GB_h=total/1e9/window,signed_windows=rates,closed_cases=cases,
          pending_parts=pending,scope='Canonical groups use the recorded material-first order. Published parts and standalone movies are counted once; existing signed asset without local label completion still counts as uploaded. Unsigned unprepared ZIP sizes are estimated from signed parts with matching stage/member mix. Native raw member sizes and 06:00 required wire rate are distinct quantities.')

def h_retired_sources(cases):
    """Locate the official H batch for a signed case whose D57 trajectory was retired."""
    from hashlib import sha256
    import sqlite3
    paths={}
    for label, case in cases.items():
        source=Path(case['raw_directory'])/'trajectory.npz'
        if not source.is_file():
            paths[str(source)]=label
    proof={}
    root=Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130')
    for batch in sorted(root.glob('batch-*'),reverse=True):
        if not paths:break
        native=batch/'D57-final.json';hfinal=batch/'H-client-final.json';db=batch/'source.sqlite'
        if not (hfinal.is_file() and native.is_file() and db.is_file()):continue
        hr=read(hfinal); raw=native.read_bytes();dr=json.loads(raw)
        if hr.get('D57_final_sha256')!=sha256(raw).hexdigest() or hr.get('source_manifest_sha256')!=dr.get('manifest_sha256'):
            continue
        with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as conn:
            marks=','.join('?' for _ in paths)
            rows=list(conn.execute("SELECT path,n,h FROM files WHERE status='removed' AND path IN ("+marks+")",list(paths)))
        for path,n,digest in rows:
            key=paths.pop(path)
            proof[key]=dict(batch=batch.name,actual_trajectory_B=n,actual_trajectory_sha256=digest,
                            manifest_sha256=dr['manifest_sha256'],H_final_sha256=hr['H_final_sha256'])
    return dict(retired_with_double_receipt=len(proof), missing_without_file_retirement_record=list(paths.values()),
                trajectory_handoff_proofs=proof,scope='One path per closed case is resolved through the D57 file-specific removed status, SHA-256 and named H final receipt; no H object or retired source is transferred back.')


def save(result):
    destination=OWNER/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/completion-target/native-parts-closeout.json'
    h=h_retired_sources(result['closed_cases']); result['H_closed_source_location']=h
    result['closed_label_acknowledged_B']=sum(v['receipt_B'] for v in result['closed_cases'].values() if v['full_label_verified'])
    controls=Counter()
    for p in LEDGER.glob('final-evaluation/*/*-physical.json'):
        name=p.name.removesuffix('-physical.json')
        if '-v032-' not in name:
            receipt=PUB/'delivery'/(PREFIX+name+'.json')
            controls[read(receipt).get('status','none') if receipt.is_file() else 'none']+=1
    result['nonlearned_native_delivery_labels']=dict(controls)
    previous=[p for p in result['pending_parts'] if p['wire_if_prepared_B'] is not None]
    result['known_wire_breakdown']={k:dict(count=len(a),bytes=sum(v['wire_if_prepared_B'] for v in a))
                                   for k in ('zip','video') for a in [[v for v in previous if ('video' if v['kind']=='video' else 'zip')==k]]}
    temp=destination.with_suffix('.writing')
    temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(destination)
    return destination


if __name__=='__main__':
    result=account()
    print(save(result))
    print(result['observed'],result['case_status'],result['closed_pending_parts'],result['known_wire_breakdown'],
          result['closed_pending_forecast_B'],result['total_forecast_B'],result['required_GB_h'])
    print(result['H_closed_source_location']['retired_with_double_receipt'],result['H_closed_source_location']['missing_without_file_retirement_record'])
