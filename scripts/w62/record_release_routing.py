"""Record the real publisher adoption, GitHub inventory and source identities after the cutover."""
from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from w62 import release_volumes as router

BASE=Path('/root/autodl-tmp')
REL=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
E=BASE/'MCP-RL-w62-learning'
MOTION=BASE/'MCP-RL-w62-motion'
PUB=BASE/'MCP-RL-w62-publish'
D57=BASE/'MCP-RL-w62'
CONTROL=BASE/'MCP-RL-w62-control'


def read(p):return json.loads(p.read_text())


def evidence_roots():
    return dict(material=(D57/REL/'material/delivery'),joint=(D57/REL/'joint/delivery'),
                motion=MOTION/REL/'motion/delivery',control=CONTROL/REL/'control/delivery',
                learning=E/REL/'learning/w62-e-b0-execution-v1/runs/93c793039076/delivery',
                value=PUB/REL/'material/delivery',A1_value_native=BASE/'MCP-RL-w62-value'/REL/'material/delivery')


def collect():
    inv=router.snapshot(True);services=router.WORK/'services'
    expected=router.digest(ROOT/'scripts/w62/release_volumes.py').removeprefix('sha256:')
    starts={lane:read(services/(lane+'.json')) for lane in ('af','motion','control')}
    e_impl=next((E/'work/w62/snapshots/93c793039076').glob('work/w62/learning/*/publisher-implementation.json'))
    e=read(e_impl)
    if e['implementations'][str(E/'scripts/w62/release_volumes.py')]!=expected:
        raise ValueError('E administrative runtime has not yet adopted the current capacity router')
    for lane,d in starts.items():
        if d['router_sha256']!=expected:raise ValueError('Runtime is awaiting the final administrative source: '+lane)
    for name in ('af','control'):
        path=Path('/proc')/str(starts[name]['pid'])
        if not path.is_dir():raise ValueError('Administrative publisher not found: '+name)
    roots=evidence_roots()
    unique={};counts={};representatives={}
    for lane,base in roots.items():
        checked=0
        for p in sorted(base.glob('*.json')):
            d=read(p)
            if d.get('status')!='verified' or (lane=='value' and 'A2-E-value' not in d.get('label','') and 'A1-' not in d.get('label','')):continue
            if not router.verified_receipt(d,inv):
                # A physical result can close just after the initial paginated snapshot.
                inv=router.snapshot(True)
                if not router.verified_receipt(d,inv):raise ValueError('Remote asset identity differs from '+str(p))
            checked+=1
            for a in d['assets']:
                actual=inv['assets'][a['name']]
                unique[actual['id']]={k:actual[k] for k in ('id','name','release_id','release_tag','size','digest','browser_download_url')}
                representatives.setdefault(lane,unique[actual['id']])
        counts[lane]=checked
    incoming=roots['joint']/'w62-f16-v4-train-alternating-6283-02.json'
    f=read(incoming)
    accepted=f['assets'][0]
    if not router.verified_receipt(f,inv):raise ValueError('The new native F original is not verified')
    by_id=router.get(f"{router.API}/releases/assets/{accepted['asset_id']}",'--jq',router.ASSET_FIELDS)
    if by_id['digest']!=accepted['digest'] or by_id['size']!=accepted['size']:raise ValueError('F physical original changed')
    reused=read(services/'motion-existing.json')['confirmed']
    old=router.get(f"{router.API}/releases/assets/{reused['asset_id']}",'--jq',router.ASSET_FIELDS)
    if old['digest']!=reused['digest'] or old['size']!=reused['size'] or old['state']!='uploaded':raise ValueError('Existing motion movie changed')
    # The routed D writer may be publishing another long bundle. Only closed physical
    # receipts enter the scientific totals; an acknowledged partial part can demonstrate transport.
    d_actual=[]
    for p in roots['control'].glob('*.json'):
        rec=read(p)
        if not rec.get('release_volumes'):continue
        for asset in rec['assets']:
            if asset.get('release_id') and inv['assets'].get(asset['name'],{}).get('id')==asset.get('asset_id'):
                d_actual.append((asset['verified_unix_s'],p,asset,rec['status']))
    if not d_actual:raise ValueError('No physical D original has yet been acknowledged on the new route')
    _,native_receipt,native_asset,native_status=min(d_actual,key=lambda item:item[0])
    current=router.get(f"{router.API}/releases/assets/{native_asset['asset_id']}",'--jq',router.ASSET_FIELDS)
    if current['digest']!=native_asset['digest'] or current['size']!=native_asset['size']:raise ValueError('Native D upload mismatch')
    a1_receipt=roots['A1_value_native']/'w62-A1-heldout-world-response-v1.json'
    a1=read(a1_receipt);a1_asset=a1['assets'][0]
    remote_a1=router.get(f"{router.API}/releases/assets/{a1_asset['asset_id']}",'--jq',router.ASSET_FIELDS)
    if not router.verified_receipt(a1,inv) or remote_a1['digest']!=a1_asset['digest'] or remote_a1['size']!=a1_asset['size']:
        raise ValueError('A1 legal-sensor original not confirmed')
    hbase=BASE/'.mcp-rl-w62-closed-20261130/batch-0061'
    hproof=read(hbase/'complete-H-proof.json');hfinal=read(hbase/'D57-final.json');hack=read(hbase/'H-client-final.json')
    if not hproof['all_readback'] or hfinal['manifest_sha256']!=hproof['manifest_sha256'] or hack['source_manifest_sha256']!=hproof['manifest_sha256']:
        raise ValueError('H source/receiver integrity receipts disagree')
    live=next(p for p in inv['volumes'] if p['number']==1)
    h=read(BASE/'.mcp-rl-w62-closed-20261130/state.json')
    public=router.get(f'{router.API}/releases/{router.PRIMARY_ID}','--jq','{id,html_url,body}')
    if router.PUBLIC_REL.as_posix() not in public['body']:raise ValueError('Primary Release does not link the actual catalog')
    return dict(schema='w62_release_routing_adoption_v1',observed_at=router.timestamp(),
        primary=live['url'],primary_id=live['id'],primary_asset_count=live['observed_count'],
        observed_release_count=len(inv['volumes']),all_remote_count=len(inv['assets']),
        remote_uploaded=sum(a['state']=='uploaded' for a in inv['assets'].values()),
        remote_starters=sum(a['state']=='starter' for a in inv['assets'].values()),
        total_remote_bytes=sum(a['size'] for a in inv['assets'].values()),
        limit_per_release=router.LIMIT,github_limit_source='https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas',
        capacity_method='Lock and reserve per actual asset before uploading; reconcile all registered release IDs at capacity. Only an actually full set creates a successor.',
        normal_publisher_sha256=router.digest(ROOT/'scripts/publish_s1_w59.py'),router_sha256=expected,
        routed_D_original=dict(asset=native_asset,physical_receipt=str(native_receipt),bundle_status=native_status),
        A1_accepted=dict(receipt=str(a1_receipt),asset=a1_asset,member_count=a1['original_file_count']),
        normal_entries=dict(AF='w62.publish_material_joint',BC='w62.motion.publish',D='scripts/w62/deliver_control.py --watch',
                            E='w62.learning.publish 93c793039076',A_value='w62.material.value_publish and w62.material.revisit_publish use publish_file'),
        shared_registry=str(router.WORK),services=starts,E_publisher=e,
        published_receipts_verified_by_lane=counts,unique_assets_in_complete_receipts=len(unique),
        representative_exact_api_identities=representatives,accepted_new_original=accepted,accepted_receipt=str(incoming),
        existing_motion_asset_id=reused['asset_id'],matched_existing_movie=reused,
        H=dict(source_pid=h['pid'],source_status=h['state'],verified_batches_before_observation=len(h['completed']),
               exercised_batch=hbase.name,H_verified_paths=hproof['files'],H_verified_objects=hproof['objects'],
               H_logical_bytes=hproof['bytes'],D57_dispositions=hfinal['counts'],H_final_sha256=hack['H_final_sha256'],
               validates='Authenticated release ID and tag, asset ID, state, bytes, digest and exact download URL before H readback and retirement.'),
        index=router.PUBLIC_REL.as_posix(),new_physics=0,new_policy_updates=0)


if __name__=='__main__':
    record=collect()
    path=ROOT/REL/'control/release-routing-live.json'
    router.write(path,record)
    print({k:record[k] for k in ('observed_at','primary_id','primary_asset_count','observed_release_count','unique_assets_in_complete_receipts','total_remote_bytes')})

