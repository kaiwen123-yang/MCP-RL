"""Retire only closed, published speed-study bulk arrays; keep online training and inputs."""
from pathlib import Path
import json,sys
import cold_media as transfer
from column_build import W,ROOT,digest
from register import E,read,save
POOL=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
# None of these is a production, upstream reference, build or checkpoint tree.
ROOTS=(W/'full/v1/A',W/'full/v1/B',W/'full/v2/A',W/'full/v2/B',
       W/'vector-full/vector/A',W/'vector-full/vector/B',W/'vector-full/v1/A',W/'vector-full/v1/B',
       W/'native-originals/w61-e-execution-speed-v2-native-a-e30',W/'vector-run/native-originals/w61-e-vector-physics-native-a-e30')
KINDS={'.npz','.jsonl','.bin','.mjb','.log'}
def pathname(rel):
    p=W/rel
    if p.resolve()!=p or p.is_symlink() or p.suffix not in KINDS or not any(p.is_relative_to(root) for root in ROOTS):
        raise ValueError('File is not a closed speed-study trajectory or bulk process product')
    return p
def prepare():
    if transfer.MANIFEST.exists():return read(transfer.MANIFEST)
    for label in ('parallel-pair','parallel-native','parallel-native-lookup','vector-pair','vector-native','vector-native-lookup'):
        f=E/f'release-{label}.json'
        if not f.is_file() or read(f)['status']!='verified':raise ValueError('Original release still pending: '+label)
    for label in ('w61-e-speed-v2-full','w61-e-execution-speed-v2-native-a-e30','w61-e-speed-v2-vector','w61-e-vector-physics-native-a-e30'):
        row=read(POOL/(label+'.json'))
        if row['state']!='ended':raise ValueError('Physical job is still using its originals: '+label)
    if not (E/'vector/native.json').is_file() or not (E/'vector/first-production.json').is_file():raise ValueError('Production verification or native comparison is still active')
    rows=[]
    for root in ROOTS:
        for f in sorted(root.rglob('*')):
            if f.suffix not in KINDS or not f.is_file() or f.is_symlink():continue
            rel=f.relative_to(W);p=pathname(rel)
            rows.append(dict(relative=str(rel),sha256=digest(p),identity=transfer.info(p)))
    value=dict(root=str(W),product='w61-e-execution-speed-v2-closed-physics-originals',files=rows,
        accepted_release_receipts=[str(E/f'release-{label}.json') for label in ('parallel-pair','parallel-native','vector-pair','vector-native','vector-native-lookup')],
        retained='All normal W61 training/final outputs, v1 comparison sources, model checkpoints, selected runtime images, sampled inputs, scientific identities and concise receipts stay online.')
    save(transfer.MANIFEST,value);return value
if __name__=='__main__':
    transfer.MANIFEST=W/'cold-physics-manifest.json';transfer.LEDGER=W/'cold-physics-retired.jsonl';transfer.FINAL=E/'h-retired-physics-samples.json'
    transfer.prepare=prepare;transfer.pathname=pathname
    if sys.argv[1]=='stream':transfer.stream()
    elif sys.argv[1]=='retire':transfer.retire()
    else:
        m=prepare();print(json.dumps(dict(manifest_sha256=digest(transfer.MANIFEST),files=len(m['files']),logical_bytes=sum(x['identity'][2] for x in m['files']))))
