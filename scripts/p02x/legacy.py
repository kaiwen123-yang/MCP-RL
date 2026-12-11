"""Read-only check of W61 and W63 delivery manifests against original GitHub asset IDs."""
from collections import Counter, defaultdict
import json, subprocess, sys
from pathlib import Path
from .storage import REPO, GH, ROOT, BASE, WORK, KEYS, save, now, live_check, sha, read
from w63.next.reconcile import prove

def scan(inventory):
    groups=defaultdict(dict)
    def add(x):
        a={k:x[k] for k in KEYS}
        tag=a['browser_download_url'].split('/download/')[1].split('/')[0]
        old=groups[tag].setdefault(a['id'],a)
        if old!=a:
            raise ValueError("conflicting receipt")
    for r in inventory['roots'].values():
        for x in r.get('local_asset_metadata',[]): add(x)
    for r in inventory['release_indexes'].values():
        for x in r['assets']: add(x)
    study=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12'
    n=0
    for p in (study/'w61').rglob('delivery/*.json'):
        data=read(p)
        if data.get('status')!='verified': continue
        n+=1
        for x in data['assets']:
            add(dict(x,id=x.get('asset_id',x.get('id')),browser_download_url=x.get('url',x.get('browser_download_url'))))
    known={t.split()[2]:t.split('\t')[1] for t in subprocess.check_output(
        ['git','ls-tree','-r','HEAD','--',str((study/'w63').relative_to(ROOT))],text=True).splitlines()}
    other, missing=[],[]
    for root in (BASE/'MCP-RL-w63', *sorted(BASE.glob('MCP-RL-w63-*-runtime'))):
        w=root/'work/w63'
        for d in sorted((w/'jobs').iterdir()):
            if (w/'published'/d.name/'complete.json').is_file(): continue
            for f in d.rglob('*'):
                if not f.is_file(): continue
                h=subprocess.check_output(['git','hash-object',str(f)],text=True).strip()
                if h in known: other.append(dict(name=d.name+'/'+f.name,git=known[h],sha256=sha(f.read_bytes())))
                else: missing.append(d.name+'/'+f.name)
    return groups,dict(w61_delivery_receipts=n,git_originals=other,unbound=missing)

def reconcile():
    groups,summary=scan(read(WORK/'storage/inventory.json'))
    checked={}
    for tag,expected in sorted(groups.items()):
        local=WORK/'storage'/('live-'+tag+'.json')
        if local.exists():
            remote=read(local)
        else:
            r=subprocess.run([GH,'api',f'repos/{REPO}/releases/tags/{tag}'],capture_output=True)
            if r.returncode:
                print(tag,r.stderr.decode()[-240:],flush=True)
                checked[tag]=dict(verified=0,absent=[],unresolved=len(expected))
                continue
            data=json.loads(r.stdout)
            if data['tag_name']!=tag or data['draft']: raise ValueError('release binding')
            remote=dict(assets=[{k:a[k] for k in (*KEYS,'state')} for a in data['assets']],at=now())
            save(local,remote)
        idx={a['id']:a for a in remote['assets']}
        present=[a for n,a in expected.items() if n in idx]
        if present: prove(present,remote)
        checked[tag]=dict(verified=len(present),bytes=sum(a['size'] for a in present),
                          absent=[x['name'] for n,x in expected.items() if n not in idx],remote_assets=len(idx))
        print(tag,checked[tag]['verified'],len(checked[tag]['absent']),flush=True)
    return dict(ok=all(not a.get('unresolved') for a in checked.values()),checked=checked,**summary)

if __name__=='__main__':
    report=reconcile()
    save(WORK/'storage/legacy.json',report)
    print(json.dumps(report))
