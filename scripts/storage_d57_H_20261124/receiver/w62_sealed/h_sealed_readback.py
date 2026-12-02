"""Select individually published, immutable E material groups for early H readback."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

CTL = Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130')
BASE = CTL.parent
LEARNING = BASE/'MCP-RL-w62-learning'
sys.path.insert(0, str(LEARNING/'scripts'))
from s1_w57_release_parts import groups_for, source_signature

def write(path, value):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False)+'\n')
    tmp.replace(path)

def published_prefixes():
    prefix = next((LEARNING/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning').rglob('retirement-candidates.json')).parent
    for doc in sorted((prefix/'delivery').glob('*.json'), key=lambda p:p.stat().st_mtime_ns, reverse=True):
        d = json.loads(doc.read_bytes())
        if d.get('status')!='partial' or d.get('archive_order')!='material_chunks_first':
            continue
        raw = Path(d['roots']['episode'])
        if not raw.is_relative_to(LEARNING/'work') or not raw.is_dir():
            continue
        material = sorted(raw.glob('material-[0-9][0-9][0-9][0-9].npz'))
        if len(material)<2:
            continue
        seq = []
        for idx, path in enumerate(material):
            if path.name != f'material-{idx:04d}.npz' or path.is_symlink():
                break
            seq.append(('episode/'+path.name,path))
        groups, _ = groups_for(seq, None, 512*1024**2, material_first=True)
        assets = {a['name']:a for a in d['assets'] if a.get('asset_id') and a.get('digest','').startswith('sha256:')}
        sealed = d.get('prepublished_member_signatures',{})
        for i,group in enumerate(groups[:-1]):
            name=f"{d['label']}-originals-{i+1:03d}.zip"
            asset=assets.get(name)
            if not asset or not sealed.get(name) or asset.get('source_signature')!=sealed[name]:
                continue
            key=asset['digest'].split(':')[1]
            if source_signature(group)==sealed[name]:
                yield key, group, name, str(doc), asset, sealed[name]

def physically_closed_prefixes():
    prefix=next((LEARNING/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/learning').rglob('retirement-candidates.json')).parent
    for doc in sorted((prefix/'delivery').glob('*.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        d=json.loads(doc.read_bytes())
        if d.get('status')!='partial' or 'episode' not in d.get('roots',{}):continue
        raw=Path(d['roots']['episode'])
        if not raw.is_relative_to(LEARNING/'work') or not raw.is_dir():continue
        numbered=sorted(raw.glob('material-[0-9][0-9][0-9][0-9].npz'))
        members=[]
        for index,file in enumerate(numbered[:-1]):
            if file.name!=f'material-{index:04d}.npz' or file.is_symlink():break
            members.append(('episode/'+file.name,file))
        groups,_=groups_for(members,None,512*1024**2,material_first=True)
        for i,g in enumerate(groups[:-1]):
            signature=source_signature(g)
            key=hashlib.sha256(('closed-material:'+signature).encode()).hexdigest()
            yield key,g,f"{d['label']}-closed-material-{i+1:03d}",str(doc),{},signature

def published_groups():
    rel=Path('results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62')
    roles=(('MCP-RL-w62','joint/delivery'),('MCP-RL-w62-control','control/delivery'),('MCP-RL-w62-motion','motion/delivery'),
        ('MCP-RL-w62','material/delivery'),('MCP-RL-w62-learning','learning/w62-e-b0-execution-v1/runs/93c793039076/delivery'))
    for repo,location in roles:
        for doc in sorted((BASE/repo/rel/location).glob('*.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
            d=json.loads(doc.read_bytes())
            if d.get('status')!='verified':continue
            assets={a['name']:a for a in d.get('assets',[]) if a.get('asset_id') and a.get('source_signature') and a.get('digest','').startswith('sha256:')}
            if not assets:continue
            paths=[(k,Path(v)) for k,v in d.get('roots',{}).items()]
            if not paths or not any(q.is_dir() and any(q.iterdir()) for _,q in paths):continue
            video_sizes={a['size'] for a in d['assets'] if a['name'].endswith('-full.mp4')}
            videos=[v for _,q in paths for v in (q.rglob('*.mp4') if q.is_dir() else [q]) if video_sizes and v.is_file() and v.suffix=='.mp4' and v.stat().st_size in video_sizes]
            offered=set()
            for excluded in [None,*videos]:
                try:groups,_=groups_for(paths,excluded,512*1024**2,material_first=d.get('archive_order')=='material_chunks_first')
                except FileNotFoundError:break
                for i,g in enumerate(groups):
                    name=f"{d['label']}-originals-{i+1:03d}.zip"
                    a=assets.get(name)
                    if not a or name in offered or not all(q.is_relative_to(BASE) and not q.is_symlink() for _,q in g):continue
                    signature=source_signature(g)
                    if signature!=a['source_signature'] or not any('/work/' in str(q) for _,q in g):continue
                    offered.add(name)
                    yield a['digest'][7:],g,name,str(doc),a,signature

def candidates():
    yield from published_prefixes()
    yield from physically_closed_prefixes()
    yield from published_groups()

def statkey(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns

def row(item):
    fid,(_,path)=item
    with path.open('rb') as f:
        st=os.fstat(f.fileno())
        h=hashlib.file_digest(f,'sha256').hexdigest()
        if statkey(os.fstat(f.fileno()))!=statkey(st):
            raise RuntimeError(f'Changed sealed member: {path}')
    return (fid,str(path),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_blocks*512,st.st_nlink,h)

def prepare(known):
    known_signatures={json.loads(f.read_bytes())['source_signature'] for k in known if (f:=CTL/('h-sealed-'+k)/'plan.json').is_file()}
    for key,group,name,doc,asset,signature in candidates():
        if key in known or signature in known_signatures:continue
        out=CTL/('h-sealed-'+key)
        out.mkdir(exist_ok=True)
        if not (out/'plan.json').is_file():
            native=[x for x in group if '/work/' in str(x[1])]
            with ThreadPoolExecutor(3) as pool:rows=list(pool.map(row,enumerate(native,1)))
            if source_signature(group)!=signature:continue
            with sqlite3.connect(out/'source.sqlite') as con:
                con.execute('CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY,path TEXT,dev INTEGER,ino INTEGER,n INTEGER,mt INTEGER,b INTEGER,nlink INTEGER,h TEXT)')
                con.executemany('insert or replace into files values(?,?,?,?,?,?,?,?,?)',rows)
            write(out/'plan.json',dict(key=key,name=name,receipt=doc,asset_id=asset.get('asset_id'),release_sha256=(key if asset else None),
                source_proof=('published_asset_signature' if asset else 'successor_sealed_material_prefix'),
                source_signature=signature,files=[(f,p,n,h) for f,p,d,i,n,t,b,l,h in rows]))
        return json.loads((out/'plan.json').read_text())
    return None

def stream(root, ids):
    if not re.fullmatch('[0-9a-f]{64}',root):raise ValueError(root)
    with closing(sqlite3.connect((CTL/('h-sealed-'+root)/'source.sqlite').as_uri()+'?mode=ro',uri=True)) as con:
        for fid in ids:
            p,d,ino,n,mt=con.execute('select path,dev,ino,n,mt from files where id=?',(fid,)).fetchone()
            with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
                if statkey(os.fstat(f.fileno()))[:4]!=(d,ino,n,mt):raise ValueError(p)
                while buf:=f.read(2**20):sys.stdout.buffer.write(buf)
                if statkey(os.fstat(f.fileno()))[:4]!=(d,ino,n,mt):raise ValueError(p)

if __name__=='__main__':
    if sys.argv[1]=='prepare':
        known=set(json.load(sys.stdin))
        print(json.dumps(None if (CTL/'h-sealed-window.enabled').is_file() else prepare(known)))
    elif sys.argv[1]=='prepare-window' and (CTL/'h-sealed-persistent.enabled').is_file():
        print('[]')
    elif sys.argv[1] in ('prepare-window','prepare-persistent'):
        inp=json.load(sys.stdin);known=set(inp['known'] if isinstance(inp,dict) else inp);plans=[]
        claimed={h for group in inp.get('pending',[]) for h in group} if isinstance(inp,dict) else set()
        for _ in range(32):
            next_plan=prepare(known)
            if not next_plan:break
            known.add(next_plan['key'])
            hashes={r[3] for r in next_plan['files'] if r[2]}
            if hashes & claimed:continue
            plans.append(next_plan);claimed.update(hashes)
            if len(plans)==4:break
        print(json.dumps(plans))
    elif len(sys.argv)==3 and sys.argv[2]=='stream':stream(sys.argv[1],json.load(sys.stdin))
    elif sys.argv[1]=='inventory':
        groups=list(candidates());print(json.dumps({'at':datetime.now().astimezone().isoformat(),'groups':len(groups),
            'eligible_unique_paths':len({str(p) for k,g,*_ in groups for _,p in g}),
            'source_bytes':sum(p.stat().st_size for k,g,*_ in groups for _,p in g)}))

