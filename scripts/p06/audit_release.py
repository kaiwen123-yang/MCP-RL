"""Compare the completed items in the P06 snapshot to GitHub, metadata only."""
import json,time,subprocess
from pathlib import Path
from datetime import datetime
p=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06'
d=json.loads((p/'delivery.json').read_bytes())
def request(s):
    for n in range(3):
        r=subprocess.run(['gh','api','repos/kaiwen123-yang/MCP-RL/'+s],capture_output=True)
        if r.returncode==0:return json.loads(r.stdout)
        time.sleep(1+n)
    raise RuntimeError('metadata access failed '+s)
assets={r['id']:r for r in d['assets']}
assert len(assets)==len(d['assets'])
records={}
for rid in sorted(set(a['rid']for a in assets.values())):
    r=request('releases/'+str(rid))
    assert not r['draft']
    by={x['id']:x for x in r['assets']}
    if not set(a['id']for a in assets.values()if a['rid']==rid).issubset(by):
        for page in range(1,12):
            rows=request(f'releases/{rid}/assets?per_page=100&page={page}')
            by.update({x['id']:x for x in rows})
            if len(rows)<100:break
    for id,a in assets.items():
        if a['rid']!=rid:continue
        b=by[id]
        assert (b['state'],b['size'],b['name'],b['digest'],b['browser_download_url'],r['tag_name'])==('uploaded',a['size'],a['name'],'sha256:'+a['sha256'],a['url'],a['tag'])
        records[id]=a['name']
assert records.keys()==assets.keys()
result=dict(at=datetime.now().astimezone().isoformat(timespec='seconds'),ledger=d['at'],n=len(records),
            bytes=sum(a['size'] for a in assets.values()),records=records,issues=d['issues'],mode='GitHub metadata and remote SHA-256, no duplicate downloads')
(p/'release-audit.json').write_bytes((json.dumps(result,indent=1,sort_keys=True)+'\n').encode())
print(result['at'],result['n'],result['bytes'],d['issues'])
