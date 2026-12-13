"""Read-only CPU checks of the completed X5 files on D57. No model or trajectory download."""
import hashlib, json, subprocess
from pathlib import Path
REMOTE=r"""
from pathlib import Path
import hashlib,json,datetime,collections
base=Path('/root/autodl-tmp')
pool=base/'MCP-RL-w61-joint/work/w61/pool/jobs'
delivery=base/'P04-release-20261212-d57'
def read(f):return json.loads(f.read_bytes())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb')as source:
        for block in iter(lambda:source.read(2**20),b''):h.update(block)
    return h.hexdigest()
counts=collections.Counter()
claimed={}
models={}
inputs=set()
failures=read(delivery/'delivery.json')['recovered']
size=0;files=0
for f in sorted(pool.glob('P04-dev-X5-*.json')):
    ticket=read(f);key=f.stem
    assert ticket['state']=='ended' and ticket['job']==key
    if ticket['exit_code']:
        assert key=='P04-dev-X5-bench'and failures[key]['via']==key+'-r1'
        continue
    path=Path(ticket['runtime'])/'work/p04'/key
    proof=read(delivery/'complete'/f.name)
    assert proof['ticket_sha256']==sha(f)
    r=read(path/'receipt.json')
    assert r['id']==key and r['ok'] and r['source']==proof['source']==(path.parent/(key+'.issued')).read_text().strip()
    for name,digest in r['files'].items():
        p=path/name
        assert p.resolve().is_relative_to(path.resolve()) and sha(p)==digest,(key,name)
        files+=1;size+=p.stat().st_size
    kind=key.split('-')[3];counts[kind]+=1
    if kind=='fit':
        cfg=r['config']
        assert r['steps']==4096 and r['roundtrip'] and r['checkpoint']==r['files']['weights.pt'] and r['resume']==r['files']['resume.pt']
        models[key.split('fit-')[1]]=r['checkpoint']
        assert cfg['batch']==2048 and cfg['parameters']==72679405
    if kind=='test':
        assert r['checkpoint']==models[key.split('test-')[1]] and r['input_digest']==r['files']['inputs.csv']
        inputs.add(r['input_digest'])
    claimed[key]={'receipt':sha(path/'receipt.json'),'ticket':sha(f),'count':len(r['files']),'asset_ids':[a['id']for a in proof['assets']]}
assert len(inputs)==1 and len(models)==len(set(models.values()))==12 and counts['test']==12 and counts['cross']==42 and counts['tail']==3
print(json.dumps(dict(at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),counts=counts,
  files=files,bytes=size,verified_tickets=len(claimed),endpoints=list(inputs),models=models,checks=claimed)))
"""
if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]/'results/terrain_memory/p05'
    cmd='export CODEX_HOOK=0; nice -n 15 /root/autodl-tmp/MCP-RL-p04-b739cfaa183e/work/envs/d57/bin/python -B -'
    v=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=REMOTE.encode()))
    local=json.loads((root/'snapshot.json').read_bytes())
    for k,row in v['checks'].items():assert row['receipt']==local['jobs'][k]['receipt']
    expected={a['id']for a in json.loads((root/'delivery.json').read_bytes())['assets']}
    assert {i for q in v['checks'].values()for i in q['asset_ids']}==expected
    (root/'verified.json').write_bytes((json.dumps(v,indent=1,sort_keys=True)+'\n').encode())
    print(v['verified_tickets'],v['files'],v['bytes'],v['counts'])
