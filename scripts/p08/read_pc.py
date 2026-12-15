"""Refresh the live partial comparison under work/ without replacing the first pilot and check current GitHub asset metadata from the operator PC."""
import json,subprocess as sp,sys,time,pathlib,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[2]
DEST=ROOT/'work/p08-interim'
REMOTE="""export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
cd /root/autodl-tmp/MCP-RL-p04-0a2ca64c33fc
export PYTHONPATH=$PWD/scripts:$PWD/src
work/envs/d57/bin/python -B - <<'PY'
from p08.finish import *
from p08 import timing_summary as timing,rigid_summary as rigid,candidate_summary as candidate,contrast_summary as contrast
result=dict(snapshot=collect(),timing=timing.report(home('timing')),rigid=rigid.report(home('rigid')),
            candidate=candidate.collect(home('candidate')),contrast=contrast.report(home('contrast')))
result['cpu']=[json.loads(l) for l in (BASE/'P08-cpu-20261215/cpu.log').read_text().splitlines() if l.startswith('{')][-60:]
result['pages']=[json.loads(l) for l in (home('contrast')/'pages.log').read_text().splitlines() if l.startswith('{') and 'resident_before' in l]
result['retired']=read(BASE/'P08-clean-20261215/p7.json')
assets=[]
effects=[];extra={}
for line,info in REG.items():
    w=home(line)
    for k,t in read(w/('P08-'+line)/'status.json')['tasks'].items():
        if t['stage']!='done':continue
        d=w/k
        check(t['result']==sha(d/'result.json') and t['lease']==sha(J/(k+'.json')),'proof')
        r=read(d/'result.json')
        if line=='candidate' and r.get('physical')==12:
            p=read(d/'panel.json')
            for pair,proof in p['pairs'].items():
                effects.append(dict(job=k,pair=pair,**proof.get('contrast',{})))
        if line=='recover':extra[k]=r
        if line=='rigid' and k.endswith('-00'):
            cases=read(d/'cases.json')['rows']
            result['track_wins']=[dict(world=a['world'],fall_before=a['fall12'],fall_after=b['fall12'],speed_before=a['recovery_speed'],speed_after=b['recovery_speed']) for a,b in zip(cases[:64],cases[192:256]) if b['strict'] and not a['strict']]
        if t.get('assets'):
            receipt=read(PUB/'complete'/(k+'.json'))
            check(receipt['ticket_sha256']==t['lease'] and [a['id']for a in receipt['assets']]==t['assets'],'delivery drift')
            for a in receipt['assets']:
                check(read(PUB/'proofs'/(a['name']+'.json'))==a,'asset drift')
                assets.append(dict(job=k,**a))
result.update(assets=assets,effects=effects,recovery=extra)
print(json.dumps(result,allow_nan=False))
PY
"""
def main():
    result=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57','bash -se'],input=REMOTE.encode()))
    assets=result['assets']
    db={}
    for rid in sorted(set(a['rid']for a in assets)):
        for i in range(3):
            try:
                r=json.loads(sp.check_output(['gh','api',f'repos/kaiwen123-yang/MCP-RL/releases/{rid}']))
                assert r['id']==rid and not r['draft']
                db.update({v['id']:(r['tag_name'],v)for v in r['assets']});break
            except Exception:
                if i==2:raise
                time.sleep(3)
    for a in assets:
        tag,v=db[a['id']]
        assert tag==a['tag'] and v['digest']=='sha256:'+a['sha256'] and v['browser_download_url']==a['url']
        assert all(v[k]==a[k]for k in ('id','name','size','state')) and a['state']=='uploaded'
    assert len(set(a['id']for a in assets))==len(assets)
    result['snapshot']['verified_metadata']=dict(parts=len(assets),jobs=len(set(a['job'] for a in assets)),
        bytes=sum(a['size']for a in assets),method='GitHub API release, file name, ID, state, size, SHA-256 and URL. No redownload.')
    DEST.mkdir(exist_ok=True,parents=True)
    for k,v in result.items():
        (DEST/(k+'.json')).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')
    print(result['snapshot']['at'],result['snapshot']['counts'],result['snapshot']['verified_metadata'])
if __name__=='__main__':main()
