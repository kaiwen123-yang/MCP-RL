"""PC read-only cross-check of completed XDR and X5 receipt bindings. No new rollout."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'results/terrain_memory/p04'
def read(p):return json.loads(p.read_bytes())
jobs=read(root/'snapshot.json')['rows']
ledger=read(root/'xdr/ledger.json')
targets={k:row['sha256'] for k,row in jobs.items() if k.startswith(('X5-tail-','X5-cross-')) and row.get('exit_code')==0}
pins={k:v['receipt_sha256'] for k,v in ledger.items()}
remote=r"""
from pathlib import Path
import hashlib,csv,json,collections
pool=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def path(k):
    job='P04-dev-'+k
    t=read(pool/(job+'.json'))
    assert t['job']==job and t['exit_code']==0 and t['state']=='ended'
    return Path(t['runtime'])/'work/p04'/job
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as data:return list(csv.DictReader(data))
def counts(events):
    return dict(n=len(events),confirmed=sum(bool(z['confirmed_ms']) for z in events),
        not_both_touched=sum(z['touch_count']!='2' for z in events),
        after_both_under40=sum(z['touch_count']=='2' and float(z['available_after_touch_ms'])<40 for z in events),
        unconfirmed_at_least40=sum(not z['confirmed_ms'] and z['touch_count']=='2' and float(z['available_after_touch_ms'])>=40 for z in events))
out={'tail':{},'cross':{},'failures':{}}
seen={}
for k,digest in targets.items():
    p=path(k);f=p/'receipt.json';q=read(f)
    assert q['ok'] and sha(f)==digest and q['id']=='P04-dev-'+k and q['planned']==96
    assert all(sha(p/label)==v for label,v in q['files'].items())
    is_tail=k.startswith('X5-tail-')
    members=rows(p/('branches.csv' if is_tail else 'ledger.csv'))
    assert len(members)==len(set((x['parent'],x['branch']) for x in members))==96
    for x in members:
        j=int(x['parent'].split('-')[-1])
        assert j//24==q['block'] and pins['XDR-%02d'%j]==x['source_sha' if is_tail else 'source']
    item=dict(receipt_sha=digest,block=q['block'],planned=q['planned'],completed=q['completed'])
    if is_tail:
        events=rows(p/'all_contacts.csv')
        assert len(events)==q['events'] and sum(z['registered']=='True' for z in members)==q['seen']
        item.update(observed=q['seen'],passed=sum(z['success']=='True' for z in members),
                    primary=counts([z for z in events if z['kind']=='primary']),
                    later=counts([z for z in events if z['kind']=='exploratory']),
                    fourth=counts([z for z in events if z['ordinal']=='4']))
        item['unconfirmed_with_40ms_observed']=[z for z in events if z['touch_count']=='2' and not z['confirmed_ms'] and float(z['available_after_touch_ms'])>=40]
        out['tail'][k]=item
    else:
        assert q['observed']==sum(z['scored']=='True' for z in members)
        assert q['inputs']==q['files']['signals.csv']==seen.setdefault(q['block'],q['inputs'])
        assert q['samples']==4*sum(int(z['n'])-65 for z in members if z['scored']=='True')
        assert len(rows(p/'signals.csv'))==4*q['observed']
        if q['arm'] in ('free','ordered'):
            assert read(path('LF-%s-7651'%q['arm'])/'receipt.json')['checkpoint']==q['weight']
        scores=rows(p/'summary.csv')
        grouped={}
        for name in ('clean','lag6','gap12','mixed5'):
            unit={}
            for rule in ('pair50','pd9'):
                hits=[r for r in scores if r['domain']==name and r['rule']==rule]
                assert hits
                unit[rule]={field:sum(int(x[field]) for x in hits) for field in ('positive','strict','before','late','miss')}
            grouped[name]=unit
        item.update(observed=q['observed'],queries=q['samples'],input_sha=q['inputs'],weight=q['weight'],shadow=grouped)
        out['cross'][k]=item
for k,h in problems.items():
    f=path(k)/'result.json';assert sha(f)==h
    d=read(f);item=dict(parent_receipt_sha=h,status=d['status'],unissued=d['unissued'],entry_counts=d.get('eligible_counts'),
        error=str(d.get('error') or '').strip().splitlines()[-1:],branches={})
    for name,x in d['rows'].items():
        if x.get('success'):continue
        a,b=x['window']
        item['branches'][name]=dict(stop=x['stop'],completed=x['completed'],elapsed_after_release_ms=(x['steps']-10*(b-a))/5,
            hard_bad_ticks=(x.get('hard') or {}).get('bad_ticks'),prior_load_confirmations=[v['confirmed_load_ms'] for v in x.get('post_release_pair_events',[])],
            physical_digest=x.get('clock_sha256'),error=str(x.get('error') or '').strip().splitlines()[-1:])
    out['failures'][k]=item
print(json.dumps(out,allow_nan=False))
"""
if __name__=='__main__':
    problems={k:pins[k] for k,v in ledger.items() if v.get('failure_class')}
    data=f'targets={targets!r}\npins={pins!r}\nproblems={problems!r}\n'+remote
    records=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-T','autodl-d57',
        'export CODEX_HOOK=0; /root/miniconda3/bin/python -B -'],input=data.encode()))
    records['source_snapshot']=read(root/'snapshot.json')['at']
    records['scope']='Only terminal receipts from this snapshot. Entries without matching parent states remain unissued. Shadow counts do not control motion. Later events are descriptive.'
    (root/'xdr/matched-receipts.json').write_bytes((json.dumps(records,indent=1,sort_keys=True)+'\n').encode())
    print('verified',len(records['tail']),'follow-ups',len(records['cross']),'cross-view reports',len(records['failures']),'parent diagnostics')

