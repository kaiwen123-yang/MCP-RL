"""Compare existing R2 native review with local audit; does not re-run the upstream review."""
import hashlib,json,subprocess
from pathlib import Path
base=Path(__file__).resolve().parent
src="""
from pathlib import Path
import hashlib,json
p=Path('/root/autodl-tmp/MCP-RL-p03-6c8e7b957ea7/work/p03/P03-dev-IROS-R2-review')
f=(p/'summary.json').read_bytes()
d=json.loads(f)
out={'summary':str(p/'summary.json'),'sha256':hashlib.sha256(f).hexdigest(),'counts':d['rows']['counts'],'rows':{}}
fields='source_sha256 signal_sha256 completed registered_success observed_steps legal joint pre200_moving still100 still200 moving_stop_restart verified_joint verified_moving_stop_restart speed_after_two_loads_ms first_cmd_ms first_lift_ms'.split()
for g in d['parents']:
    n=g['index'];s=(p/f'parent-{n:02d}.json').read_bytes()
    assert hashlib.sha256(s).hexdigest()==g['sha256']
    for k,x in json.loads(s)['records'].items():
        if x['verified']:out['rows'][f'{n:02d}-{k}']={k:x[k] for k in fields}
print(json.dumps(out))
"""
remote='nice -n 16 /root/autodl-tmp/MCP-RL-p03-7c5c693060fe/work/envs/d57/bin/python -B -'
d=json.loads(subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',remote],input=src.encode(),stdout=subprocess.PIPE,check=True).stdout)
rows=d.pop('rows')
local=json.loads((base/'native_rows.json').read_bytes())
issues=[]
for g in local['groups']:
    if not g['key'].startswith('R2'):continue
    for x in g['rows']:
        key=g['key'][-2:]+'-'+x['name']
        y=rows.pop(key)
        expected=dict(source_sha256=x['result_hash'],signal_sha256=x['signal_hash'],completed=x['completed'],
            registered_success=x['registered'],observed_steps=x['steps'],legal=not bool(x['broken']),
            joint=x['linked_joint'],pre200_moving=x['before200_moving'],still100=x['end100']['still'],still200=x['end200']['still'],
            moving_stop_restart=x['linked_joint'] and x['before200_moving'] and x['end200']['still'],verified_joint=x['linked_joint'],
            speed_after_two_loads_ms=x['recovered_ms'],first_cmd_ms=x['first_cmd'],first_lift_ms=x['first_lift'])
        expected['verified_moving_stop_restart']=expected['moving_stop_restart']
        assert y.keys()==expected.keys()
        for k,v in expected.items():
            if v!=y[k]:issues.append([key,k,v,y[k]])
assert not rows
d.update(checked_fields=list(expected),issues=issues)
(base/'R2注册回执比对.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
print('R2 fields',len(expected),'issues',issues)
