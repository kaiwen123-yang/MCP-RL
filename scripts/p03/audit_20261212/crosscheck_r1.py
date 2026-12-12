"""Read-only comparison with R1 primary and terminal auxiliary server receipts."""
import json, subprocess
from pathlib import Path
base=Path(__file__).resolve().parent
src="""
from pathlib import Path
import json,hashlib,datetime
def sha(v):return hashlib.sha256(v).hexdigest()
out=dict(time=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),receipts={},missing=[])
for group,name in [('primary','R1-summary'),('events','events-final'),('cost','cost-final'),('tail','tail-final'),('strata','strata')]:
    paths=list(Path('/root/autodl-tmp').glob('MCP-RL-p03-*/work/p03/P03-dev-IROS-'+name+'/summary.json'))
    if not paths:out['missing'].append(group);continue
    assert len(paths)==1
    f=paths[0];s=f.read_bytes();d=json.loads(s)
    g=dict(summary=str(f),sha256=sha(s),rows={})
    out['receipts'][group]=g
    if group=='primary':
        g.update(steps=d['original_plant_steps'],new=d['new_physics_steps'],methods=d['all']['methods'],paired=d['all']['paired'])
        g['fields']='clock_sha256 parent_sha256 completed steps success requested_deferrals first_recommit_ms first_lift_ms'.split()
        for i in range(24):
            y=json.loads((f.parent/f'parent-{i:02d}.json').read_bytes())
            for k,x in y['rows'].items():
                g['rows'][f'{i:02d}-{k}']=[x.get(a) for a in g['fields']]
    elif group=='strata':
        g.update(verified=d['verified'],input_pairs=d['input_pairs'])
    else:
        v=(f.parent/('events.json' if group=='events' else 'records.json')).read_bytes()
        assert sha(v)==(d['hashes']['records.json'] if group=='cost' else d['events_sha256' if group=='events' else 'records_sha256'])
        g['data_sha256']=sha(v)
        g['fields']=dict(events='source_sha256 registered_success steps post_lifts verified_command_and_load speed_after_two_loads_ms',
             cost='result_sha256 completed registered steps deferred stopped command_and_load joint speed_verified',
             tail='source signal_sha256 steps registered_success executed_trace_outside_ticks terminal_ms')[group].split()
        for x in json.loads(v):
            i=x['parent'];key=x['move']+'-'+x['arm'] if group=='cost' else x['key']
            g['rows'][f'{i:02d}-{key}']=[x.get(a) for a in g['fields']]
print(json.dumps(out,separators=(',',':')))
"""
remote='nice -n 16 /root/autodl-tmp/MCP-RL-p03-7c5c693060fe/work/envs/d57/bin/python -B -'
d=json.loads(subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',remote],input=src.encode(),stdout=subprocess.PIPE,check=True).stdout)
local=json.loads((base/'native_rows.json').read_bytes())
issues=[]
for name,v in d['receipts'].items():
    rows=v.pop('rows')
    if name=='strata':continue
    v['received']=len(rows)
    for g in local['groups']:
        if not g['key'].startswith('R1'):continue
        for r in g['rows']:
            key=g['key'][-2:]+'-'+r['name']
            expected=dict(primary=[r['signal_hash'],r['parent_hash'],r['completed'],r['steps'],r['registered'],r['deferred'],r['first_cmd'],r['first_lift']],
                events=[r['result_hash'],r['registered'],r['steps'],r['post_lifts'],r['two_loads'],r['recovered_ms']],
                cost=[r['result_hash'],r['completed'],r['registered'],r['steps'],r['deferred'],r['end100']['xy'],r['two_loads'],r['joint'],bool(r['joint'] and r['recovered_ms'] is not None)],
                tail=[r['result_hash'],r['signal_hash'],r['steps'],r['registered'],r['negative_ctrl_ticks'],r['terminal_ms']])[name]
            if key not in rows:
                issues.append([name,key,'missing']);continue
            got=rows.pop(key)
            assert len(expected)==len(got)
            for k,old,new in zip(v['fields'],got,expected):
                if old!=new:issues.append([name,key,k,old,new])
    if rows:issues.append([name,'leftover',list(rows)])
d['issues']=issues
print('R1',list(d['receipts']),'missing',d['missing'],'issues',len(issues),issues[:5])
if not d['missing']:
    (base/'R1注册回执比对.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
