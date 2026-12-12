"""Cross-check terminal P1 and P3 native reviews as they become available."""
from pathlib import Path
import json,subprocess
base=Path(__file__).resolve().parent
cmd="""
import json,hashlib
from pathlib import Path
d={}
for key in ('P1','P3'):
    f=Path('/root/autodl-tmp/MCP-RL-p04-7ee71535e4d5/work/p04')/('P04-dev-'+key+'-review')/'summary.json'
    if not f.is_file():continue
    data=f.read_bytes();q=json.loads(data)
    p={k:q[k] for k in ('source','planned','issued','closed','unissued_or_open','issues','complete_parents','common_steps','branch_steps','hard_rows','hard_bad','counts')}
    p['review_sha256']=hashlib.sha256(data).hexdigest()
    p['path']=str(f)
    p['rows']=[{k:x.get(k) for k in ('parent','name','sha256','success','completed','steps','first_lift_ms','first_recommit_ms','pair_ok','still200','pre200_moving','defaults','fresh','strong_restart','recovery100_after_load_ms')} for x in q['rows']]
    d[key]=p
print(json.dumps(d))
"""
d=json.loads(subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',
  'nice -n 16 /root/autodl-tmp/MCP-RL-p04-7ee71535e4d5/work/envs/d57/bin/python -B -'],
  input=cmd.encode(),stdout=subprocess.PIPE,check=True).stdout)
for group,table in d.items():
    local=json.loads((base/(group+'_checked.json')).read_bytes())
    raw=table.pop('rows')
    refs={(p['parent'],p['name']):p for p in raw}
    issues=[];extras=[]
    for parent in local['parents']:
        if not parent.get('rows'):continue
        i=parent['spec']['parent']
        for name,row in parent['rows'].items():
            y=refs.pop((i,name),None)
            if y is None:issues.append([i,name,'not reported']);continue
            test=dict(sha256=row['result_sha'],success=row['registered'],completed=row['completed'],steps=row['steps'],
                first_lift_ms=row['first_lift_ms'],first_recommit_ms=row['first_command_ms'],pair_ok=row['chain']['physical_pair'],
                still200=row.get('last101_still'),pre200_moving=parent['entry']['moving_200ms'],defaults=[v['tick'] for v in row['chain']['unbound']])
            mismatches={k:[y[k],z] for k,z in test.items() if y[k]!=z}
            if mismatches:issues.append([i,name,mismatches])
            if group=='P1':
                speed=row.get('recovery_after_load_10_ms')
                extra=dict(fresh=row['chain']['fresh_pair'],recovery100_after_load_ms=speed,
                    strong_restart=bool(row['registered'] and row['chain']['fresh_pair'] and speed is not None and parent['entry']['moving_200ms']))
                diff={k:[y[k],z] for k,z in extra.items() if y[k]!=z}
                if diff:extras.append([i,name,diff])
    table['compared_fields']=list(test)
    table['matched_coverage']=len(raw)-len(refs)
    table['additional_criteria_differences']=extras
    table['discrepancies']=issues
    table['unobserved_locally']=list(refs)
    print(group,table['matched_coverage'],'of',len(raw),'mismatches',len(issues),'additional criteria differences',len(extras))
(base/'原生终审回执比对.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
