"""Compare four locked E07 menus to F07 native branches. Do not train or reissue."""
import itertools,json,time,os,sys
from pathlib import Path
import numpy as np
from p02x.resident import read,put,head,FLAGS
from p03.e07_blind import B,ROOT,MOVES,VIEWS,PROTOCOL,sha
from p03.paired_action_settle import RULES
POOL=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
SEALED=B/'MCP-RL-p03-59ce67b97b8e/work/p03'
RESULT=B/'MCP-RL-p03-3b6d655ee872/work/p03/P03-dev-F07-settle'
OUT=Path('work/p03/P03-dev-E07-outcome')
DIGESTS=['02a12c12eecd81aa5faca3af3c859e14c84dfa0f656f7fb44f90c19fbcfccb50',
 '3e3dbcdb278ed2d8ca4784568067ae780caf6cbc79b2ba83dadbe38f354372d7',
 '4cd5b3240be6232ee03e582e4a8f1d499fdd1dae967ac894f1d56ab1eda833a6',
 'f027f3542bdbd55b03c0e2e584bc68a7c372453816d03cc54660844eab839021']
def evaluate():
    rec=read(RESULT/'summary.json')
    rows=[];proof=[]
    for i,h in enumerate(DIGESTS):
        fp=SEALED/f'P03-dev-E07-blind-{i}/summary.json'
        assert sha(fp)==h
        pred=read(fp);s=pred['sealed_unix']
        assert pred['protocol']==PROTOCOL
        path=ROOT/f'parent-{i}'
        parent=read(path/'parent.json')
        assert pred['prefix']['parent']==sha(path/'parent.json') and pred['prefix']['trajectory']==sha(path/'approach/trajectory.npz')
        assert pred['prefix']['last_input_tick']==parent['stamp']['ticks']-1
        start=min((f.stat().st_mtime for f in path.glob('plant-*/identity.json')),default=None)
        ends=[f.stat().st_mtime for pat in ('plant-*/raw-result.json','plant-*/result.json','plant-*/adjudicated.json','*-error.txt') for f in path.glob(pat)]
        blind=bool(ends and s<min(ends) and fp.stat().st_mtime<min(ends))
        proof.append(dict(parent=i,sha256=h,seal=s,start=start,first_result=min(ends) if ends else None,
                  seconds_before_result=min(ends)-s if ends else None,before_outcome=blind,
                  before_start=bool(start and s<start),t0=parent['stamp']['absolute_s']))
        p=read(RESULT/f'parent-{i}.json')
        for j,rule in enumerate(RULES):
            m=p['menus'][rule]
            row=dict(parent=i,rule=rule,before_outcome=blind,comparable=m['complete'])
            rows.append(row)
            if not m['complete']:
                row['missing_or_invalid']=m
                continue
            cost=np.asarray(m['main']['cost']);regret=cost-cost.min()
            first={pair:{key:d[key]['first_above_ms'] for key in ('command_rad','actual_N','radial_m')}
                   for pair,d in p['pair_deltas'][rule].items()}
            row.update(cost=cost.tolist(),regret=regret.tolist(),task_ties=m['main']['best'],first_difference_ms=first,
                observed_load_ms=m['load_ms'],controls={k:float(regret[v[j]]) for k,v in PROTOCOL['controls'].items()})
            methods={}
            for name,pr in pred['forecasts'].items():
                T=np.array(pr['values'])[:,2]
                pick=int(T.argmin())
                ties=np.flatnonzero(T<=T.min()+2)
                assert pick==pr['exact'] and int(ties[0])==pr['priority']
                methods[name]=dict(exact=MOVES[pick],priority=MOVES[ties[0]],times_ms=T.tolist(),
                  regret=float(regret[pick]),priority_regret=float(regret[ties[0]]),
                  possible=[float(regret[ties].min()),float(regret[ties].max())],
                  load_mae_ms=float(np.mean(np.abs(np.asarray(m['load_ms'])-T))) if None not in m['load_ms'] else None)
            row['methods']=methods
    summary={}
    for rule in [*RULES,'both']:
        z=[r for r in rows if r['comparable'] and (r['rule']==rule or rule=='both')]
        if not z:continue
        table=dict(n=len(z),controls={k:float(np.mean([r['controls'][k] for r in z])) for k in PROTOCOL['controls']},methods={})
        for name in VIEWS:
            a=[r['methods'][name] for r in z]
            table['methods'][name]=dict(regret=float(np.mean([v['regret'] for v in a])),
                priority_regret=float(np.mean([v['priority_regret'] for v in a])),
                chosen=[v['priority'] for v in a],
                within_task_tie=sum(v['priority_regret']<=.001 for v in a),
                range=np.mean([v['possible'] for v in a],axis=0).tolist())
        summary[rule]=table
    return dict(id=OUT.name,source=head(),protocol=PROTOCOL,receipts=proof,valid=rec['valid'],
        issued=rec['observed_receipts'],planned=24,failures=rec['failures'],missing=rec['missing'],
        summary=summary,rows=rows,passed=False,new_physics=0,scope='Prefix prediction sealed before outcomes where proved. '
        'No actual policy intervention, no access to external pause at forecast time.',**FLAGS)
if __name__=='__main__':
    assert os.environ['CODEX_HOOK']=='0'
    if sys.argv[1:]==['--wait']:
        while True:
            p=POOL/'P03-dev-F07-settle.json'
            if p.exists() and read(p)['state']=='ended':
                assert read(p)['exit_code']==0
                break
            time.sleep(20)
    else:
        assert os.getenv('W61_SLOTS')
        OUT.mkdir(parents=True,exist_ok=False)
        report=evaluate();put(OUT/'summary.json',report)
        print(json.dumps(report['summary']))
