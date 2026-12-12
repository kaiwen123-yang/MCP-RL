"""P1 descriptive within-parent factorial contrasts. Read-only, no job issue.
Pass the closed P1 directory. The parent is always the independent unit.
"""
import json,sys
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean,median

ARMS=("causal_original","postpone_only","reset_transfer_only","guard")
CARDS=("short_brake","hidden_hold")

def estimate(values):
    # Exact sign flips under symmetric independent parent contrasts. Eight
    # development parents, no confirmatory interpretation or selected endpoint.
    obs=sum(values)
    support=[sum(sign*x for sign,x in zip(signs,values))
             for signs in product((-1,1),repeat=len(values))]
    n=len(values)
    # Exact distribution of n independent parent draws with replacement.
    # The statistic lies on a binary grid (quarters), so equal sums merge.
    dist=Counter({0.:1})
    for _ in range(n):
        new=Counter()
        for total,count in dist.items():
            for value in values:new[total+value]+=count
        dist=new
    def quantile(p):
        cumulative=0
        for total in sorted(dist):
            cumulative+=dist[total]
            if cumulative>=p*n**n:return total/n
    return dict(n=len(values),mean_delta=mean(values),wins=sum(x>0 for x in values),
                ties=values.count(0),losses=sum(x<0 for x in values),parent_deltas=values,
                parent_bootstrap_percentile95=[quantile(.025),quantile(.975)],
                descriptive_sign_flip_p=sum(abs(y)>=abs(obs) for y in support)/len(support))

def summarize(src):
    entries=[]
    for i in range(8):
        p=src/f"parent-{i:02d}"
        d=json.loads((p/"result.json").read_bytes());parent=json.loads((p/"parent.json").read_bytes())
        if not(d["status"]=="complete" and len(d["rows"])==8 and len(d["checks"])==4
               and all(r["passed"] for r in d["checks"].values())):
            raise ValueError("incomplete parent or mismatched prefixes")
        entries.append((i,parent["pre200_moving"],d["rows"]))
    report={}
    for label,rows in (("registered",entries),("strict_prior_sensitivity",[r for r in entries if r[1]])):
        out=dict(parents=[i for i,_,_ in rows])
        for card in CARDS+("mean_both_cards",):
            use=CARDS if card=="mean_both_cards" else [card]
            scores=[[mean(int(bool(r[c+"-"+arm].get("success"))) for c in use)
                     for arm in ARMS] for _,_,r in rows]
            tests={
                "reset_main":[.5*(z+w-x-y) for x,y,z,w in scores],
                "delay_main":[.5*(y+w-x-z) for x,y,z,w in scores],
                "interaction":[w-z-y+x for x,y,z,w in scores],
                "reset_only_minus_guard":[z-w for x,y,z,w in scores]}
            out[card]=dict(success_rate=dict(zip(ARMS,map(mean,zip(*scores)))),
                contrasts={key:estimate(v) for key,v in tests.items()})
            if len(use)==1:
                out[card]["all_parent_medians"]={arm:{k:median(r[card+"-"+arm][k] for _,_,r in rows)
                    for k in ("directed_progress_m","work_J","hold_peak_drift_m","slip_m","peak_force_N")}
                    for arm in ARMS if all(r[card+"-"+arm].get("completed") for _,_,r in rows)}
        report[label]=out
    return report

if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),allow_nan=False))

