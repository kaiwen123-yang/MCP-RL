"""Read the 480 sealed P13L panels on D57. No job launch or branch selection."""
import json
import numpy as np
from p07.common import BASE, POOL, W, sha, read, check
from p13.score import paired, contrasts, METRICS
from p13 import l2 as plan

if W!=BASE/"MCP-RL-p04-632c42d6f6f8/work/p04":
    raise RuntimeError("Run only on the P13L2 evaluation tree with P13_TRACK=l2")
plan.course.setup(plan.TRACK,plan.choice())
SEEDS = list(plan.course.SEEDS[:12])
check(SEEDS==list(range(8911,8923)), "twelve paired seeds")
domains=plan.course.ARMS
ledger=[]
DATA={}
def lookup(i,j,e,name):
    root,k = plan.panel_source(plan.PREFIX + f"eval-{i}-{j}-{e}-{name}")
    stamp=read(root/("P13L2" if root==W else "P13L1")/"accepted"/(k+".json"))
    path=root/k
    meta=read(path/"result.json")
    check(stamp["lease"]==sha(POOL/(k+".json")) and stamp["result"]==sha(path/"result.json")
          and meta["outcomes_sha256"]==sha(path/"outcomes.npz") and meta["panel"]==name
          and meta["seed"]==SEEDS[i] and meta["arm"]==domains[j]
          and meta["physical"]==384 and meta["epoch"]==meta["policy_update"]==e
          and meta["matrix"]==plan.PINS[str(plan.DRAW)][name], "panel origin")
    with np.load(path/"outcomes.npz",allow_pickle=False) as file:
        check(np.array_equal(file["world"],np.arange(64,384)), "paired world IDs")
        z={q:file[q] for q in (*METRICS,"full","stop","restart","full_J_m","slip_m_per_m","sec1_peak20_N")}
    if e==1024 and name!="same":
        check(all(np.array_equal(z[t],DATA[i,j,512,name][t]) for t in ("stop","restart")), "schedule")
    DATA[i,j,e,name]=z
    ledger.append((k,meta["outcomes_sha256"],meta["checkpoint"]))
    return [z[q].mean()for q in METRICS]

arrays={}
for e in (512,1024):
    arrays[e]=np.asarray([[[lookup(i,j,e,n)for n in plan.PANELS[e]] for j in range(8)] for i in range(12)])
check(len(set(z[0]for z in ledger))==480,"unique panels")
x=arrays[1024]
delta=x[:,:,:2]-arrays[512]
def rate(y):return (y[:,:,:2,0].mean((1,2))*100).tolist()
def change(lanes):
    return paired(delta[:,lanes].mean(1))
compare=dict(future_minus_current_action=paired(((x[:,3]-x[:,1])+(x[:,7]-x[:,5]))*.5),
             future_action_minus_state=paired(((x[:,3]-x[:,2])+(x[:,7]-x[:,6]))*.5),
             effects=contrasts(x))
costs={}
for name in ("full_J_m","slip_m_per_m","sec1_peak20_N"):
    per=[]
    for i in range(12):
        rows=[]
        for j in range(8):
            for n in plan.PANELS[512]:
                a,b=DATA[i,j,512,n],DATA[i,j,1024,n]
                mask=a["full"] & b["full"] & np.isfinite(a[name]) & np.isfinite(b[name])
                rows.append(np.stack([a[name][mask],b[name][mask]],1))
        v=np.concatenate(rows)
        per.append([len(v),*v.mean(0).tolist()])
    costs[name]=per
results=dict(seeds=SEEDS,arms=list(domains),outcomes=list(METRICS),panels=len(ledger),
             paired_rates_pct={str(e):rate(z)for e,z in arrays.items()},
             mean_paired_rates_pct={str(e):(100*z[:,:,:2].mean((0,2))).tolist() for e,z in arrays.items()},
             budget_by_domain={key:change(idx)for key,idx in (("overall",list(range(8))),("wide",list(range(4))),("narrow",list(range(4,8))),("action_multi",[3,7]))},
             seed_lane_delta_pp=(100*delta.mean(2)[:,:,0]).tolist(),
             common_completions_n_before_after=costs,
             final_panels_comparison=compare,
             scope="Descriptive all twelve seeds. Does not open the J/D gate.")

q=W/'P04-dev-PX13L2-analysis'
meta=read(q/'result.json'); u=read(q/'summary.json')
assert meta['summary']==sha(q/'summary.json') and meta['ledger']==sha(q/'ledger.json')
assert sorted(map(tuple,read(q/'ledger.json')))==sorted(ledger)
for e in arrays:
 assert np.allclose(arrays[e].mean((0,2)),u['epochs'][str(e)]['rates'])
assert set(SEEDS)==set(u["seeds"]) and not u["extend"] and meta["recovered"]==2
assert tuple(domains)==tuple(u["arms"])
results["report_sha256"]=meta["summary"]
results["ledger_sha256"]=meta["ledger"]
results["extend"]=u["extend"]
results["schedule"]={str(e):list(plan.PANELS[e]) for e in arrays}
results["method_comparisons"]={k:compare[k]for k in ("future_minus_current_action","future_action_minus_state")}
results["action_by_horizon"]=compare["effects"]["3"]
del results["final_panels_comparison"]
a1=[(DATA[i,j,512,m]["sustained"],DATA[i,j,1024,m]["sustained"]) for i in range(12) for j in range(8) for m in plan.PANELS[512]]
results["paired_gain_loss"]=[int(sum((b&~a).sum() for a,b in a1)),int(sum((a&~b).sum() for a,b in a1))]
print(json.dumps(results,indent=2,allow_nan=False))
