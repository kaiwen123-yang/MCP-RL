"""RR force diagnostic on P01 telemetry. No history labels, maps or future inputs."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


def data(root, lead):
    blocks = []
    parents = json.loads((Path(__file__).resolve().parents[2] /
        "results/terrain_memory/p01/079d3e18ee6d/aggregate-797e90f9cc5abdeb.json").read_text())
    for p in parents["result"]["parents"]:
        for m in p["valid_pairs_J"]:
            if m == "90_archive":
                continue
            for h in ("loaded", "fresh"):
                f = root/p["job"]/(h+"-"+m)/"trajectory.npz"
                with np.load(f, allow_pickle=False) as a:
                    if not str(a["fields"]).startswith("t,qpos19,qvel18,applied_ctrl12,total_torque12,foot_xyz12,grf12,"):
                        raise ValueError("unexpected trace format")
                    x = a["control"].astype(float)
                if not np.allclose(np.diff(x[:,0]), .002, atol=4e-6) or not np.isfinite(x[:,:98]).all():
                    raise ValueError("bad time grid or sensor")
                # Common time interval across all 22 branches. 10 ms and 2 ms backward differences.
                i = np.flatnonzero((x[:,0] >= 6.80-1e-6) & (x[:,0] < 8.40-1e-6))
                if len(i)!=800 or i[0]<5 or i[-1]+lead>=len(x):
                    raise ValueError("missing window")
                fz = x[:,85]
                z = x[:,73]
                now = fz[i]
                y = fz[i+lead]
                base = np.c_[now, fz[i-1], fz[i-5]]
                phase = np.c_[base, z[i], z[i]-z[i-1], z[i]-z[i-5], x[i,97],
                              x[i,105], x[i,22], x[i,76], x[i,79], x[i,82]]
                blocks.append((f.relative_to(root).as_posix(), sha256(f.read_bytes()).hexdigest(),
                               p["job"].split("-")[2], phase, y, z[i+lead]))
    if len(blocks)!=22:
        raise ValueError("require full denominator")
    return blocks


def evaluate(root, lead=4):
    blocks = data(root, lead)
    mats = np.repeat([r[2] for r in blocks],800)
    x,y,future = [np.concatenate(v) for v in list(zip(*blocks))[3:]]
    result = {}
    for mat in sorted(set(mats)):
        test = mats==mat
        train = ~test
        switch = (x[test,0]>=10) != (y[test]>=10)
        r = dict(n=int(test.sum()), switches=int(switch.sum()))
        for name,X in (("hold",None), ("past_force",x[:,:3]), ("current_geometry_phase",x),
                       ("privileged_future_z",np.c_[x, future])):
            pred = x[test,0]
            if X is not None:
                model = HistGradientBoostingRegressor(loss="squared_error", max_leaf_nodes=15,
                                    max_iter=75, random_state=11, early_stopping=False)
                model.fit(X[train],y[train]-x[train,0])
                pred = np.maximum(0,pred+model.predict(X[test]))
            err = abs(pred-y[test])
            r[name] = dict(mae_N=float(err.mean()), switch_mae_N=float(err[switch].mean()),
                           p95_N=float(np.quantile(err,.95)))
        result[mat] = r
    return dict(ok=True, simulation=False, horizon_ms=2*lead, held_out=result,
                macro={name:{metric:float(np.mean([r[name][metric] for r in result.values()]))
                    for metric in result[mat][name]} for name in list(result[mat])[2:]},
                files={b[0]:b[1] for b in blocks})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--lead",type=int,choices=[1,2,4,8,16],default=4)
    args = p.parse_args()
    # Input-bound P01 diagnostics have already been fitted at the pinned baseline.
    base=Path(__file__).resolve().parents[2]/"docs/research/20261211-p02"/f"forecast-{args.lead}.json"
    ref=json.loads(base.read_bytes())
    if ref['horizon_ms']!=2*args.lead or len(ref['files'])!=22:
        raise ValueError("forecast denominator")
    for name,expected in ref['files'].items():
        if sha256((args.root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("forecast source changed")
    print(json.dumps(dict(ref,reused_sha256=sha256(base.read_bytes()).hexdigest(),
                          original_commit="b457806fb519a11274785eebba9efbf6b0c721bf",new_fits=0),allow_nan=False))
