"""Retain a compact 5 kHz 7–9 s load trace before retiring eligible P01 original copies."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def extract(root, out):
    rows=list(csv.DictReader((ROOT/"docs/research/20261211-p02/native.csv").open()))
    if len(rows)!=22:
        raise ValueError("missing branches")
    keys=["raw_sha256_mat1","raw_sha256_mat2","raw_sha256_act40000","raw_sha256_act45000"]
    data={}
    count=0
    for row in rows:
        folder=root/("p01-v1-"+row["parent"])/row["branch"]
        arrays=[]
        for f,field in zip(("material-0001","material-0002","actuation-00040000","actuation-00045000"),keys):
            p=folder/(f+".npz")
            raw=p.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row[field]:
                raise ValueError("unverified stream "+str(p))
            import io
            with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                arrays.append(a["foot" if f.startswith("material") else "signal"])
            count+=1
        ft=np.concatenate(arrays[:2])
        sig=np.concatenate(arrays[2:])
        if (not np.array_equal(np.rint(sig[:,0]*5000),np.arange(35001,45001))
            or not np.array_equal(np.rint(ft[:,1]*5000),np.arange(35001,45001))
            or not np.array_equal(ft[:,18:30].astype("f4"),sig[:,37:49])):
            raise ValueError("time or geometry mismatch")
        data[row["parent"]+"_"+row["branch"]]=np.c_[sig[:,0],ft[:,15:18],sig[:,34:37],sig[:,46:49]]
    if len(data)!=22:
        raise ValueError("repeated label")
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".part")
    with tmp.open("xb") as fp:
        np.savez_compressed(fp,**data)
    with np.load(tmp,allow_pickle=False) as test:
        for k,a in data.items():
            if a.shape!=(10000,10) or not np.array_equal(a,test[k]) or not np.isfinite(a).all():
                raise ValueError(k)
    if out.exists():
        raise ValueError("prior extraction present")
    tmp.replace(out)
    return dict(ok=True,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),source_files=count,
                samples=220000,force_N={key:dict(max=float(v[:,6].max()),
                    loaded_p95=float(np.quantile(v[v[:,6]>=1,6],.95))) for key,v in data.items()},
                channels="end_time,RR_position_start_xyz,RR_grf_xyz,RR_velocity_xyz",
                duration_s=2, start_s=7, source="P01 only")


if __name__=="__main__":
    print(json.dumps(extract(Path(sys.argv[1]),Path(sys.argv[2]))))
