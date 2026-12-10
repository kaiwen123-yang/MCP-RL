"""Compare saved pre-step poses at registered, query-relative P2 clocks. Offline only."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
PARENTS = ROOT / 'docs/research/20261210-s1-review/endpoints.json'


def trace(path, r):
    with np.load(path, allow_pickle=False) as f:
        c = f['control'].astype(float)
    t = np.rint(500*(c[:, 0]-r['query_start_s'])).astype(int)
    if not np.array_equal(t, np.arange(len(t))) or abs(len(t)/500 - (r['query_end_s']-r['query_start_s'])) > .00201:
        raise ValueError(f'Check {path.name} against its original endpoint')
    xy = c[:,1:3] - c[0,1:3]
    d = np.linalg.norm(xy,axis=1)
    yaw = Rotation.from_quat(c[:,[5,6,7,4]]).as_euler('xyz', degrees=True)[:,2]
    # First recorded start of a 100 ms span with vx below -0.05 m/s after +11 s.
    reverse = np.flatnonzero(np.convolve((c[5500:,20]<-.05).astype(int), np.ones(51,int), mode='valid')==51)
    if abs(d[-1]-r['home_error_m']) > .002 or abs(xy[:,0].max()-r['progress_m']) > .002:
        raise ValueError('Final or peak position disagrees with result')
    return dict(rows=len(c), reverse_onset_s=11.+reverse[0]/500 if len(reverse) else None,
                max_abs_yaw_to_11_deg=float(np.abs(yaw[:5501]).max()),
                return_11_14_m=float(d[5500]-d[7000]), home_at_last_record_m=float(d[-1]),
                at={str(k):dict(home_m=float(d[k*500]), x_m=float(xy[k*500,0]),
                                y_m=float(xy[k*500,1]), yaw_deg=float(yaw[k*500]))
                    for k in (8,11,12,13,14,15,17,20,23) if k*500<len(t)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    rows = {}
    for job, obj in json.loads(PARENTS.read_bytes())['P2'].items():
        for arm, r in obj['arms'].items():
            key = job+'-'+arm
            file = a.source / (key+'.npz')
            rows[key] = dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(), **trace(file, r))
    fixed = [k for k in rows if k.endswith('C0')]
    pairs = [(rows[k], rows[k[:-1]+'1']) for k in fixed]
    def summary(pairs, measure):
        a, b = np.array([[measure(x),measure(y)] for x,y in pairs],float).T
        both = np.isfinite(a)&np.isfinite(b)
        if not both.any():
            return dict(n=0)
        a,b = a[both],b[both]
        return dict(n=len(a), C0_median=float(np.median(a)), C1_median=float(np.median(b)),
                    C1_larger=int(np.sum(b>a)), C1_minus_C0_p0_p50_p100=np.percentile(b-a,[0,50,100]).tolist())
    report = {k:summary(pairs,lambda r:r[k]) for k in ('return_11_14_m','reverse_onset_s','max_abs_yaw_to_11_deg')}
    for sec in ('8','11','12','13','14','15','17','20','23'):
        for name in ('home_m','yaw_deg'):
            report[sec+'_'+name] = summary(pairs,lambda r:r['at'].get(sec,{}).get(name))
    a.output.write_text(json.dumps(dict(scope='Paired on parent and material predictor. 16 shared parents, two C0 stops retained. Pre-step base XY relative to first row, signed world yaw in degrees. Reverse onset is a diagnostic, not a route gate.',summary=report,rows=rows),allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
