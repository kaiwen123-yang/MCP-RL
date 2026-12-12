"""Paired 7313 endpoint frames, supplementary only. Original trial status is unchanged."""
from pathlib import Path
import hashlib
import json
import numpy as np

def assess(base):
    groups=('nominal','yaw+5','yaw-5')
    out={}
    same=None
    for arm in ('straight','speed'):
        folder=Path(base)/('P03-dev-E08-'+arm+'-7313')
        p=folder/'evaluation/evaluation.npz'
        with p.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        summary=json.loads((folder/'assessment.json').read_bytes())
        assert summary['artifact_sha256']==digest and summary['requested']==384
        with np.load(p) as z:
            q0=z['q0'].astype(float)
            x=z['pose']
            xy=x[-1,:,:2].astype(float)-q0[:,:2]
            pos=q0[:,3:7]
            full=z['first']==len(x)
            g=z['groups'].tolist()
            seq=z['request']
            phases=z['phases']
        assert len(g)==6 and len(x)==600 and int(full.sum())==summary['completed']
        keys=(q0,seq,phases,g)
        if same is None:
            same=keys
        assert all(np.array_equal(a,b) for a,b in zip(same,keys))
        def rows(k):return np.arange(g.index(k)*64,g.index(k)*64+64)
        j=rows('nominal')
        views={}
        for key,angle in zip(groups,(0.,5.,-5.)):
            t=rows(key)
            assert np.array_equal(seq[:,t],seq[:,j])
            theta=np.deg2rad(angle)
            c,s=np.cos(theta),np.sin(theta)
            assert np.allclose(np.abs((pos[t]*pos[j]).sum(1)),np.cos(theta/2),atol=1.e-6)
            chosen=full[t]&full[j]
            ref=xy[j][chosen]
            rotated=xy[t][chosen]@np.array([[c,-s],[s,c]])
            observed=xy[t][chosen]
            residual=np.linalg.norm(rotated-ref,axis=1)
            def p95(a):return float(np.percentile(np.abs(a),95))
            views[key]=dict(paired=int(chosen.sum()),planned=64,
                world_lateral_abs_p95_m=p95(observed[:,1]),
                imposed_yaw_frame_lateral_abs_p95_m=p95(rotated[:,1]),
                endpoint_rotation_residual_median_m=float(np.median(residual)),
                endpoint_rotation_residual_p95_m=p95(residual))
        out[arm]=dict(assessment_sha256=digest,views=views)
    return dict(seed=7313,arms=out,new_physics=0,
        scope="Undo the prescribed initial world-z rotation of each endpoint displacement. Compare with the matching nominal displacement. This does not give the actor a world heading or change any score.")


if __name__=='__main__':
    print(json.dumps(assess(Path('/root/autodl-tmp/MCP-RL-p03-d135489f0bce/work/p03')),indent=2))
