"""B04. Pure free-recovery identifiability from B03 sealed column states."""
import json,os,hashlib
import numpy as np
from pathlib import Path
from p02x.resident import read,put,FLAGS,head
from p03.evidence import sha
P=Path('/root/autodl-tmp/MCP-RL-p03-7f4f168049d4/work/p03/P03-dev-B03')
OUT=Path('work/p03/P03-dev-B04')
def M(u,tau=(2.,16.)):
    return np.c_[np.ones_like(u),np.exp(u/tau[0]),np.exp(u/tau[1])]
def stats(x):
    return np.percentile(x,[0,10,50,90,100]).tolist()
def main():
    assert os.getenv('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    OUT.mkdir(parents=True,exist_ok=False)
    assert sha(P/'summary.json')=='158661c0b27726378792a536c104be4334dd1372627030e322836a57dc955392'
    ref=read(P/'summary.json')['results']['cap_slow']
    assert sha(P/'cap_slow.npz')==ref['file_sha256'] and sha(P/'cap_slow.json')==ref['rows_sha256']
    records=read(P/'cap_slow.json')
    # c, q1 and q2 expressed as positive depths in micrometres throughout.
    states=np.load(P/'cap_slow.npz')['states'][:,:2]*50000.
    age=np.array([r['age_s'] for r in records])
    passed=np.array([r['probes']['sphere8']['above_5pct'] for r in records])
    flips=[j for j,r in enumerate(records) if any(o['flips'] for o in r['orders'])]
    assert states.shape==(180,2,3) and passed.sum()==30 and flips==[84,144]
    assert all(r['matched'] and not r['coalesced'] for r in records)
    groups={'matched':np.ones(180,bool),'sphere8':passed,'flips':np.isin(np.arange(180),flips)}
    rows={};diagnostics={};details={}
    for lead in (0,2,20):
        for spacing in (10,20,40,80,160):
            u=(lead+np.arange(3)*spacing)/1000.
            assert u[-1]+.002<age.min()
            name=f'lead{lead}_step{spacing}'
            G=M(u)
            inv=np.linalg.inv(G)
            sv=np.linalg.svd(G,compute_uv=False)
            aug=np.c_[G,np.ones(3)]
            # A constant offset is indistinguishable from permanent set c.
            assert np.linalg.matrix_rank(aug)==3 and np.array_equal(aug@np.array([1.,0.,0.,-1.]),np.zeros(3))
            d=G[1:,1:]-G[0,1:]
            diff=np.array([[-1.,1.,0.],[-1.,0.,1.]])
            det=np.linalg.solve(d,diff)
            h=states@G.T
            assert np.max(abs(h@inv.T-states))<1e-5
            assert np.max(abs(h@det.T-states[:,:,1:]))<1e-5
            delta=h[:,1]-h[:,0]
            # Two bounded independent additive error tubes meet at equality.
            a=np.max(abs(delta),axis=1)/2.
            b=np.ptp(delta,axis=1)/4.
            assert np.all(a+1e-10>=b)
            clock={}
            for jitter in (.2,2.):
                # Error in the age assigned to each entire history. The pressure
                # free segment is evaluated by shifting the previous unload,
                # never by using post-query samples.
                span=jitter/1000.
                perturb=states@(M(u+span)-G).T
                worst_pair=perturb.sum(1)
                # Conservative sufficient bounds using the triangle inequality.
                j_abs=np.maximum(0.,np.max(abs(delta)-worst_pair,axis=1)/2)
                j_rel=np.maximum(0.,(np.ptp(delta,axis=1)-2*worst_pair.max(1))/4)
                clock[str(jitter)]=dict(absolute_lower_um=j_abs[flips].tolist(),
                    no_zero_lower_um=j_rel[flips].tolist(),max_height_error_um=float(perturb.max()))
            drift={}
            for scale in (.9,1.1):
                # Conditioning of inverse only: hold the calculated state fixed,
                # change the assumed time constants in the reconstruction.
                wrong=h@np.linalg.inv(M(u,(2*scale,16*scale))).T
                err=abs(wrong-states)
                drift[str(scale)]=dict(max_component_error_um=float(err.max()),
                                       flip_max_um=err[flips].max((1,2)).tolist())
            diagnostics[name]=dict(back_ms=(u*1000).tolist(),singular_values=sv.tolist(),rank=3,
                kappa2=float(sv[0]/sv[-1]),forward_row_l2=np.linalg.norm(G,axis=1).tolist(),
                inverse_row_l1=np.abs(inv).sum(1).tolist(),inverse_row_l2=np.linalg.norm(inv,axis=1).tolist(),
                no_zero_q1q2_inverse_row_l1=abs(det).sum(1).tolist(),no_zero_rank=2,
                unknown_rate_parameters=5,clock_sensitivity=clock,wrong_tau_inverse=drift)
            rows[name]={}
            for key,m in groups.items():
                rows[name][key]=dict(n=int(m.sum()),abs_eps_um=stats(a[m]),unknown_zero_eps_um=stats(b[m]),
                    absolute_separable={str(q):int((a[m]>q).sum()) for q in (1,2,5,10,20,50)},
                    relative_separable={str(q):int((b[m]>q).sum()) for q in (1,2,5,10,20,50)})
            details[name]=dict(delta_um=delta.tolist(),abs_eps_um=a.tolist(),unknown_zero_eps_um=b.tolist())
    put(OUT/'details.json',details)
    summary=dict(id=OUT.name,source=head(),state='done',new_physics=0,updates=0,
        data=ref['file_sha256'],metadata=ref['rows_sha256'],details=sha(OUT/'details.json'),flip_indices=flips,
        quantiles=[0,10,50,90,100],cases=rows,matrices=diagnostics,
        flip_details={k:{field:[v[j] for j in flips] for field,v in t.items()} for k,t in details.items()},
        scope='Known free-recovery model, not a measured height channel. Zero is the unloaded left limit. '
              'For known template pairs error epsilon must be strictly less than the corresponding reported limit. '
              'Time constants and unload timing are assumptions. State inversion and template discrimination differ.',
        passed=False,**FLAGS)
    put(OUT/'summary.json',summary)
    print(json.dumps(summary['flip_details']['lead0_step40']))
if __name__=='__main__':main()
