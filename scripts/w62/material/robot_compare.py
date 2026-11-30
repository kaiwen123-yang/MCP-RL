"""Matched W62 development replay of legal sole motion and vertical loads on entire robot queries."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from w61.material.forefoot import Embedding, FrozenPANN
from w61.joint.heads import MaterialHead
from w62.material.belief import SCALE, THICKNESS, SpectrumPrior, fit, patch, replay

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT.parent/'MCP-RL-w61-material/work/w61/material'
OUT = ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/material'
WEIGHTS = OLD/'weights.pt'


def rows_from(folder):
    blocks = sorted(folder.glob('material-*.npz'))
    parts = []
    for p in blocks:
        with np.load(p) as f:
            parts.append(f['foot'])
    foot = np.concatenate(parts)[39::40]
    points = foot[:,6:18].reshape(-1,4,3)
    return [dict(dt=.008,soft=r[2:6].astype(bool),xy=xyz[:,:2],bottom=xyz[:,2],fz=r[32:42:3])
            for r,xyz in zip(foot,points)], {p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in blocks}


def fit_family(model,rows):
    c=np.zeros(3)
    obs=np.asarray([r['fz'] for r in rows]);mask=np.asarray([r['soft'] for r in rows])
    for _ in range(2):
        y=model.predict(c,rows)
        j=np.stack([(model.predict(c+.008*d,rows)-model.predict(c-.008*d,rows))[mask]/(.016*40) for d in np.eye(3)],-1)
        move=np.linalg.solve(j.T@j+.12*mask.sum()*np.eye(3), j.T@((obs-y)[mask]/40))
        c+=move*min(1.,.45/max(1e-12,np.linalg.norm(move)))
    return c


def frozen_predict(rows):
    model=FrozenPANN()
    frames=[];indices={}
    for r in rows:
        keys,legs,areas=[],[],[]
        for leg in np.flatnonzero(r['soft']):
            for key,area in patch(r['xy'][leg]):
                keys.append(indices.setdefault(key,len(indices)));legs.append(leg);areas.append(area)
        frames.append((np.asarray(keys,int),np.asarray(legs,int),np.asarray(areas)))
    e=np.zeros((len(indices),2));q=np.zeros_like(e);result=[]
    for r,(keys,legs,areas) in zip(rows,frames):
        ef,qf,_,_=model.law.step(e,q,np.zeros(len(e)),r['dt'],np.zeros(len(e),bool))
        load=np.zeros(4);normal=r['bottom'][legs]/THICKNESS
        sel=normal<=ef[keys,0]
        ids=keys[sel]
        if len(ids):
            eb,qb,stress,_=model.law.step(e[ids],q[ids],normal[sel],r['dt'],np.ones(len(ids),bool))
            pressure=np.maximum(0.,-SCALE*stress[:,0]);active=pressure>0
            ef[ids[active]],qf[ids[active]]=eb[active],qb[active]
            load=np.bincount(legs[sel],weights=areas[sel]*pressure,minlength=4)
        e,q=ef,qf;result.append(load)
    return np.array(result)


def measure():
    OUT.mkdir(parents=True,exist_ok=True)
    prior=SpectrumPrior(WEIGHTS,6111);results=[];inputs={}
    for specimen,suffix in ((612241,'-a02'),(612242,''),(612243,'')):
        folder=OLD/'w61-a1-forefoot-controls-v1'/f's{specimen}-ordinary_KV-0{suffix}'
        rows,digests=rows_from(folder);inputs[str(folder)]=digests
        # A 360 ms fixed physical support, K=2 using only the first 240 ms.
        prefix=rows[:30];mask=np.asarray([r['soft'] for r in rows]);force=np.asarray([r['fz'] for r in rows])
        observed=np.arange(len(rows))[:,None]>=45
        for name in ('frozen_PANN','ordinary_KV','spectrum_nnls','embedding','conditional_lowrank','world_response'):
            start=time.monotonic()
            metadata={};cross=None
            if name=='frozen_PANN':
                pred=frozen_predict(rows)
            elif name=='ordinary_KV':
                d=-np.asarray([r['bottom'] for r in rows]);v=np.diff(d,axis=0,prepend=d[:1])/.008
                x=np.stack((np.maximum(d,0.),v),-1)
                exposed=mask[:30]&(d[:30]>0)
                c=lsq_linear(x[:30][exposed],force[:30][exposed],bounds=(0,np.inf),method='bvls').x
                pred=np.where(d>0,np.maximum(x@c,0.),0.);metadata={'coefficients':c.tolist()}
            elif name in ('embedding','conditional_lowrank'):
                model=(Embedding if name=='embedding' else MaterialHead)(WEIGHTS,6111)
                c=fit_family(model,prefix);pred=model.predict(c,rows);metadata={'code':c.tolist()}
            else:
                bank,metadata=fit(prior,prefix,'spectrum_nnls' if name=='spectrum_nnls' else 'response')
                pred,_,cross,_=replay(bank.c,bank.tau,rows)
            query=observed&mask
            err=pred[query]-force[query]
            warm=mask[30:45]
            cal=np.quantile(np.abs(pred[30:45][warm]-force[30:45][warm]),.95)
            result=dict(method=name,specimen=specimen,fit_frames=len(prefix),calibration_frames=15,query_frames=len(rows)-45,
                        measured_soft_foot_samples=int(query.sum()),query_force_rmse_N=float(np.sqrt(np.mean(err**2))),
                        query_force_bias_N=float(err.mean()),calibration_abs95_N=float(cal),heldout_band_coverage=float(np.mean(np.abs(err)<=cal)),
                        cross_history_rows=None if cross is None else int(((cross>0)&query).sum()),wall_s=time.monotonic()-start,**metadata)
            results.append(result)
            path=OUT/'robot-force-comparison.json';tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(status='complete' if len(results)==18 else 'running',identity='w62-A-response-robot-v1',
                evidence='retained W61 fixed-controller rows; robot access, development only, zero new physics; reported coverage is empirical',
                model_weights_sha256=hashlib.file_digest(WEIGHTS.open('rb'),'sha256').hexdigest(),fit_seed=6111,physics_dt_s=.0002,
                measurement_dt_s=.008,positive_normal_model='fixed spectrum per episode; viscous states advance in absolute world cells',
                inputs=inputs,results=results),indent=2,allow_nan=False)+'\n');tmp.replace(path)
            print(name,specimen,result['query_force_rmse_N'],flush=True)


if __name__=='__main__':
    measure()
