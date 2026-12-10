"""Replay planner-only visibility on the 38 frozen development observations.

Usage: python -m w63.next.material_views JOBS DEST.json
The observer's public history and the execution provider are never overwritten
by probes. Replaying recorded decisions is not an on-policy intervention.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from w63.ab_material import CausalMaterialBelief, Spectrum, WEIGHTS
from w63.reorient_task import MaterialWeights, fixed_decision, material_options
from w62.material.revisit_data import soft_mask
from w62.material.revisit_models import TensorColumns
from w62.material.belief import patch, SpectrumPrior
from w61.material.forefoot import FrozenPANN
from w63.ab_forecast import source_rows

ARMS = ('shared','private_per_foot','reset','age_only')
PUBLIC = 'frozen_strong_public'


def read(file):
    return json.loads(Path(file).read_bytes())


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def support_rows(path):
    with np.load(path/'support.npz') as z:
        data = {name:z[name] for name in z.files}
    return [{k:v[i] for k,v in data.items()} for i in range(len(data['time']))]


def observer_signature(bank):
    h = hashlib.sha256()
    for b in bank.banks:
        for a in (b.c,b.tau):
            h.update(a.tobytes())
        for key,(z,t) in sorted(b.cells.items()):
            h.update(repr((key,t)).encode())
            h.update(z.tobytes())
    h.update(repr((bank.time,bank.bands,bank.n_observed)).encode())
    return h.hexdigest()


class PlannerViews:
    """Fit once, then replay the same data with only spatial history visibility varied.

    Each bank owns its own z arrays; the execution provider is a fifth separate
    storage owner. reset and age_only retain the same fitted coefficients and band.
    No provider, force labels, RNG or optimization state enter the readout.
    """
    def __init__(self, support):
        self.provider = CausalMaterialBelief.from_support(support)
        fit = self.provider
        b = fit.banks[0]
        self.banks = {}
        for name in ARMS:
            copies = 4 if name=='private_per_foot' else 1
            banks = [Spectrum(b.c.copy(), b.tau.copy()) for _ in range(copies)]
            arm = CausalMaterialBelief(banks, name, fit.bands*copies, copy.deepcopy(fit.meta)*copies)
            for r in support:
                arm.observe(r)
            self.banks[name] = arm
        self.fit_hash = hashlib.sha256(b.c.tobytes()+b.tau.tobytes()+repr(fit.bands[0]).encode()).hexdigest()

    def observe(self,row):
        self.provider.observe(row)
        for v in self.banks.values():
            v.observe(row)

    def decision(self, ctx, first_eligible):
        # Public geometry is read only after the causal confirmation. FR geometry
        # itself is already registered; the later release_s is not yet available.
        now = ctx['t']
        target = ctx['target']
        if target['release_s'] is not None and target['release_s']>now+1e-9:
            raise ValueError('Future release in planner input')
        before = observer_signature(self.provider)
        assert before==observer_signature(self.banks['shared'])
        out = {}
        for name,v in self.banks.items():
            for bank,band in zip(v.banks,v.bands,strict=True):
                digest = hashlib.sha256(bank.c.tobytes()+bank.tau.tobytes()+repr(band).encode()).hexdigest()
                assert digest==self.fit_hash
            if abs(v.time-now)>1e-8:
                raise ValueError('Unmatched observation clocks')
            v.target = target
            signature = observer_signature(v)
            rows = material_options(v,ctx)
            if any(r['uncertainty_N'] is None for r in rows):
                # Report missing calibration without giving a lower score to this arm.
                choice, scores = None, {}
            else:
                choice,scores = fixed_decision(rows,MaterialWeights(),True)
            out[name] = dict(choice=choice,
                  score_um=[scores.get(i)*1e6 if i in scores else None for i in range(4)],
                  depth_um=[r['depth_at_100N_m']*1e6 if r['in_force_domain'] else None for r in rows],
                  residual_um=[1e6*r['residual_m'] for r in rows])
            assert signature==observer_signature(v)
        assert before==observer_signature(self.provider)
        # Frozen comparator requested at the first available post-release slot.
        # No selection or evaluation on a held-out material occurs here.
        out[PUBLIC] = dict(choice=1 if first_eligible and ctx['mask'][1] else 0)
        return out,before


def material_force(view, pos, lead):
    out = []
    for leg, xyz in enumerate(pos):
        if not soft_mask(xyz[:2]):
            out.append(None)
        elif xyz[2]<-.001:
            out.append(None)
        else:
            value = view.foot(leg,list(patch(xyz[:2])),lead,at=view.time).forward(-xyz[2])[0]
            out.append(float(value))
    return out


def pann_force(model,pos,lead):
    invalid = ~soft_mask(pos[:,:2]) | (pos[:,2]<-.001)
    sites = pos.copy()
    sites[invalid,0]=-10.
    force = model.value(sites,lead)[0]
    return [None if invalid[k] else float(f) for k,f in enumerate(force)]


def error_record(model,banks,foot,velocity,fz,truth,future,release):
    extrap = foot + velocity*.008
    s = banks['shared']
    forecasts = {}
    for geometry,pos in (('measured_future_decomposition_only',truth),('causal_linear',extrap)):
        forecasts[geometry] = {k:material_force(v,pos,.008) for k,v in banks.items()}
        forecasts[geometry]['fixed_spectrum'] = material_force(banks['fixed_spectrum'],pos,.008)
        forecasts[geometry]['frozen_PANN'] = pann_force(model,pos,.008)
        forecasts[geometry]['hold_last'] = fz.tolist()
    scored = []
    for leg in range(4):
        if not (soft_mask(truth[leg,:2]) or soft_mask(extrap[leg,:2])):
            continue
        future_soft = bool(soft_mask(truth[leg,:2]))
        phase = ('boundary' if not future_soft or not soft_mask(foot[leg,:2]) else
                 'bearing' if fz[leg]>=1 and future[leg]>=1 else 'unloading' if fz[leg]>=1 else
                 ('reload' if leg==3 and release is not None else 'loading') if future[leg]>=1 else 'flight')
        d = dict(leg=leg,phase=phase,Fz_N=future[leg],future_soft=future_soft,
                 xy_error_mm=1000*np.linalg.norm(extrap[leg,:2]-truth[leg,:2]),
                 z_error_um=1e6*(extrap[leg,2]-truth[leg,2]))
        for g,p in forecasts.items():
            d[g] = {k:None if z[leg] is None or not future_soft else z[leg]-future[leg] for k,z in p.items()}
        scored.append(d)
    return scored


def replay(jobs, source):
    base = jobs/Path(source['source']).name
    q = base/('query' if base.name.startswith('E') else 'A0C0')
    s = base/'support'
    reg = read(s/'registration.json')
    assert reg['parent_support_sha256']==source['source_prefix']==read(q/'result.json')['source_prefix_sha256']
    rows = support_rows(s)
    views = PlannerViews(rows)
    prior = SpectrumPrior(WEIGHTS,6111)
    fixed = CausalMaterialBelief([Spectrum(prior.normal_spectrum(np.zeros(3)),prior.tau)],
                               'shared',[None],[dict(fixed=True)])
    for r in rows:
        fixed.observe(r)
    model = TensorColumns(FrozenPANN().law)
    for r in rows[3::4]:
        model.advance(np.column_stack([r['xy'],r['bottom']]),.008)
    # For sources ending between 8 ms sample boundaries publish the measured
    # partial last interval, rather than introducing a future sample.
    if len(rows)%4:
        r=rows[-1]
        model.advance(np.column_stack([r['xy'],r['bottom']]),.002*(len(rows)%4))
    with np.load(sorted(s.glob('material-*.npz'))[-1]) as zz:
        p = zz['foot'][-1]
    with np.load(sorted(s.glob('actuation-*.npz'))[-1]) as zz:
        start_fz=zz['signal'][-1,27:37:3].astype(float)
    t,xyz,vel,fz = source_rows(q)
    t=np.r_[p[1],t]
    xyz=np.concatenate([p[6:18].reshape(1,4,3),xyz])
    vel=np.concatenate([p[18:30].reshape(1,4,3),vel])
    fz=np.concatenate([start_fz[None],fz.astype(float)])
    issue={round(r['t']/.002):r for r in source['decisions']}
    end = max(issue)
    first=True
    records=[]
    pred_steps=0
    for i,now in enumerate(t):
        key=round(now/.002)
        if key>end:
            break
        if i:
            packet=dict(time=views.provider.time,dt=now-views.provider.time,xy=xyz[i,:,:2],
                    bottom=xyz[i,:,2],soft=soft_mask(xyz[i,:,:2]),fz=fz[i])
            views.observe(packet)
            fixed.observe(packet)
            if i%4==0:
                model.advance(xyz[i],.008)
                pred_steps+=1
        if key not in issue:
            continue
        event=issue[key]
        assert abs(now-event['t'])<1e-7
        release=event['release_available_s']
        target=dict(reg['observed_footprint'],release_s=release)
        ctx=dict(t=now,feet=xyz[i],mask=event['public_mask'],target=target)
        choices,signature=views.decision(ctx,first and release is not None)
        if release is not None:
            first=False
        # Conditional forecast sees only geometry and earlier samples. Labels
        # at i+4 are separately passed for the measured-boundary decomposition.
        sim=model
        if i%4:
            sim=copy.copy(model)
            sim.keys=model.keys.copy()
            sim.e=model.e.copy()
            sim.q=model.q.copy()
            sim.advance(xyz[i],.002*(i%4))
            pred_steps+=1
        errors=error_record(sim,dict(views.banks,fixed_spectrum=fixed),
                xyz[i],vel[i],fz[i],xyz[i+4],fz[i+4],release)
        records.append(dict(t=now,release=release,mask=event['public_mask'],choices=choices,
            provider_sha256=signature,errors_8ms=errors,
            old_0p2s_shared_residual_um=1e6*event['views']['shared']['options'][0]['residual_m']))
    assert len(records)==len(issue)
    return dict(job=base.name,source_arm=q.name,support_sha256=source['source_prefix'],
          fit_c_tau_band_sha256=views.fit_hash,common_band_N=views.provider.bands[0],
          query_pann_advance_calls=pred_steps,support_pann_advance_calls=(len(rows)+3)//4,records=records)


def summarize(groups):
    records=[r for g in groups for r in g['records']]
    differences={a:sum(r['choices'][a]['choice']!=r['choices']['shared']['choice'] for r in records) for a in (*ARMS,PUBLIC)}
    rows=[d for r in records for d in r['errors_8ms']]
    summary={}
    for phase in ('all','loading','bearing','unloading','reload','flight','boundary'):
        part=[d for d in rows if phase=='all' or d['phase']==phase]
        geometry={}
        for kind in ('causal_linear','measured_future_decomposition_only'):
            scores={}
            for name in (*ARMS,'fixed_spectrum','frozen_PANN','hold_last'):
                keep=[abs(d[kind][name]) for d in part if d[kind][name] is not None]
                common=[abs(d[kind][name]) for d in part if all(
                        x is not None for h in ('causal_linear','measured_future_decomposition_only')
                        for x in d[h].values())]
                scores[name]=dict(n=len(keep),mae_N=np.mean(keep) if keep else None,
                    common_n=len(common),common_mae_N=np.mean(common) if common else None)
            geometry[kind]=scores
        summary[phase]=dict(foot_observations=len(part),future_soft=sum(x['future_soft'] for x in part),**geometry)
    return dict(observations=len(records),post_release=sum(r['release'] is not None for r in records),
          missing_common_band=sum(g['common_band_N'] is None for g in groups),
          choices_differ_from_shared=differences,forecast=summary,
          max_difference_original_shared_residual_um=max(abs(r['old_0p2s_shared_residual_um']-
                    r['choices']['shared']['residual_um'][0]) for r in records))


def main(jobs,dest):
    tic=perf_counter()
    source=jobs/'reorient-EF-causal-observations-v1/receipt.json'
    records=read(source)['sources']
    groups=[]
    for r in records:
        if r['eligible']:
            groups.append(replay(jobs,r))
            print(groups[-1]['job'],len(groups[-1]['records']),perf_counter()-tic,flush=True)
    report=dict(scope='Fixed 38 prior observations; route, plant, commands and policy queries are never re-executed.',
        source_sha256=sha(source),script_sha256=sha(Path(__file__)),weights_sha256=sha(WEIGHTS),
        comparison='One fit per source. Separate provider. Each update uses only completed measurement packets. Shared vs private, reset and age_only share c, tau, uncertainty and mask. Decision decoder and 50 um margin frozen. No sampling.',
        public='First available post-release protect then quick on the sampled decision sequence; a pre-specified comparator, not an independently selected winner.',
        exclusion=[dict(job=Path(r['source']).name,reason=r['reason']) for r in records if not r['eligible']],
        limitations='Causal linear 8ms XYZ uses measured tip velocity. Same-position oracle only diagnoses geometry errors. Outside-domain or non-soft queries are missing. Flight/force transitions are endpoint labels; a reload label is not a certified same-site hit. The original 0.2s probe is retained only for decoder comparability.',
        summary=summarize(groups),sources=groups,wall_s=perf_counter()-tic,physical_steps=0,
        new_rollouts=0,optimizer_updates=0,new_QP=0)
    dest.write_text(json.dumps(report,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
