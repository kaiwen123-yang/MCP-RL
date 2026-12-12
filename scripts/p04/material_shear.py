"""B11: natural opposing preload directions. No sign synthesis or time scaling.
A simulated moving belt is driven by the original velocity at the bottom of
the sphere, not by changes of the centre. This is not measured soil slip.
"""
from p04.material_pulses import ROOT,POOL,read,put,head,sha,source,pulses,write_csv,DT,AGES,FLAGS
from p03.history_medium_law import shear
from pathlib import Path
import os,numpy as np,itertools
D=ROOT/'work/p04/P04-dev-B11'
CARDS=('short_brake','hidden_hold')
ARMS=('guard','reset_transfer_only')
RULE=dict(source='P1: four independent forward/reverse parent pairs. Within a pair use same arm, card, leg, and material, post-release only. No stretching, normal redistribution, or negated preload.',
    input='First complete and eligible opposing x directions ranked by maximum mismatch then fixed enumeration. Unit is parent pair. Directions refer to pressure-weighted bottom velocity, not to route labels.',
    scope='Synthetic belt readout. No measured shear coefficient, surface velocity, robot control or slip ground truth.',
    limits='At least 40 ms, peak at most 110 N, magnitude of pressure-weighted signed x displacement at 100N >= 1 micrometre; relative peak, impulse, duration and tangential travel difference <=10%, tighter <=5% reported separately. Not instrument calibrated.',
    reference='Pressure only uses the positive source. Finest step is 4x finer than the original (3 distinct resolutions). Auxiliary isolated readouts never count as matched.',
    probe='100 N sin-squared 160 ms, +/- 8 mm x, orientation length .005 m, relaxation 4 s. Passive medium, coupling -0.25/0/0.25.')
def extract(i):
    items=[];logs=[];features={}
    for arm,card in itertools.product(ARMS,CARDS):
        tag=card+'-'+arm
        kt=read(POOL/'jobs'/f'P04-dev-P1-{i:02d}.json')
        d=Path(kt['runtime'])/'work/p04/P1'/f'parent-{i:02d}'/tag
        if not (d/'result.json').is_file():logs.append(dict(parent=i,tag=tag,missing=True));continue
        result=read(d/'result.json')
        assert result['clock_sha256']==sha(d/'signals.npz')
        x,meta=source(i,tag)
        blocks=sorted(d.glob('material-*.npz'))
        foot=np.vstack([np.load(z)['foot'] for z in blocks])
        with np.load(d/'signals.npz') as z:raw,mask=z['raw_fz'],z['material_soft']
        assert np.isfinite(foot).all() and len(x)==len(foot)==len(raw)==len(mask)
        assert np.array_equal(raw.astype('f4'),x[:,27:37:3])
        assert np.array_equal(x[:,37:],foot[:,18:30].astype('f4'))
        assert np.array_equal(foot[:,2:6],mask)
        assert np.array_equal(x[:,0],foot[:,1].astype('f4'))
        b=10*(result['window'][1]-result['window'][0])
        logs.append(dict(meta,tag=tag,release=b,n=len(x),clock_sha256=result['clock_sha256'],
                         material={z.name:sha(z) for z in blocks}))
        for leg in range(4):
            for a,end in pulses(x,leg):
                if a<b:continue
                f=raw[a:end,leg].copy()
                dx=foot[a:end,18+leg*3:20+leg*3]*DT
                travel=float(np.linalg.norm(dx,axis=1).sum())
                shear_x=float(f@dx[:,0]/100.)
                mat=mask[a:end,leg]
                eligible=f.max()<=110 and abs(shear_x)>=1.e-6 and mat.min()==mat.max()
                uid=f'{i}-{tag}-{leg}-{a}'
                r=dict(uid=uid,parent=i,tag=tag,leg=leg,first=a,end=end,medium=int(mat[0]),constant=int(mat.min()==mat.max()),
                       duration_s=len(f)*DT,peak_N=float(f.max()),impulse_Ns=float(f.sum()*DT),travel_m=travel,
                       weighted_x_m=shear_x,eligible=int(eligible))
                items.append(r)
                if eligible:features[uid]=(f,dx)
    return items,features,logs
def replay(pair):
    f,xy=pair
    # Retain only natural h=0 and zero-input h=2. Ignore the internal mirrored
    # diagnostic of the old solver. The opposite arm is another native pulse.
    values=np.stack([shear(f,xy,np.array(AGES),.005,4.,n)[:,:,[0,2]] for n in (1,2,4)])
    assert np.isfinite(values).all() and values[...,5].max()<=1.+1.e-10
    assert np.max(abs(values[...,2]+values[...,7]))<1.e-10 and values[...,9].min()>=0.
    diff=np.diff(values[...,2],axis=-1)
    assert abs(diff[:,:,1]).max()<1.e-12 and abs(diff[:,:,:,1]).max()<1.e-12
    return values
def main():
    assert os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    D.mkdir(exist_ok=False)
    put(D/'issued.json',dict(id=D.name,rules=RULE,source=head()))
    all_rows=[];probes=[];unmatched=[];attempts=[];logs=[];raw_values={}
    for i in range(4):
        l,fl,ll=extract(i);r,fr,lr=extract(i+4)
        all_rows+=l+r;logs+=ll+lr
        hits=[]
        for a,b in itertools.product(l,r):
            if not a['eligible'] or not b['eligible']:continue
            if any(a[k]!=b[k] for k in ('tag','leg','medium')):continue
            if a['weighted_x_m']*b['weighted_x_m']>=0:continue
            errors={k:abs(a[k]-b[k])/max(a[k],b[k]) for k in ('duration_s','peak_N','impulse_Ns','travel_m')}
            hits.append((max(errors.values()),a,b,errors))
        hits.sort(key=lambda z:z[0])
        report=dict(block=i,forward=len(l),reverse=len(r),opposing=len(hits),eligible=False)
        attempts.append(report)
        if not hits:continue
        err,a,b,details=hits[0]
        selected={1 if a['weighted_x_m']>0 else -1:a,-1 if a['weighted_x_m']>0 else 1:b}
        report.update(plus=selected[1]['uid'],minus=selected[-1]['uid'],errors=details,max_relative=err,
                      eligible=err<=.10,strict=err<=.05)
        features={**fl,**fr}
        computed={s:replay(features[z['uid']]) for s,z in selected.items()}
        for sign,array in computed.items():raw_values['block'+str(i)+('_plus' if sign>0 else '_minus')]=array
        for j,c,h,d in itertools.product(range(3),range(3),(1,-1,0),range(2)):
            y=computed[h or 1][:,j,c,0 if h else 1]
            row=dict(block=i,age_s=AGES[j],beta=(-.25,0.,.25)[c],preload=h,direction=(1,-1)[d],
                     work_J=y[-1,d,2],peak_N=y[-1,d,3],normal_impulse_Ns=y[-1,d,4],
                     time_error_J=abs(y[-1,d,2]-y[-2,d,2]),max_relative=err)
            (probes if report['eligible'] else unmatched).append(row)
    for label,rows in [('pulses',all_rows),('matched',probes),('unmatched_diagnostic',unmatched)]:
        if rows:write_csv(D/(label+'.csv'),rows)
    if raw_values:np.savez_compressed(D/'refinement.npz',**raw_values)
    changes=[]
    for a in attempts:
        if not a['eligible']:continue
        for age,beta in itertools.product(AGES,(-.25,0.,.25)):
            y=np.array([z['work_J'] for z in probes if z['block']==a['block'] and z['age_s']==age and z['beta']==beta]).reshape(3,2)
            assert abs(y[2,0]-y[2,1])<1.e-12
            if beta==0:assert np.max(np.ptp(y,axis=1))<1.e-12
            gains=(y[:2].mean(0).min()-y[:2].min(1).mean())*1.e3
            changes.append(dict(block=a['block'],age_s=age,beta=beta,ideal_gain_mJ=float(gains),
                                flip=bool(np.prod(y[:2,0]-y[:2,1])<0.)))
    summary=dict(id=D.name,source=head(),rules=RULE,logs=logs,blocks=attempts,
        eligible_blocks=len(probes)//54,planned=216,scored=len(probes),unavailable=216-len(probes),
        diagnostic_only=len(unmatched),changes=changes,files={f.name:sha(f) for f in D.iterdir()},**FLAGS)
    put(D/'summary.json',summary)
    print(attempts,summary['scored'],flush=True)
if __name__=='__main__':main()
