"""Independent P01/rv3 trajectory products. Position, force and velocity are simulator measurements."""
import itertools, json, sys, hashlib
from pathlib import Path
import numpy as np
from .resident import OLD,DATA,ROOT,read,put,PLAN
from .design import PAIRS,CASES
from .ladder import sha
from .storage import check
from .margin import floor_fraction

def job(parent):
    return 'm'+parent.replace('-','-s')+'-A'

def original(parent,h='loaded',mode=0):
    return OLD/'work/w63/jobs'/('p01-v1-'+job(parent))/(h+'-'+str(mode))

def paths():
    out=DATA/'artifacts/L3_paths'
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; hashes={}
    for pair in PAIRS:
        rv=ROOT.parent/'MCP-RL-w63/work/w63/jobs'/('rv3-value-'+job(pair))
        r=read(rv/'receipt.json')
        check(sha(rv/'split.json')==r['split_sha256'],'rv3 split')
        for source,d in [('P01',original(pair).parent),('rv3',rv)]:
            for b in sorted(d.glob('*-[0-3]')):
                if not b.is_dir(): continue
                name=source+'_'+pair+'_'+b.name
                chunks=[]
                for mf,af in zip(sorted(b.glob('material-*.npz')),sorted(b.glob('actuation-*.npz')),strict=True):
                    # The 5 kHz chunk name is its end tick, except for a partial final chunk.
                    endtick=int(af.stem.split('-')[-1])
                    if endtick<=35000 or endtick>50000:continue
                    with np.load(mf) as m,np.load(af) as a:
                        x,y=m['foot'],a['signal']
                        keep=(x[:,1]>7.+1e-7)&(x[:,1]<=9.+1e-7)
                        if not np.any(keep):continue
                        check(np.array_equal(np.rint(x[keep,1]*5000),np.rint(y[keep,0]*5000)),'native time')
                        chunks.append(np.c_[x[keep,1],x[keep,6:18],y[keep,25:49],(abs(y[keep,1:13]*y[keep,13:25])).sum(1)])
                    for p in [mf,af]:hashes[name+'/'+p.name]=sha(p)
                if not chunks:
                    rows.append(dict(name=name,missing='window not reached'));continue
                t=np.vstack(chunks)
                check((np.diff(np.rint(t[:,0]*5000))==1).all(),'gap')
                np.savez_compressed(out/(name+'.npz'),trace=t)
                legs={}
                for k,l in enumerate(['FL','FR','RL','RR']):
                    xyz=t[:,1+3*k:4+3*k]; force=t[:,13+3*k:16+3*k]; v=t[:,25+3*k:28+3*k]
                    bearing=force[:,2]>=1
                    legs[l]=dict(peak_N=float(force[:,2].max()),impulse_Ns=float(force[:,2].sum()*.0002),
                         travel_m=(v[bearing,:2].sum(0)*.0002).tolist(),slip_m=float(np.linalg.norm(v[bearing,:2],axis=1).sum()*.0002),
                         pullout_J=float((np.maximum(v[:,2],0)*np.maximum(-force[:,2],0)).sum()*.0002),
                         loaded_samples=int(bearing.sum()),min_z_m=float(xyz[:,2].min()))
                rows.append(dict(name=name,samples=len(t),legs=legs,sha256=sha(out/(name+'.npz'))))
    return dict(ok=True,passed=all('legs' in r for r in rows) and len(rows)==54,branches=len(rows),rows=rows,
                channels='end_s,xyz_start12,grf12,velocity12,absolute_joint_W',input_sha256=hashes,
                provenance='simulator reference, not deployable observations')

def inverse():
    evidence={};all_rows=[]
    for pair in PAIRS:
        z=[]
        for h in ('fresh','loaded'):
            for mode in (0,1,3):
                b=original(pair,h,mode)
                if not b.is_dir():continue
                c=np.load(b/'trajectory.npz')['control'];r=read(b/'result.json')
                check(sha(b/'result.json')==next(q['result_sha256'] for q in read(b.parent/'receipt.json')['branches']
                    if q['mode']==mode and q['history']==h),'parent')
                for e in read(b/'b0-swings.json'):
                    if e['leg']!=3 or not 6.25<=e['time_s']<8.6:continue
                    t=e['planned_touchdown_s']
                    ix=np.flatnonzero((c[:,0]>t-.06)&(c[:,0]<t+.1)&(c[:,85]>=1.))
                    if not len(ix):continue
                    a=c[ix[0]]; error=a[71:73]-e['landing'][:2]
                    z.append([*error,a[0]-t])
        evidence[pair]=z
        all_rows+=z
    fits={}
    for pair in PAIRS:
        train=np.array([v for k,vs in evidence.items() if k!=pair for v in vs])
        center=np.median(train,axis=0);spread=np.percentile(abs(train-center),95,axis=0)
        x=np.array(evidence[pair])
        fits[pair]=dict(bias=center.tolist(),uncertainty=spread.tolist(),n_train=len(train),n_test=len(x),
            held_xy_p95_mm=float(np.percentile(np.linalg.norm(x[:,:2]-center[:2],axis=1),95)*1000),
            held_clock_p95_ms=float(np.percentile(abs(x[:,2]-center[2]),95)*1000))
    return dict(ok=True,passed=True,rows=len(all_rows),fits=fits,
        rule='leave-parent-out robust intercept for executed RR touchdown and time residual, metres and seconds')

def lanes():
    widths=[];outside=[];radii=[]
    for pair in PAIRS:
        c=np.load(original(pair)/'trajectory.npz')['control'].astype(float)
        xy=c[:,62:74].reshape(-1,4,3)[:,:,:2]
        loaded=c[:,76:86:3]>=1.
        mask=(xy[:,:,0]>=.8)&(xy[:,:,0]<=2.2)&loaded
        widths.append(float(np.ptp(xy[:,:,1][mask])+.001**.5))
        outside.append(float(np.mean(abs(xy[:,:,1][mask])+.001**.5/2>.15)))
        j=int(c[:,1].argmax())
        radii.append(float(np.ptp(c[max(0,j-250):j+251,2])/2))
    box=max(max(x['uncertainty'][:2]) for x in read(DATA/'L4_inverse.json')['fits'].values())
    minimum=max(widths)+2*(box+.04)
    return dict(ok=True,passed=minimum<=.30,widths_m=widths,observed_offstrip_fraction=outside,
        turn_lateral_half_range_m=radii,three_route_minimum_m=minimum,error_box_m=box,
        width_m=.30,widened_control_m=None if minimum<=.30 else float(np.ceil(minimum*100)/100))

def quick():
    """Registered 1536-case reduced single-foot cycles. No simulated prehistory is written by hand."""
    from .soil import Bed
    spec=read(PLAN/'calibration.json')
    rows=[]; out=DATA/'artifacts/L3_single'
    out.mkdir(parents=True,exist_ok=False)
    for i,(name,h,dt,target,seed) in enumerate(itertools.product(*CASES['L3'])):
        p=spec['soils'][name]['posterior'][seed]
        b=Bed(p,(9,9))
        def stroke(j,dx,amp):
            a=[]
            for z in np.sin(np.linspace(0,np.pi,401))**2*amp:
                depth=np.zeros((9,9));depth[4,j]=z
                step=np.zeros((9,9,2));step[4,j,0]=dx/400
                f,s=b.step(depth,step,.016,.0002)
                a.append([f[4,j]*.001,s[4,j,0]*.001,b.set[4,j]])
            return np.array(a)
        start=stroke(4,{'positive_shear':.006,'negative_shear':-.006}.get(h,0.),.012 if h!='virgin' else 0.)
        j={'centre':4,'rim':5,'neighbor':6,'virgin_lane':8}[target]
        # Rate-independent separated state: exact zero-load hold; no state reset.
        b.step(np.zeros((9,9)),np.zeros((9,9,2)),.016,dt/1000)
        probe=stroke(j,0.,.012)
        np.savez_compressed(out/f'{i:04d}.npz',start=start,probe=probe)
        rows.append([name,h,dt,target,seed,float(probe[:,0].sum()*.0002),float(start[:,0].sum()*.0002)])
    return dict(ok=True,n=len(rows),rows=rows,passed=len(rows)==1536,scope='rate-independent paired probes')

def g1():
    table=read(DATA/'L3_single.json')['rows']
    base={(a,t,k,s):v for a,h,t,k,s,v,_ in table if h=='virgin'}
    effect=[(v/base[a,t,k,s]-1) for a,h,t,k,s,v,_ in table if h!='virgin' and base[a,t,k,s]>1.e-8]
    # The matched observable-history panel is a separate assay, never infer it from hidden state.
    receipt=dict(ok=True,passed=False,physical_over_5pct=int(np.sum(np.abs(effect)>=.05)),
                signed_relative_effect=effect,matched_public_interval=None,
                reason='no independent observation and preparation panel with overlapping geometry')
    panel=read(PLAN/'calibration.json').get('matched_panel')
    if not panel:return receipt
    f=PLAN/panel['path']
    check(sha(f)==panel['sha256'],'matched controls not sealed')
    with np.load(f,allow_pickle=False) as a:
        # Predictions are out of material. Bootstrap independent preparations,
        # never overlapping windows or repeated labels from the same world.
        check(np.all(a['train_material']!=a['held_material']) and a['shared_inputs'].all(),'information leak')
        good=(abs(a['depth_diff_mm'])<=.5)&(abs(a['age_diff_ms'])<=10)&(abs(a['speed_diff_m_s'])<=.02)
        rows=[]
        for mat in np.unique(a['held_material']):
            group=good&(a['held_material']==mat)
            ids=np.unique(a['batch'][group])
            if len(ids)<3:return receipt
            delta=abs(a['no_map']-a['truth'])-abs(a['load_map']-a['truth'])
            d=[delta[group&(a['batch']==i)].mean() for i in ids]
            draws=np.random.default_rng(20261211).choice(d,(4096,len(d))).mean(1)
            rows.append(np.percentile(draws,[2.5,97.5]).tolist())
    receipt.update(passed=bool(len(rows)>=3 and min(row[0] for row in rows)>0 and receipt['physical_over_5pct']>0),
           matched_public_interval=rows,reason='paired out-of-soil error difference')
    return receipt

if __name__=='__main__':
    print(json.dumps(dict(paths=paths,inverse=inverse,lanes=lanes,single=quick,g1=g1)[sys.argv[1]](),allow_nan=False))
