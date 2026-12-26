"""D2: compare force histories on an external instrumented original Go1 foot."""
from .common import *
from .report_round import difference
from pathlib import Path
import ctypes as ct,io,zipfile,hashlib,itertools
import numpy as np
LABEL='P14D2';D=W/LABEL;GPU=False
PREFIX='P04-dev-PX14D2-'
PLAN=ROOT/'experiments/terrain_memory/p14/d2-protocol.json'
REG=PLAN.with_name('d2.json')
CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
LIB=ROOT/'work/assayD2/d2.so'
RAW=Path(os.getenv('P14_EXTERNAL',BASE/'P14-dev-20261226/work/study27/inputs'))/CFG['file']
SETS=CFG['conditions']
NAMES=['geometry','coupled','geometry_hardening','coupled_hardening']
def job(w,i):return PREFIX+f'assay-{w}-{i}'
def build():
    rows={}
    for w in SETS:
        for i in range(10):add(rows,job(w,i),'report',['trace',w,i],0,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2.5,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),lib=sha(LIB),raw=sha(RAW),registered_doi=CFG['source'])
def verify(t):check(all(t[k]==v for k,v in binding().items()),'D2 seal')
def await_inputs(t):check(t['raw']==CFG['sha256'],'published data fingerprint')
def priority(r):return r['args'][1:][::-1]
def group(r):return r['kind']
def admit(r,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','12'))
def read_trace(w,i):
    from scipy.io import netcdf_file
    from scipy.signal import savgol_filter
    leaf=f'synthetic_feet/{w}_o_{i}.nc'
    with zipfile.ZipFile(RAW)as z:b=z.read(leaf)
    with netcdf_file(io.BytesIO(b),mmap=False)as f:t,x,y=[f.variables[k].data.astype('f8')for k in ('time','position','force')]
    check(t[0]==0 and np.all(np.diff(t)>0)and np.isfinite(y).all()and np.isfinite(x).all(),'time/finite')
    t0=np.arange(len(t))*float(np.median(np.diff(t)))
    speed=savgol_filter(x,23,3,deriv=1,delta=t0[1])
    clock=np.arange(int(t[-1]*1000)+1,dtype=float)*.001
    X=np.interp(clock,t,x);V=np.interp(clock,t,speed)
    F=-np.interp(clock[:-1]+.0005,t,y)
    n=int(np.round(t[np.argmax(x)]*1000))
    check(n>1000 and X[n]>.011 and F[:n].max()>50,'depth and sign')
    return (clock,X,V,F,n),dict(path=leaf,sha256=hashlib.sha256(b).hexdigest(),n=len(t),dt_ms=1000*t0[1],
      peak_depth_mm=float(x.max()*1000),time_to_peak_s=float(t[np.argmax(x)]),mean_speed_mm_s=float(1000*x.max()/t[np.argmax(x)]),
      max_pressure_N=float(-y.min()),max_tensile_N=float(max(0.,y.max())),negative_impulse_Ns=float(np.maximum(-F,0.).sum()*.001))
def options():
    g=CFG['grid']
    table=list(itertools.product(g['Y_N'],g['k_m_per_Ns'],g['K_N_per_m'],[g['depth']]))
    return np.array(table,float)
def kernel():
    fun=ct.CDLL(str(LIB)).slide
    v=ct.c_void_p
    fun.argtypes=[ct.c_int,v,v,v,ct.c_int,v,ct.c_double,ct.c_int,ct.c_double,v]
    fun.restype=None
    return fun
def curve(fun,signals,settings,mass,form,dt):
    t,d,v,y,n=signals
    pars=np.ascontiguousarray(settings,'f8').reshape(-1,4)
    arrays=[np.ascontiguousarray(a,'f8')for a in [d,v,t]]
    check(all(a.shape==(len(y)+1,)for a in arrays) and mass>0 and dt>0,'D2 axes')
    p=np.empty((len(pars),len(y)),float)
    fun(len(pars),*[a.ctypes.data for a in arrays],len(y),pars.ctypes.data,mass,form,dt,p.ctypes.data)
    check(np.isfinite(p).all()and np.min(p)>=0.,'unilateral')
    return p
def scores(signals,p):
    _,x,v,y,n=signals
    def mean21(a):
        z=np.cumsum(a,axis=-1,dtype='f8')
        return (z[...,21:]-z[...,:-21])/21
    data=[]
    for seg in (slice(0,n),slice(0,int(np.argmax(x>.010))),slice(n,None)):
        delta=mean21(p[:,seg])-mean21(y[seg])
        data.append(np.sqrt(np.mean(delta**2,axis=1)))
    data.extend([.001*np.sum(p[:,:n]-y[:n],axis=1),.001*np.sum(p[:,n:]-y[n:],axis=1)])
    for f in (15.,30.,50.):
        a=p[:,:n]>f;b=y[:n]>f
        data.append(np.where(a.any(axis=1),a.argmax(axis=1)*.001-b.argmax()*.001,np.nan))
    return np.column_stack(data)
def typical():
    # J2 matched median parameters. No outcome-dependent parameter selection.
    from . import j2
    mat=np.array([j2.design(i)['params'][2]for i in j2.IDS])
    return [[u[1],u[3],0.,u[2]]for u in mat]
def assay(out,w,i):
    a,meta=read_trace(w,i);f=kernel();pars=options();typ=np.array(typical())
    q=[];legacy=[]
    for mass in CFG['mass']:
        rows=[]
        for form in (0,1):
            batch=[]
            # Save scalar errors only. Every candidate is scored on the same physical path.
            for j in range(0,len(pars),32):
                put(out/'live.json',dict(phase='calibration_table',at=now(),completed=len(q)*len(pars)*2+form*len(pars)+j,planned=len(pars)*6))
                z=curve(f,a,pars[j:j+32],mass,form,CFG['dt'])
                batch.append(scores(a,z))
            rows.append(np.concatenate(batch))
            if mass==1.05:legacy.append(scores(a,curve(f,a,typ,mass,form,CFG['dt'])))
        q.append(rows)
    file=out/'score.npz';np.savez_compressed(file,parameters=pars,metrics=np.array(q),original=np.array(legacy))
    return dict(water=w,rep=i,observed=meta,score=sha(file),evaluated=len(pars)*6+len(typ)*2)
def power_fit(indices,traces):
    # Force law from measured depths in the training repetitions. Equal weight per repetition.
    z=np.concatenate([np.interp(np.linspace(0,n-1,128),np.arange(n),x[:n])for _,x,_,y,n in [traces[k]for k in indices]])
    y=np.concatenate([np.interp(np.linspace(0,n-1,128),np.arange(n),y[:n])for _,x,_,y,n in [traces[k]for k in indices]])
    x=np.power(np.maximum(z,0.)[:,None]*1000.,np.arange(.2,3.01,.05))
    beta=(y@x)/(x*x).sum(0);k=((x*beta-y[:,None])**2).mean(0).argmin()
    return beta[k],.2+.05*k
def solve(signals,allmetrics,original,records,out):
    pars=options();fun=kernel()
    scoreset=[];curves={};aggregates={};grids=0
    splitnames=['within','unseen_water']
    for split in splitnames:
        for j,(signal,r)in enumerate(zip(signals,records)):
            w=r['water']
            train=[k for k,v in enumerate(records)if (v['water']==w and k!=j if split=='within'else v['water']!=w)]
            check(j not in train and len(train)==(9 if split=='within'else 20),'blind fold')
            vals=allmetrics[train,...,0].mean(0)
            for m,mass in enumerate(CFG['mass']):
                for ind,name in enumerate(NAMES):
                    valid=np.flatnonzero(pars[:,2]==0 if ind<2 else pars[:,2]>0)
                    case=valid[np.argmin(vals[m,ind%2,valid])]
                    a=allmetrics[j,m,ind%2,case];p=pars[case]
                    info=dict(split=split,water=w,rep=r['rep'],model=name,mass=mass,onset=p[0],mobility=p[1],hardening=p[2],
                          load_RMSE=float(a[0]),first10_RMSE=float(a[1]),withdraw_RMSE=float(a[2]),load_impulse_error=float(a[3]),withdraw_impulse_error=float(a[4]),
                          dt15=float(a[5])if np.isfinite(a[5])else None,dt30=float(a[6])if np.isfinite(a[6])else None,dt50=float(a[7])if np.isfinite(a[7])else None)
                    if mass==1.05:
                        pred=curve(fun,signal,p,mass,ind%2,CFG['dt'])
                        ref=curve(fun,signal,p,mass,ind%2,CFG['dt']/2);grids+=2
                        check(abs(scores(signal,pred)[0,0]-a[0])<1.e-7,'forward check')
                        info['fine_load_RMSE']=float(scores(signal,ref)[0,0])
                        if split=='within':curves[f'{w}_{j}_{name}']=pred[0,::20].astype('f4')
                    scoreset.append(info)
            a,n=power_fit(train,signals)
            depth=signal[1][:-1]*1000.
            # Loading-only empirical fit. No tensile or unloading prediction.
            y=np.atleast_2d(a*np.maximum(0.,depth)**n)
            metric=scores(signal,y)[0]
            scoreset.append(dict(split=split,water=w,rep=r['rep'],model='power_loading',mass=1.05,exponent=float(n),gain=float(a),load_RMSE=float(metric[0]),first10_RMSE=float(metric[1])))
            if split=='within':
                curves[f'{w}_{j}_xmm']=depth[::20].astype('f4')
                curves[f'{w}_{j}_observed']=signal[3][::20].astype('f4')
                curves[f'{w}_{j}_power']=y[0,::20].astype('f4')
    for w in SETS:
        group=[j for j,r in enumerate(records)if r['water']==w]
        agg={}
        for split in splitnames:
            z={}
            for name in [*NAMES,'power_loading']:
                rows=[q for q in scoreset if q['split']==split and q['water']==w and q['model']==name and q['mass']==1.05]
                z[name]={k:float(np.mean([e[k]for e in rows]))for k in ['load_RMSE','first10_RMSE','withdraw_RMSE','fine_load_RMSE']if k in rows[0]}
            agg[split]=z
        agg['original_median_RMSE']={field:np.median(original[group,:,:,k],axis=(0,2)).tolist()for k,field in enumerate(['loading','first10','withdraw'])}
        agg['measured_medians']={field:float(np.median([records[j]['observed'][field]for j in group]))for field in ('peak_depth_mm','mean_speed_mm_s','max_pressure_N','max_tensile_N','negative_impulse_Ns')}
        aggregates[w]=agg
    np.savez_compressed(out/'derived.npz',**curves)
    return dict(summary=aggregates,scores=scoreset,source_traces=records,extra_solve_count=grids,credit=CFG['credit'],formal=False)
def report(out):
    from . import s
    q=[];extra=[];hist=[];src=[]
    for w,i in itertools.product(SETS,range(10)):
        key=job(w,i);a=s.get(key);f=W/key/'score.npz'
        check(a['water']==w and a['rep']==i and a['score']==sha(f),'row')
        with np.load(f)as z:
            check(np.array_equal(z['parameters'],options()),'ordered candidates')
            q.append(z['metrics']);extra.append(z['original'])
        src.append(a);hist.append(read_trace(w,i)[0])
    return solve(hist,np.stack(q),np.stack(extra),src,out)
def run(out,row,rev):
    kind,*a=row['args'];obj=report(out)if kind=='summary'else assay(out,*a)
    put(out/'data.json',obj)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
