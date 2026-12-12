"""B09: pressure preparations from fresh, immutable P1 approach segments.

B05 pressure matching, B06 passive cap laws, stability and admission. Flat
uniform plates require no spatial quadrature. Three distinct time steps;
no duplicate evaluation at nominally different radial grid sizes.
"""
from pathlib import Path
from p02x.resident import ROOT,POOL,read,put,head,FLAGS
from p02x.ladder import sha
from p03.soil_core import DT,DEPTH,LAWS,age,propagate,energy_valid
from p03.soil_panel import pairs
import csv,numpy as np,itertools,os,json
D=ROOT/'work/p04/P04-dev-B09'
AGES=(.6,3.,10.)
MEDIA=('cap_slow','dual_a','dual_b','dual_transfer')
DEPTHS=(3.,4.,4.25,4.5,4.75)
def write_csv(f,rows):
    with f.open('x',newline='') as fh:
        out=csv.DictWriter(fh,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def source(i,card='approach'):
    t=read(POOL/'jobs'/f'P04-dev-P1-{i:02d}.json')
    root=Path(t['runtime'])
    assert root.name=='MCP-RL-p04-e6b0bda33554'
    p=root/'work/p04/P1'/f'parent-{i:02d}'
    par=read(p/'parent.json')
    assert par['spec']['parent']==i and par['spec']['specimen']==804100+i
    if card!='approach':assert t['state']=='ended' and t['exit_code']==0
    d=p/card
    tr=sorted(d.glob('actuation-*.npz'))
    parts=[]
    for f in tr:
        with np.load(f) as z:
            assert str(z['fields'])=='time_s,qvel_j12,applied_tau12,grf12,foot_v12'
            parts.append(z['signal'].astype(float))
    v=np.concatenate(parts)
    assert v.shape[1]==49 and np.isfinite(v).all() and (np.diff(np.rint(v[:,0]/DT))==1).all()
    if card=='approach':assert round(v[-1,0]/DT)==par['stamp']['ticks']*10
    return v,dict(parent=i,source=str(d),files={f.name:sha(f) for f in tr},parent_sha=sha(p/'parent.json'))
def pulses(v,leg=3):
    f=v[:,27+3*leg]
    return [(int(a),int(b)) for a,b in np.flatnonzero(np.diff(np.r_[False,f>0.,False])).reshape(-1,2)
            if a and b<len(f) and b-a>=201 and f[a-1]==0. and f[b]==0.]
def test(start,law,depth):
    levels=[];bins=[];books=[];valid=True
    for dt in (DT,DT/2,DT/4):
        n=round(.16/dt)
        z=np.sin(np.pi*np.arange(1,n+1)/n)**2
        _,f,w=propagate(start,law,dt,.001*depth*z,False,0.)
        band=f.reshape(200,-1).mean(1)
        ok=np.flatnonzero(np.diff(np.r_[False,f>=1.,False])).reshape(-1,2)
        dur=max([0]+[(b-a-1)*dt for a,b in ok])
        levels.append([f.sum()*dt,f.max(),dur,w[0],np.mean((f-60*z)**2)**.5,np.mean((f-100*z)**2)**.5,band.max()])
        bins.append(band);books.append(w)
        valid=valid and np.isfinite(f).all() and f.min()>=0 and abs(band.sum()*.0008-f.sum()*dt)<1e-9
        valid=valid and abs(w[7])<1.e-9 and w[1]>=-1.e-7 and w[4:7].min()>=-1.e-9
    y=np.array(levels)
    b=np.array(bins)
    ratios=[abs(np.diff(y[:,j]))/np.maximum(y[1:,j],1.e-4 if j==0 else .1) for j in (0,1,6)]
    ratios.append(np.linalg.norm(np.diff(b,axis=0),axis=1)/np.maximum(np.linalg.norm(b[1:],axis=1),.1))
    worst=float(np.max(ratios))
    nonpeak=bool(valid and worst<=.05 and (y[:,0]>1.e-4).all() and (y[:,2]>=.04-1.e-12).all() and (y[:,3]<.35).all())
    return y,b,np.array(books),dict(valid=int(valid),nonpeak_ok=int(nonpeak),worst_peak_N=y[:,1].max(),
           admissible=int(nonpeak and y[:,1].max()<=110.),max_relative_change=worst,
           **dict(zip(('impulse_Ns','peak_N','duration_s','strain','rmse60_N','rmse100_N','bin_peak_N'),y[-1])))
def match(p,law,i):
    if p.max()>110:return None,dict(reason='native_peak')
    alts,bracket=pairs(p,law,904210+i)
    if not alts:return None,dict(reason='no_pair',bracket=bracket)
    # First algebraically matched alternate only, not a search on any response.
    alt=alts[0]
    states=[];err=0.
    for f in (p,alt):
        x,_,book=propagate(np.zeros(4),law,DT,f,True,0.)
        fine,_,b=propagate(np.zeros(4),law,DT/2,np.repeat(f,2),True,0.)
        err=max(err,float(abs(fine-x).max()))
        if not energy_valid(book) or not energy_valid(b) or np.min(f)<=0 or np.max(f)>110:
            return None,dict(reason='ineligible_pressure')
        states.append(x)
    x=np.array(states)
    check=np.stack([age(x,law,a-lag) for a in AGES for lag in np.arange(0,163,2)*.001])
    delta=check[:,0]-check[:,1]
    dh=float(abs(delta.sum(1)*DEPTH).max())
    dv=float(abs((delta[:,2]/law[5]+delta[:,3]/law[6])*DEPTH).max())
    di=float(abs((alt-p).sum()*DT))
    ok=dh<=1e-9 and dv<=1e-8 and di<=1e-8 and err<=1e-9
    info=dict(reason='ok' if ok else 'mismatch',height_m=dh,velocity_m_s=dv,impulse_Ns=di,
              halfstep=err,force_rms_N=np.mean((alt-p)**2)**.5,bracket=bracket)
    return ([(p,x[0]),(alt,x[1])] if ok else None),info
def main():
    assert os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    D.mkdir(exist_ok=False)
    traces=[];sources=[];rows=[];checks=[];grids=[];signals=[];books=[];loads=[]
    for i in range(4):
        v,s=source(i)
        spans=pulses(v)
        s['spans']=spans;s['selection']='last complete RR stance in the frozen approach, no time scaling'
        sources.append(s)
        p=np.ascontiguousarray(v[slice(*spans[-1]),36]) if spans else None
        for name in MEDIA:
            law=np.array(LAWS[name])
            pair,report=match(p,law,i) if spans else (None,dict(reason='no pulse'))
            checks.append(dict(parent=i,law=name,**report))
            for a,k in itertools.product(AGES,range(2)):
                j=len(traces)
                f=np.empty(0);z=np.full(17,np.nan)
                if pair:
                    f,x=pair[k]
                    state=age(x,law,a)
                    z=np.array([age(x,law,a-lag*.001).sum()*DEPTH for lag in range(162,1,-10)])
                    for peak in (60,100):
                        q=peak*np.sin(np.pi*np.arange(1,3201)/3200)**2
                        _,height,w=propagate(state,law,DT/4,q,True,0.)
                        loads.append(dict(trace_id=j,force_N=peak,sink_m=height.max()-state.sum()*DEPTH,valid=int(energy_valid(w))))
                traces.append((f,z))
                for depth in DEPTHS:
                    meta=dict(parent=i,law=name,age_s=a,history='AB'[k],trace_id=j,depth_mm=depth)
                    if pair:
                        y,b,w,data=test(state,law,depth)
                    else:
                        y=np.full((3,7),np.nan);b=np.full((3,200),np.nan);w=np.full((3,8),np.nan)
                        data=dict(valid=0,nonpeak_ok=0,admissible=0)
                    grids.append(y);signals.append(b);books.append(w)
                    rows.append(dict(meta,**data))
        if i==0:
            assert len(rows)==120 and all(r['valid'] for r in rows if 'peak_N' in r)
            put(D/'metrology.json',dict(rows=120,checks=checks.copy(),scope='No outcome gate. Check clock, work and matched preparation.'))
        print(i,len(rows),[r['reason'] for r in checks[-4:]],flush=True)
    assert len(rows)==480 and len(traces)==96
    fields='parent law age_s history trace_id depth_mm valid nonpeak_ok admissible worst_peak_N max_relative_change impulse_Ns peak_N duration_s strain rmse60_N rmse100_N bin_peak_N'.split()
    write_csv(D/'normal.csv',[{k:r.get(k,'') for k in fields} for r in rows])
    if loads:write_csv(D/'load.csv',loads)
    sizes=np.array([len(t[0]) for t in traces])
    force=np.zeros((len(traces),max(sizes)))
    for j,(f,z) in enumerate(traces):force[j,:len(f)]=f
    np.savez_compressed(D/'trace.npz',force_N=force,lengths=sizes,free_m=np.array([t[1] for t in traces]),dt_s=DT)
    np.savez_compressed(D/'metrology.npz',levels=grids,force_800us=signals,energy=books)
    summarize(D,rows,grids,sources,checks)

def summarize(D,rows,grids,sources,checks):
    ranks=[]
    for offset in range(0,480,10):
        block=rows[offset:offset+10]
        both=[j for j in range(5) if block[j]['admissible'] and block[j+5]['admissible']]
        for goal,col in ((60,4),(100,5)):
            r=dict(parent=block[0]['parent'],law=block[0]['law'],age_s=block[0]['age_s'],goal=goal,n=len(both))
            if len(both)>=2:
                costs=np.array(grids[offset:offset+10]).reshape(2,5,3,7)[:,:,:,col][:,both,:]
                top=costs.argmin(1)
                u,v=top[:,-1]
                margins=[costs[0,v]-costs[0,u],costs[1,u]-costs[1,v]]
                r.update(change=bool(u!=v),robust=bool(u!=v and (top==top[:,[-1]]).all() and np.min(margins)>1.),
                         value_N=float(costs[:,:,-1].mean(0).min()-costs[:,:,-1].min(1).mean()))
            ranks.append(r)
    put(D/'summary.json',dict(id=D.name,source=head(),inputs=sources,checks=checks,planned=len(rows),valid=sum(r['valid'] for r in rows),
        admissible=sum(r['admissible'] for r in rows),rank=ranks,goals=len(ranks),comparable=sum(r['n']>=2 for r in ranks),
        changed=sum(r.get('change',False) for r in ranks),robust=sum(r.get('robust',False) for r in ranks),
        files={p.name:sha(p) for p in D.iterdir()},scope='P1 native normal traces, matched synthetic alternatives and simulated columns. No experimental soil, robot action or measured calibration.',**FLAGS))
if __name__=='__main__':main()
