"""Group-specific single-action probes and natural-state negative controls. Never advance dynamics."""
from policy_compare import *

def main():
    nowrite()
    nets=[model(s) for s in SEEDS]
    rows=[]
    refs=[]
    for p in PANELS:
        for sid,s in enumerate(SEEDS):
            with np.load(OUT/f'in-{s}-{p}.npz') as F:
                d=dict(F)
            neutral=d['q0'][0,7:]
            for kind in ('fall','stop'):
                ww=np.where(K0>=320 if kind=='fall' else K0<128)[0]
                valid=ww[d['first'][ww]>=d['restart'][ww]+(25 if kind=='fall' else 0)]
                no=0 if kind=='fall'else 1
                # t=0 is the first policy sample, not release.
                windows={'start':(0,1),'prestop':(-10,0),'stop0':(0,1),'stop1':(1,3),'stop2':(3,5),'stop3':(5,10),'stop4':(10,15),'stop5':(15,20)}
                if kind=='fall':
                    windows.update(firsthold=(20,30),midhold=(45,55),lasthold=(90,100),release=(100,110),release2=(110,125))
                out=[]
                for i in valid:
                    w=int(K0[i]);id=f'{s}-{p}-{w}'
                    ff=bool(d['fall_late'][i]) if kind=='fall' else bool(d['full'][i] and not d['dense_settled'][i])
                    ok=bool(d['exchange_joint'][i])
                    out.append(dict(id=id,kind=kind,seed=s,world=w,panel=p,failed=int(ff),strict_pass=int(ok)))
                for label,(begin,end) in windows.items():
                    idx=(d['stop'][valid,None] if label!='start' else np.zeros((len(valid),1),int))+np.arange(begin,end)
                    assert np.all(idx>=0) and np.all(idx<=d['first'][valid,None])
                    ix=valid[:,None]
                    x=d['obs'][idx,ix]; b=d['bias'][idx,ix]
                    old=d['obs'][np.maximum(0,idx-1),ix]
                    # All six networks see exactly the same trajectory observations.
                    X=np.concatenate([x,x.copy(),x.copy(),x.copy(),x.copy()],axis=0)
                    n=len(x)
                    X[n:2*n,:,42:44]=old[...,42:44]
                    X[2*n:3*n,:,28:40]=old[...,28:40]
                    X[3*n:4*n,:,40:42]=old[...,40:42]
                    X[4*n:,:,25]=0
                    for j,(m,_) in enumerate(nets):
                        if j!=sid and (kind=='fall' and label not in ('start','prestop','firsthold','midhold','lasthold','release') or
                                       kind=='stop' and label not in ('stop0','stop1')):continue
                        u=target(forward(m,X),neutral,np.tile(b,(5,1)))
                        u0,phase,hist,cmd,pitch=np.split(u,5,axis=0)
                        xx,y,z=foot(u0)
                        g=split(z)
                        fields=dict(dz=avg(g),phase=avg(l2(u0-phase)),hist=avg(l2(u0-hist)),cmd=avg(l2(u0-cmd)),pitch=avg(l2(u0-pitch)))
                        if j==sid:
                            fields['real']=avg(split(foot(x[...,:12]+neutral)[2]))
                            for k,val in fields.items():
                                for item,value in zip(out,val):item[label+'_'+k]=float(value)
                        if (kind=='fall' and label in ('start','prestop','firsthold','midhold','lasthold','release')) or (kind=='stop' and label in ('stop0','stop1')):
                            for h,r in enumerate(out):
                                if r['failed']:
                                    refs.append(dict(id=r['id'],actor=SEEDS[j],window=label,**{k:round(float(v[h]),7) for k,v in fields.items() if k!='real'}))
                rows.extend(out)
    assert len(refs)==6*(367*6+221*2)
    allkeys=list(dict.fromkeys(k for r in rows for k in r))
    writecsv('contrast.csv',[{k:round(r[k],7)if type(r.get(k))==float else r.get(k,'')for k in allkeys}for r in rows])
    writecsv('probe.csv',refs)
    print(len(rows),len(refs))
if __name__=='__main__':main()
