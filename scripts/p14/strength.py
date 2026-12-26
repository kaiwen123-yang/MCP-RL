"""Post hoc diagnostic of the class/severity distinction. No movement controller is fit here."""
from .common import *
from . import p,q2,z2,z
from .report_round import DEST,save_csv,difference
import numpy as np
def data():
    _,a=q2.matrix();u=a['X']
    l=np.array([[p.design(i)['conditions'][1][0],p.design(i)['conditions'][2][1]]for i in p.PARENTS])
    j=np.array([[z.design(i)['params'][1][0],z.design(i)['params'][2][1]]for i in z.PARENTS])
    check(np.array_equal(a['parents'],list(p.PARENTS)),'P3 row order')
    v=[]
    for i in z.PARENTS:
        path,r=verified_job(z2.job(i));f=path/'matrix.npz'
        check(r['source']==read(DEST/'z2/ledger.json')['source']and sha(path/'data.json')==r['digest'] and read(path/'data.json')['matrix']==sha(f),'Z2')
        with np.load(f)as b:v.append(b['X'])
    return u.astype(float),np.array(v,float),l,j
def sensors(raw,mode,a,k):
    # Z policy at event+6 uses +0,+2,+6, never +4. Relative kinematics removed in encoder controls.
    x=raw[:,:,a]
    if mode=='actor':
        cols=[*range(11),*range(21,45),47,50]
    else:
        cols=[*range(8,11),*range(15,27)]
        if mode=='quantized':
            step=np.array([.01]*3+[.001]*6+[.05]*6)
            x=x.copy();x[:,:,:,cols]=np.rint(x[:,:,:,cols]/step)*step
        x=x[:,:,:,cols];cols=np.arange(len(cols))
    f=x[:,:,3];d=[f,f-x[:,:,0]]
    for b in (4,5,7):
        if b<=k:d.append((x[:,:,b]-f)[:,:,cols])
    return np.concatenate(d,2)
def solve(u,v,y):
    mu=u.mean(0);sigma=u.std(0).clip(1.e-4)
    scale=lambda t:np.clip((t-mu)/sigma,-6,6)
    W=scale(u);b=y.mean()
    beta=np.linalg.solve(W.T@W+.1*len(u)*np.eye(u.shape[-1]),W.T@(y-b))
    return b+scale(v)@beta
def run():
    U,V,y,t=data();sheets=[];table=[]
    for mode in ('actor','encoders','quantized'):
        for what,label in enumerate(['mu','onset_N']):
            ids=[[1,3],[2,3]][what];binary=np.array([[0,1,0,1],[0,0,1,1]][what])
            for a in range(3):
                for k in (3,4,5,7):
                    x=sensors(U,mode,a,k);w=sensors(V,mode,a,k)
                    d=x.shape[-1]
                    z=solve(x.reshape(-1,d),w.reshape(-1,d),np.tile(binary,len(U))).reshape(len(t),4)
                    hit=((z>.5)==binary).sum(1)
                    if k==3:check((hit==2).all(),'old packet balance')
                    tr=x[:,ids].reshape(-1,d);val=w[:,ids].reshape(-1,d)
                    target=np.repeat(y[:,what],2)
                    pred=solve(tr,val,target).reshape(-1,2)
                    e=np.abs(pred-t[:,what,None]).mean(1)
                    prior=np.abs(target.mean()-t[:,what])
                    row=dict(sensor=mode,target=label,pre=a,tick_ms=2*(k-4),correct=int(hit.sum()),n_binary=int(hit.size*4),
                            mae=e.mean().item(),baseline_mae=prior.mean().item(),gain=difference(prior-e)['mean'])
                    dlt=difference(prior-e)
                    row.update(gain_low=dlt['low'],gain_high=dlt['high'])
                    sheets.append(row)
                    table.extend(dict(sensor=mode,target=label,pre=a,tick_ms=2*(k-4),parent=i,correct=h,mae=m,
                                      actual=t[idx,what],pred_single=pred[idx,0],pred_both=pred[idx,1])
                          for idx,(i,h,m)in enumerate(zip(range(16424,16448),hit,e)))
    out=DEST/'z2'
    save_csv(out/'strength.csv',sheets);save_csv(out/'strength_by_parent.csv',table)
    for name in ('actor','encoders','quantized'):
        for target in ('mu','onset_N'):
            group=[v for v in sheets if v['sensor']==name and v['target']==target]
            print(name,target,round(group[0]['baseline_mae'],5),[(v['pre'],v['correct'],round(v['mae'],5))for v in group if v['tick_ms']==6],[(v['tick_ms'],v['correct'])for v in group if not v['pre']])
if __name__=='__main__':run()
