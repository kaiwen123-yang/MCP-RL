"""A2 independent physical checks and a post hoc transfer readout under fixed excitation."""
from .common import *
from . import a2,strength,p,z
from .report_round import write,save_csv,difference,DEST
import numpy as np
def packet():
    src=read(DEST/'a2/ledger.json')['source']
    rows=[];audit=[]
    for i in a2.IDS:
        path,r=verified_job(a2.job(i))
        check(r['source']==src and sha(path/'data.json')==r['digest'],'A2 source')
        d=read(path/'data.json');q=path/'history.npz';check(sha(q)==d['history'],'history')
        with np.load(q)as f:rows.append(f['features'])
        for v in d['arms']:
            k=v['variant'];t=v['event'];w=v['watch'];file=path/(v['key']+'.npz')
            check(sha(file)==v['evidence_sha256'],'A2 evidence')
            with np.load(file)as f:
                local=f['interval'];signed=f['world_xy']
                raw=signed[1:4,2*w:2*w+2].mean(0)*500.
                load=local[1:4,4+w].mean()*500.
                if not k:
                    ref=raw;normal=load
                np.testing.assert_allclose([v['delta_normal_N'],v['signed_shear_N']],[load-normal,(raw-ref)@f['axis']],atol=1.e-9)
            audit.append(dict(parent=i,field=v['field'],mode=k,available=v['consumed']>=0,any_signal=v['enabled_ticks']>0,
                              initial_scale=v['scale_before_servo'],after_servo=v['scale_actual'],raw=v['stimulus_N'],usable=v['available_N']))
    return np.array(rows,dtype=float),audit
def run():
    X,audit=packet()
    U,V,y,t=strength.data()
    check(X.shape==(64,4,6,8,52),'A2 features')
    for new,old in [(0,0),(1,2)]:
        np.testing.assert_array_equal(X[:40,:,new],U[:,:,old]);np.testing.assert_array_equal(X[40:,:,new],V[:,:,old])
    results=[];per=[]
    for kind in ('actor','encoders','quantized'):
        for what,label in enumerate(['mu','onset_N']):
            ids=[[1,3],[2,3]][what];binary=np.array([[0,1,0,1],[0,0,1,1]][what])
            for step in (3,4,5,7):
                for j,m in enumerate(a2.MODES):
                    Z=strength.sensors(X,kind,j,step)
                    x,w=Z[:40],Z[40:];d=x.shape[-1]
                    z0=strength.solve(x.reshape(-1,d),w.reshape(-1,d),np.tile(binary,len(U))).reshape(len(t),4)
                    hit=((z0>.5)==binary).sum(1)
                    if step==3:check((hit==2).all(),'old channel leak')
                    target=np.repeat(y[:,what],2)
                    pred=strength.solve(x[:,ids].reshape(-1,d),w[:,ids].reshape(-1,d),target).reshape(-1,2)
                    mae=np.abs(pred-t[:,what,None]).mean(1)
                    if m==0:base=mae.copy()
                    c=difference(base-mae)
                    results.append(dict(channels=kind,target=label,t_ms=2*(step-4),mode=m,
                            accuracy96=int(hit.sum()),mae=float(mae.mean()),gain=c['mean'],lo=c['low'],hi=c['high']))
                    if step==7:
                        for i,e,v,b in zip(z.PARENTS,mae,pred,base):
                            per.append(dict(channels=kind,target=label,parent=i,mode=m,mae=e,delta_vs_passive=e-b,
                                            single_prediction=v[0],mixed_prediction=v[1]))
    path=DEST/'a2';save_csv(path/'readout.csv',results);save_csv(path/'strength_by_parent.csv',per)
    counts={}
    for k in a2.MODES[2:]:
        g=[r for r in audit if r['mode']==k]
        counts[k]=dict(available=sum(r['available']for r in g),requested=sum(r['any_signal']for r in g),
                  planned_nonzero=sum(r['initial_scale']>1.e-8 for r in g),servo_nonzero=sum(r['after_servo']>1.e-8 for r in g))
    write(path/'feasibility.json',dict(total=len(audit),verified_packets=512,modes=counts))
    print(counts)
    for r in results:
        if r['mode']==3 and r['t_ms']==6:print(r['channels'],r['target'],r['accuracy96'],[round(r[k],5)for k in ('mae','gain','lo','hi')])
if __name__=='__main__':run()
