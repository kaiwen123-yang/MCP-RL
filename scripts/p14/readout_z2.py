"""What can be read before commitment, and can that choice change strict outcomes?"""
from .common import *
from . import z2,p5,q2,p4,z,x,x2,n
from .report_round import save_csv,write,difference,DEST
import numpy as np,csv
from collections import Counter
def readouts():
    gate,m=q2.matrix()
    check(gate['train'] and m['X'].shape==(40,4,3,8,52),'P3 train features')
    root=BASE/('MCP-RL-p04-'+read(DEST/'z2/ledger.json')['source'][:12])/'work/p04'
    test=[];cost=[];pairs=[]
    for i in z.PARENTS:
        d,s=verified_job(z2.job(i));check(d==root/z2.job(i)and s['digest']==sha(d/'data.json'),'Z2')
        rec=read(d/'data.json')
        check(sha(d/'matrix.npz')==rec['matrix'],'Z2 features')
        with np.load(d/'matrix.npz')as r:
            test.append(r['X']);cost.append(r['U'])
        pairs.extend(rec['opportunity'])
    out=DEST/'z2'
    save_csv(out/'opportunities.csv',pairs)
    train=m['X'].astype(float);test=np.array(test,float);cost=np.array(cost)
    check(test.shape==(24,4,3,8,52)and np.array_equal(test[:,:,:,:4],np.broadcast_to(test[:,0:1,0:1,:4],test[:,:,:,:4].shape)),'Z2 history')
    diag=[];scores=[]
    # Same 37 channels as the short differences used by the online head, plus earlier prefixes.
    cols=[*range(11),*range(21,45),47,50]
    def extract(data,a,j):
        d=data[:,:,a]
        f=[d[:,:,3],d[:,:,3]-d[:,:,0]]
        for k in range(4,j+1):f.append((d[:,:,k]-d[:,:,3])[:,:,cols])
        return np.concatenate(f,2)
    for kind,target,changes in [('traction',[0,1,0,1],[(0,1),(2,3)]),('bearing',[0,0,1,1],[(0,2),(1,3)])]:
        y=np.tile(target,len(train)).astype(float)
        for a in range(3):
            for k in range(3,8):
                tr=extract(train,a,k);te=extract(test,a,k)
                d=tr.shape[-1];tr=tr.reshape(-1,d)
                mu=tr.mean(0);sigma=np.maximum(tr.std(0),1.e-4)
                standard=lambda x:np.clip((x-mu)/sigma,-6.,6.)
                fit=standard(tr);val=standard(te)
                beta=np.linalg.solve(fit.T@fit+.10*len(tr)*np.eye(d),fit.T@(y-.5))
                estimate=val@beta
                accuracy=((estimate>0)==np.array(target)[None,:]).mean(1)
                err=np.array([np.any(te[:,u]!=te[:,v],axis=1)for u,v in changes])
                if k==3:check(not err.any() and np.all(accuracy==.5),'old channel leakage')
                for i,row in zip(z.PARENTS,estimate):
                    scores.append(dict(parent=i,axis=kind,pre=a,t_ms=2*(k-4),scores=' '.join(format(u,'.8g')for u in row)))
                ci=difference(accuracy)
                diag.append(dict(axis=kind,pre=a,t_ms=2*(k-4),n_paired=err.size,distinguishable=int(err.sum()),
                   accuracy=ci['mean'],ci_lo=ci['low'],ci_hi=ci['high'],correct=int(round(ci['mean']*96))))
    save_csv(out/'readout.csv',diag);save_csv(out/'readout_scores.csv',scores)
    print('accuracy by pre over -2 to 6 ms, 96 cases',[[r['correct']for r in diag[k:k+5]]for k in range(0,len(diag),5)])
    print('nonidentical features of 48 pairs',[[r['distinguishable']for r in diag[k:k+5]]for k in range(0,len(diag),5)])
    oracle={}
    for kind,u in [('strict',(cost>0).astype(float)),('utility',cost)]:
        blind=u.mean(1).max(2)
        informed=u.max(3).mean(1)
        oracle[kind]=[dict(pre=a,fixed=blind[:,a].mean().item(),signal=informed[:,a].mean().item(),
                info=difference(informed[:,a]-blind[:,a]),interaction=difference(informed[:,a]-blind[:,a]-informed[:,0]+blind[:,0]),
                net=difference(informed[:,a]-informed[:,0])) for a in range(3)]
    truth=(cost>0).astype(int)
    rescue=[v for v in pairs if not v['screen']and v['potential']]
    for v in rescue:
        row=cost[v['parent']-z.PARENTS.start,v['field'],v['pre']]
        v['passing_alternatives']=np.flatnonzero(row>0).tolist()
    diagnostic=dict(probe=oracle,opportunity=rescue,all_failed=(truth.max((2,3))==0).sum(0).tolist(),
             current_pre_failures_by_field=Counter(str(v['field'])for v in pairs if not v['potential']),
             labels_correct_by_parent=True,rows=len(diag),regularizer=.1,targets=['traction','bearing'])
    write(out/'readout_summary.json',diagnostic)
    print('post information by pre',[(r['pre'],round(r['info']['mean']*96),round(r['net']['mean']*96))for r in oracle['strict']])
    print('feasible',[(v['parent'],v['field'],v['pre'],v['screened'],v['passing_alternatives'],v['earliest_screen'],v['triggered'])for v in rescue])
def exposure():
    out=DEST/'p5'
    data=list(csv.DictReader((out/'trials.csv').open()))
    summary=read(out/'summary.json')
    table=[];matched=[]
    for title,ids in [('Z',z.PARENTS),('fresh',p5.FRESH)]:
        for mode in ('truth','S2'):
            rec=[t for t in data if int(t['parent'])in ids and t['permission']==mode]
            lookup={(int(t['parent']),int(t['field']),t['variant']):t for t in rec}
            check(len(lookup)==len(ids)*4*8==len(rec),'P5 denominator')
            def hit(r):return int(r['patch_tick'])>=0
            def aligned(r):return hit(r)and int(r['event'])>=0 and abs(int(r['event'])-int(r['patch_tick']))<=1
            def success(r):return int(r['qualified']=='True')
            def exposure(r):return success(r)*hit(r)
            def timely(r):return success(r)*aligned(r)
            for n in p5.ARMS:
                stats=[v for v in rec if v['variant']==n]
                old=summary[title][mode]['table'][n]
                check(sum(map(success,stats))==old['qualified']and sum(map(aligned,stats))==old['aligned'],'source total')
                r=dict(cohort=title,sensor=mode,variant=n,total=len(stats),strict=old['qualified'],
                    touched=sum(map(hit,stats)),within_2ms=old['aligned'],strict_touch=sum(map(exposure,stats)),
                    strict_and_aligned=sum(map(timely,stats)),expired=old['expired'],motion=old['motion'],
                    trigger_needed=n not in ('base','shear','always'))
                table.append(r)
                if n in ('base','natural','full'):print(title,mode,n,[r[k]for k in ('strict','touched','within_2ms','strict_touch','strict_and_aligned')])
                for i in ids:
                    for h in range(4):
                        a=lookup[i,h,'full'];b=lookup[i,h,n]
                        matched.append(dict(cohort=title,parent=i,field=h,permission=mode,reference=n,qualified_delta=success(a)-success(b),
                             exposed_delta=exposure(a)-exposure(b),joint_exposure=hit(a)and hit(b),joint_alignment=aligned(a)and aligned(b)))
    save_csv(out/'coverage.csv',table);save_csv(out/'common.csv',matched)
def identity(versions):
    r=[]
    for lab,ids,fun in [('n',range(16360,16424),lambda i:n.job('entry',i)),('z',z.PARENTS,z.entry),('x',x.ROOTS,x.entry),
                        ('x2',x2.TEST,lambda i:x2.job('entry',i)),('p5',p5.FRESH,p5.entry)]:
        for i in ids:
            task=fun(i)
            d,info=verified_job(task)
            check(info['source']==versions[lab]and sha(d/'data.json')==info['digest'],'entry digest')
            a=read(d/'data.json')
            check(sha(d/'integration.npz')==a.get('integration',a.get('state')),'archive')
            with np.load(d/'integration.npz')as f:
                q=f['q0'];raw=f['state']
                r.append(dict(batch=lab,parent=i,initial_time=q[0],x=q[1],y=q[2],z=q[3],vx=q[20],vy=q[21],
                          state_sha256=__import__('hashlib').sha256(raw.tobytes()).hexdigest()))
    check(len(r)==len(set(a['state_sha256']for a in r))==140,'distinct native starts')
    save_csv(DEST/'entries.csv',r)
    print('native std',np.std([[a[k]for k in ('x','y','z','vx','vy')]for a in r],0))
if __name__=='__main__':
    readouts();exposure();identity(dict(v.split('=')for v in sys.argv[1:]))
