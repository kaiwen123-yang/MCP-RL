"""Compare the same C6 rendering at training and deployment on new starts."""
from .common import check
from . import b5_learn as fit, u6_control as run, c6_choice as c6, b4_table
from p09.reward import scoped
import numpy as np

CFG=fit.CFG
IDS=range(*CFG['range'])
scene=scoped(run.driver.scene,TRAIN=IDS)
LIB=run.LIB
MAIN=('instant','balance')
DELAY=('planned','force_only')


def configs(enabled=True):
    check(enabled,'B5 requires upstream learning')
    choices={}
    def add(k,actor,pre=-1,post=-1,hidden=0,feedback=0,where=MAIN):
        check(k not in choices and not (hidden and feedback),'no information bypass')
        choices[k]=(*where,(actor,pre,post,hidden,feedback))
    add('origin','fixed',0,0)
    add('fixed','fixed',None,None)
    add('knn','knn',None)
    add('rule','rule',0,feedback=2)
    for kind in ['multi','joint','directfit']:
        for level,suffix in [(0,'raw'),(1,'screen'),(2,'return')]:
            add(kind+'_'+suffix,kind,feedback=level)
    for kind in ['maskfit','volume']:
        add(kind+'_screen',kind,feedback=1)
        add(kind+'_return',kind,feedback=2)
    for kind in ['rawmodel','onefit','meanfit','ipsfit']:add(kind+'_return',kind,feedback=2)
    for j in range(3):
        add('visible'+str(j),'joint',j)
        add('blind'+str(j),'blindfit',j,hidden=1)
    for j in [0,2]:
        for kind in ['joint','directfit']:
            for level,suffix in [(1,'screen'),(2,'return')]:
                add(f'{kind}_p{j}_{suffix}',kind,j,feedback=level)
    add('delayed_origin','fixed',0,0,where=DELAY)
    add('delayed_fixed','fixed',None,None,where=DELAY)
    for kind in ['multi','joint','directfit']:
        for level,suffix in [(1,'screen'),(2,'return')]:
            add('delayed_'+kind+'_'+suffix,kind,feedback=level,where=DELAY)
    return choices


def contrasts(enabled=True):
    check(enabled,'gate')
    for tag in ['','delayed_']:
        yield tag+'joint_return',tag+'multi_return','coupling'
        yield tag+'joint_return',tag+'fixed','policy'
        yield tag+'joint_return',tag+'origin','policy'
        yield tag+'joint_return',tag+'directfit_return','B'
        for kind in ['multi','joint','directfit']:
            yield tag+kind+'_return',tag+kind+'_screen','return'
    for kind in ['multi','joint','directfit']:
        yield kind+'_screen',kind+'_raw','screen'
    for k in ['origin','fixed','multi_screen','multi_return','joint_screen','joint_return','directfit_screen','directfit_return']:
        yield 'delayed_'+k,k,'transfer'
    for name in ['meanfit_return','ipsfit_return','onefit_return','rawmodel_return','knn','rule']:
        yield 'joint_return',name,'B'
    for kind in ['volume','maskfit']:
        yield kind+'_return',kind+'_screen','return'
        yield 'joint_return',kind+'_return','training_feedback'
        yield 'joint_screen',kind+'_screen','training_feedback'
    for j in range(3):
        yield 'visible'+str(j),'blind'+str(j),'visible'
        if j>0:
            yield 'visible'+str(j),'visible0','net'
            yield 'blind'+str(j),'blind0','mechanical'
        if j!=1:
            for kind in ['joint','directfit']:
                yield f'{kind}_p{j}_return',f'{kind}_p{j}_screen','return'


def integrals():
    for j in [1,2]:
        yield 'visible_p'+str(j),{'visible'+str(j):1.,'blind'+str(j):-1.,'visible0':-1.,'blind0':1.}
    yield 'probe_model_return',{f'{k}_p{p}_{y}':(1 if k=='joint'else -1)*(1 if p==2 else -1)*(1 if y=='return'else -1)
           for k in ['joint','directfit']for p in [2,0]for y in ['screen','return']}
    for k in ['','delayed_']:
        yield k+'coupling_return',{k+'joint_return':1.,k+'joint_screen':-1.,k+'multi_return':-1.,k+'multi_screen':1.}


matrix=scoped(run.matrix,scene=scene,configs=configs,contrasts=contrasts)


def lookup(t,parameters):
    """Recorded validation returns only after both policy stages have been frozen."""
    from .b4_learn import actor
    x=t['X']
    mask=t['L']
    v=np.stack([c6.revise(w,2)for w in t['V'].reshape(-1,6,8)]).reshape(t['V'].shape)
    count=len(t['parents']);i=np.arange(count)[:,None];g=np.arange(4)[None,:]
    def apply(which,z,n):
        return np.mean([actor(w,z,n)for w in parameters[which]],axis=0)
    rows=[]
    for name,(clock,sensor,assignment)in configs().items():
        kind,p,post,hidden,mode=assignment
        # Fixed and nearest are in the execution table. Evaluate exported neural policies here.
        if clock!=MAIN[0]or kind in ('knn','fixed','rule'):continue
        pre=apply('pre_'+kind,x[:,:,0,:100],3).argmax(-1)if p==-1 else np.full((count,4),p,dtype=int)
        input_=b4_table.available(t,hidden)[i,g,pre]
        raw=apply('post_'+kind,input_,6)
        scores=v[i,g,pre]
        actual=np.where(mask[i,g,pre],b4_table.recover(raw,scores,mode),0)
        chosen=t['U'][i,g,pre,actual]
        max_after=t['U'][i,g,pre].max(-1)
        for j,parent in enumerate(t['parents']):
            rows.append(dict(parent=int(parent),method=name,pre=pre[j].tolist(),post=actual[j].tolist(),
                  utility=chosen[j].tolist(),qualified=(chosen[j]>0).tolist(),
                  misses=int(((chosen[j]==0)&(max_after[j]>0)).sum()),
                  post_regret=float(np.mean(max_after[j]-chosen[j]))))
    return rows
