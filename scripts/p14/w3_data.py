"""Ground and mission draws for W3. Fixed reproducible marginals, grouped or permuted."""
from .common import *
from . import w2,s3,s3_fit as fit
import functools,numpy as np
CFG=read(ROOT/'experiments/terrain_memory/p14/w3-protocol.json')
TRAIN,DIAG,TEST=[range(*CFG['ranges'][k])for k in ('train','diagnostic','delivery')]
SEED=CFG['assign_seed']
def cond(name,mu,depth=0.,onset=1.e4,k=0.,L=0.,ratio=0.,scale=.10,carry=0.):
    return dict(name=name,family='layer'if depth else 'tile',cond=[mu,onset,depth,k],
       profile=[int(not depth),mu*ratio,scale,carry,L],solve=2)
@functools.lru_cache()
def design():
    n=4*len(TRAIN);rng=np.random.default_rng(SEED)
    # Correlation assumptions encode a sensitivity contrast, not a natural frequency model.
    r=(rng.permutation(n)+.5)/n
    dry=r>.50
    rigid=np.c_[.105+.58*r,np.zeros(n),np.full(n,1.e4),np.zeros(n),np.zeros(n),
        np.where(dry,0.,rng.uniform(-.33,.40,n)),rng.uniform(.06,.22,n),np.where(dry,0.,rng.uniform(.08,.50,n))]
    r=(rng.permutation(n)+.5)/n
    layer=np.c_[.12+.52*r,.004+.019*(1.-r),34.+70*r,.0013+.0032*(1.-r),
        1800.*r,np.zeros(n),np.full(n,.1),np.zeros(n)]
    # Independent permutation exactly preserves each scalar empirical marginal in each family.
    def shuffled(a):return np.stack([rng.permutation(v)for v in a.T],axis=1)
    output={'grouped':(rigid,layer),'shuffle':(shuffled(rigid),shuffled(layer))}
    for A,B in zip(output['grouped'],output['shuffle']):
        check(np.array_equal(np.sort(A,axis=0),np.sort(B,axis=0)),'marginal balance')
    table={}
    for i in TRAIN:
        for j in range(8):
            h=(i+j//2+j%2)%2
            pos=(i-TRAIN.start)*4+j//2
            table[i,j]={'fixed':cond('fixed',.5)}
            for key,arrays in output.items():
                table[i,j][key]=cond(key,*map(float,arrays[h][pos]))
    return table
def mission(i,j):
    # Same reference, layout and sensor clock across all compared policies.
    rng=np.random.default_rng(SEED+i*151+j)
    b=int((i+j)%4);speed=[.3,.5,.7,.9][(i//4+j)%4]
    if i in TRAIN:
        speed=float(speed+rng.uniform(-.035,.035))
    d=dict(parent=i,speed=speed,route=b,mission=w2.CFG['tasks'][b],
        layout=w2.CFG['layouts'][(i+3*(i//4)+i//16+j//2+2*(j%2))%4],frac=float(rng.uniform(.18,.77)),bend=1 if (i+j//2)%2 else -1)
    return d
def task(i,j):
    if i in TRAIN:return design()[i,j]
    # Disjoint evaluation families, including the deep slow-anchor outlier and a steeper rate law.
    grid=[
       cond('hard',.5),cond('dry',.71),cond('smooth',.15),cond('wet_grip',.58),
       cond('weakening',.21,ratio=-.40,scale=.09),cond('carry',.18,ratio=.45,carry=.6),
       cond('thin',.52,.013,78.,.00295),cond('both',.15,.013,78.,.00295),
       cond('pliant',.41,.025,48.,.0032,900.),cond('rate_gain',.12,ratio=.65,scale=.15),
       cond('strong',.66,.009,89.,.0015,2200.),cond('deep',.5,.18,5.,.0016,500.)]
    return {'probe' if i in DIAG else 'delivery':grid[j]}
def clock(i,j):
    if i not in TEST:return 'clean'
    return ['clean','fifo','decimate','bias'][(j+i+i//4+2*((i-TEST.start)//16))%4]
def options(mode,env,d,condition,heads):
    if mode=='archive':
        a=w2.j2.params()
    elif mode=='no_veto':
        a=s3.params('S2',None,'normal')
    else:
        a=s3.params('veto',dict(net=heads[mode]),'normal')
    a['obs'][13]=5.
    if condition=='fifo':a['hold']=1
    elif condition=='decimate':a['obs'][5]=5
    elif condition=='bias':a['obs'][6]=.04
    else:check(condition=='clean','clock')
    return dict(env=env,n=CFG['ticks'],speed=d['speed'],horizon=130,**a)
def rows_per_tick(z,e,a):
    # Use labels in double precision before exporting float32. Never reconstruct a
    # marginal threshold event from a rounded sensor channel.
    X=fit.inputs(e[:,:12],e[:,224:240]);Y=fit.labels(e[:,12:16])
    check(len(X)==len(Y)==len(z)-2 and np.isfinite(X).all(),'causal matrix')
    lifts=np.flatnonzero(z[:,74]>0)
    diag=e[2:,242].astype(int)
    check(lifts.min(initial=3)>=2 and int(Y[lifts-2,diag[lifts-2]].sum())==a['actual_load_count'],'actual lift label')
    return X,Y
def compress(Z,Y):
    idx=np.linspace(0,len(Y)-1,CFG['samples_per_trace']).round().astype(int)
    return Z[idx],Y[idx],int(len(np.unique(idx)))
def trial(env,i,j,initial,env_key,material,variant,heads,out):
    from . import g3
    d=mission(i,j);sensor=clock(i,j)
    params=options(variant,env,d,sensor,heads)
    ref=w2.commands(d,CFG['ticks'])
    a,z,e,r,w=w2.invoke(params,d,initial,material,ref)
    views=w2.measure(a,z,e,r,w)
    X,Y=rows_per_tick(z,e,a)
    trace=g3.timing(z[:,73:88],e[:,12:16],e[:,240:256])
    key=f'{j:02}_{env_key}_{variant}'
    a.update(key=key,slot=j,regime=env_key,setting=material['name'],variant=variant,clock=sensor,scenario=d,material=material,
       late=trace['late'],possible=trace['actual_possible'],only_veto_loaded=trace['only_veto_loaded'],
       actual_blocked=trace['late_unloaded'],missed_stance=trace['missed_15'],
       released_unloaded=trace['released_unloaded'],
       trajectory_sha256=w2.store_trace(out/(key+'.npz'),z,e,r,w,views))
    if variant not in ('no_veto','archive'):
        sample=np.arange(0,len(X),11)
        pred=fit.reference(X[sample].astype(float),params['obs'])
        a['online_error']=float(np.max(np.abs(pred-e[sample+2,244:246])))
        # Rounding accumulated signals to float32, clamping and extreme inputs are
        # tracked independently from control outcomes.
        a['sample_disagreement']=int(np.sum((pred>=.9)!=(e[sample+2,244:246]>=.9)))
    if i not in TEST:
        xx,yy,unique=compress(X,Y);a.update(sampled=len(yy),unique=unique)
        return a,(xx,yy)
    return a,None
