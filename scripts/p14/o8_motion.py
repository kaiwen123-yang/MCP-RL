"""O8. Commands are computed from causal estimates. Mission labels and truth stay in the evaluator."""
from .common import *
from . import j8_plant as p,m8_driver as m,continuation as ct,w2,m_run
from p09.reward import scoped
import ctypes, numpy as np,hashlib
LIB=ROOT/'work/motionO8/w2_trot.so'
CFG=read(ROOT/'experiments/terrain_memory/p14/o8-protocol.json')
TRAIN,VAL,FLOW,PROBE,CLOCK,SHORT,LONG,STRESS=[range(*r)for r in CFG['blocks']]
N=CFG['n8']
F='mix_adaptive_recover'
def old(name):
    k='P04-dev-PX14N8-e000-M8-'+name
    return ct.verified(N,'P14N8',k),ct.root(N)/k

def donor():
    info,path=old('freeze')
    f=path/'fusion.npz'
    check(info['enabled'] and info['weights']==sha(f)and info['origin']==CFG['origin'],'frozen N8')
    with np.load(f)as z:return dict(z)

def mission(i,long=False,stress=False):
    block=next(b for b in (TRAIN,VAL,FLOW,PROBE,CLOCK,SHORT,LONG,STRESS)if i in b)
    d,worlds,_=scoped(p.drive.scene,TRAIN=block,VAL=(),TEST=())(i)
    # Blocked assignments before any motion. Both turn signs, four route classes.
    n=i-block.start
    d['bend']=1 if (n//16+d['route']+n%2)%2 else -1
    if block==STRESS:d['speed']=1.2
    elif block in (FLOW,PROBE,CLOCK):d['speed']=.9
    if block in (SHORT,LONG,TRAIN,VAL):
        d['speed']=.5 if (n%16)//4==0 else .9
        u=n%4
        d.update(route=u,mission=p.drive.CFG['missions'][u],layout=p.drive.CFG['layouts'][(n//4+u+n//16)%4],
                 bend=1 if (n//16+u+n//4)%2 else -1)
    r=p.drive.commands(d,6000 if long else 3600)
    if long:d['layout']='tile_0.36' if (n//4+n%2+n//32)%2 else 'lane_1.1'
    span=np.cumsum(.002*r[:,0]*np.cos(r[:,1]))
    d['frac']=float((span[1774]+np.random.default_rng(84339+i).uniform(-.18,.26))/span[-1])
    # Stronger friction and bearing contrast after loading, same nominal pre-contact.
    if block in (TRAIN,VAL,PROBE):
        rng=np.random.default_rng(488119+i)
        for h,w in enumerate(worlds):
            if h&1:
                w['cond'][0]=float(rng.uniform(.18,.28)) if h==1 else worlds[1]['cond'][0]
                w['profile'][1]=-w['cond'][0]*.30
                w['profile'][2]=.095
            if h&2:
                w['cond'][1]=float(78.+(i%5)*4.)
        worlds[3]['cond'][2:]=worlds[2]['cond'][2:]
        worlds[3]['profile'][4]=worlds[2]['profile'][4]
    return d,worlds,r

def long_route(tag,i):
    return tag=='joint12' or tag in ('traction','clock')and i%32<16

def design(tag,long,enabled=True):
    a={}
    def add(name,model='mix',pre=-1,body=3,code=0,adaptive=True,hidden=False,screen=1,once=False,flags=9,sensor='force',clock='blend'):
        repeat=long and not once
        a[name]=((model,pre,-1,int(hidden),screen),(clock,sensor,flags+4*repeat+16*adaptive+32*body,code))
    if tag=='tree':
        return {name:(rule,(*settings,0))for name,(rule,settings)in p.configs('tree').items()}
    if tag=='probe':
        for pulse,flags in [('full',9),('early',8),('brief',11)]:
            for j in range(3):
                if pulse=='brief'and not j:continue
                for blind in (0,1):
                    add(f'{pulse}_{j}_{blind}','blind' if blind else 'visible',j,0,0,False,blind,0,flags=flags)
        return a
    if tag=='clock':
        for clock in ('instant','fifo','blend','planned'):
            for sensor in ('force','pair','dwell'):
                add(clock+'_'+sensor,code=7,sensor=sensor,clock=clock)
        return a
    if tag in ('traction','stress'):
        for name,body,code in [('screen',0,0),('n8',3,0),('selective',3,1),('traction',3,2),('reach',3,4),
                               ('both',3,7),('reach_only',0,4),('traction_only',0,2),('body',1,7),('landing',2,7)]:
            add(name,body=body,code=code)
        add('simple','rule',0,0,0,False)
        return a
    kind='physical'if enabled else 'mix'
    direct='paired'if enabled else 'matchdirect'
    for name,method in [('B',kind),('D',direct)]:
        for mode in ('natural','active'):
            for feedback in ('screen','guard'):
                on=feedback=='guard'
                add('_'.join((name,mode,feedback)),method,0 if mode=='natural'else -1,
                    3 if on else 0,7 if on else 0,False)
    add('n8')
    add('n8_screen',body=0)
    add('always',kind,adaptive=False)
    add('risk_only',kind,code=1,adaptive=False)
    add('rule','rule',0,0,0,False)
    add('rule_guard','rule',0,3,7,False)
    if long:add('single',kind,code=7,adaptive=False,once=True)
    if enabled:
        add('uncorrected','uncorrected',code=7,adaptive=False)
        add('without_cost','nocost',code=7,adaptive=False)
        add('keep_margin','preserve',code=7,adaptive=False)
        for j in range(3):
            for hide in (0,1):
                add(f'packet_{j}_{hide}','hidden'if hide else 'seen',j,0,0,False,hide,0)
    return a

def pairs(tag,long,enabled):
    if tag=='probe':
        for freq in ['full','early','brief']:
            for j in range(int(freq=='brief'),3):
                yield f'{freq}_{j}_0',f'{freq}_{j}_1','visible'
                if j and freq!='brief':yield f'{freq}_{j}_0',f'{freq}_0_0','probe'
        return
    if tag=='tree':return
    choices=design(tag,long,enabled)
    primary={'clock':'blend_force','traction':'both','stress':'both'}.get(tag,'B_active_guard')
    for name in choices:
        if name!=primary:yield primary,name,'combined'
    if tag.startswith('joint')and enabled:
        for j in range(3):yield f'packet_{j}_0',f'packet_{j}_1','visible'

driver=scoped(m.run,LIB=LIB,original=scoped(p.run,LIB=LIB))
def run_one(env,start,d,w,r,model,rule,setting,long,folder,name,onset=0):
    lib=ctypes.CDLL(str(LIB))
    buf=np.zeros((len(r),12))
    p.configure(lib,'o8_set','iip',setting[-1],onset,buf)
    try:a,arr,x,c,y=driver(env,start,d,w,r,model,rule,setting[:3],long)
    finally:p.configure(lib,'o8_set','iip',0,0,None)
    z,e,ref,wet,lifts=arr
    log=buf[:len(z)]
    ctime=log[:,:4]
    check(np.isfinite(log).all() and np.all(np.diff(ctime,axis=1)>=0) and np.array_equal(ctime[:,3],z[:,116]),'timing channels')
    cost=np.diff(ctime,prepend=0.,axis=1)
    a.update(code=setting[-1],onset=onset,limited_ticks=int((log[:,9]>1e-7).sum()),
             slip_cue_ticks=int((log[:,7]>.2).sum()),peak_lower=float(log[:,9].max()),
             timing_us=np.percentile(cost,[50,95,99,100],axis=0).tolist(),
             over2ms=int((ctime[:,-1]>2000).sum()),trigger_cost=[cost[v['event']].tolist()for v in a['events8']],
             load_mae=float(np.mean(abs(e[:,4:8]-e[:,12:16]))),
             velocity_rmse=float(np.mean((e[:,:2]-z[:,19:21])**2)**.5),
             slip_per_m=float(a['slip_m']/max(.05,a['progress_m'])))
    a['low_slip']=bool(a['qualified']and a['progress_m']>.05 and a['slip_per_m']<=.03)
    a['all_pass']=bool(a['low_slip']and a['qualified_in_time'])
    path=folder/(name+'-o8.npz')
    np.savez_compressed(path,clock_and_guard=log.astype('f4'))
    a['o8_trace']=sha(path)
    # Exact minimum joint reserve and continuation targets at each transfer horizon.
    dec=a['decision'];moves=lifts[lifts[:,0]>=dec]
    aux=[]
    for n in [1,2,4,8,13,0]:
        reach=bool(len(moves)>=n) if n else a['completed']
        end=int(moves[n-1,0])+1 if n and reach else len(z)
        sl=slice(max(0,dec),end)
        margin=float(z[sl,120].min()) if end>max(0,dec)else 0.
        failed=bool(np.any(moves[moves[:,0]<end,7]==0))
        aux.append([margin,float(reach and not failed and margin>0)])
    a['reserve_targets']=aux
    return a,arr,x,c,y

def panel(dst,tag,i,h,start,models,enabled):
    long=long_route(tag,i)
    variants=design(tag,long,enabled)
    def run(env,init,d,w,r,models,rule,setting,repeat):
        k=next(n for n,v in variants.items()if v==(rule,setting))
        for attempt in range(4):
            a,arr,x,c,y=run_one(env,init,d,w,r,models,rule,setting,repeat,dst,k)
            if tag!='tree' or ((a['event']<0 or a['first_probe8']==p.core.PRE[rule[1]]) and
                              (a['consumed']<0 or a['first_action']==rule[2])):return a,arr,x,c,y
            check(any(b['probe_miss']or b['post_miss']for b in a['events8']),'non-clock branch mismatch')
            miss=dst/(k+'-miss-'+str(attempt));miss.mkdir()
            w2.store_trace(miss/'motion.npz',*arr)
            (dst/(k+'-o8.npz')).rename(miss/(k+'-o8.npz'))
            np.savez_compressed(miss/'trace.npz',events=x,cost=c,y=y);put(miss/'censored.json',a)
        raise ValueError('forced branch missing after local misses')
    execute=scoped(p.panel,LIB=LIB,mission=mission,run=run,configs=lambda *_:variants,
                   pairs=lambda *_:pairs(tag,long,enabled))
    return execute(dst,i,h,start,'tree' if tag=='tree'else 'route' if long else 'online',models,True)
