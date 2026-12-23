"""Controlled engineering-only latency experiments on non-scientific parents."""
from time import perf_counter_ns as ns
from .motion import np,read,put,check,save,now,sha,acquire,fork_one
from .pilot import Transfer,Scene
from .trajectory import shape

class Candidate(Transfer):
    def __init__(self,name,make_table):
        super().__init__(name,'read',.12,26,None)
        self.make_table=make_table
        self.lut={}
        self.build_ns=0
        self.lookups=[]
        self.hits=0

    def observe(self,c,sid,s):
        super().observe(c,sid,s)
        if self.make_table and self.on and s<=0 and not self.lut:
            begin=ns()
            # Future phase clocks only. No sensor, future state, torque or action is read.
            t=float(c.frame[0])
            for j in range(64):
                z=(t-self.start)/.05
                if z>1:break
                if z>0:
                    for b in (-.12,0.,.12):
                        self.lut[(z,b)]=shape(z,self.cut/50.,self.front,b)
                for _ in range(10):t+=.0002
            self.build_ns=ns()-begin

    def fraction(self,z,orig):
        if not self.on or not 0<z<1:return super().fraction(z,orig)
        start=ns()
        hit=False
        if self.make_table and (z,self.b) in self.lut:
            result=self.lut[z,self.b]
            hit=True
        else:result=super().fraction(z,orig)
        elapsed=ns()-start
        self.hits+=int(hit)
        self.lookups.append([z,self.b,elapsed,int(hit)])
        return result

FIELDS=('mission','sensors','observer','geometry','ledger','joint','prestage','packet_ready','cache_hit')
class Instrument(Scene):
    def __init__(self,hidden,early):
        super().__init__('weak',hidden)
        self.early=early

    def install(self,w,p,n):
        super().install(w,p,n)
        j=w.joint
        obs=j.observer
        self.obs=type(obs).__module__+'.'+type(obs).__name__
        self.start=w.ticks
        self.clocks=np.zeros((n,len(FIELDS)),dtype=np.int64)
        self.armed=None
        self.failures=0
        def monitor(target,name,index):
            old=getattr(target,name)
            def timed(*args,**kwargs):
                i=w.ticks-self.start
                start=ns()
                value=old(*args,**kwargs)
                if 0<=i<n:self.clocks[i,index]+=ns()-start
                return value
            setattr(target,name,timed)
        monitor(w.mission,'update',0)
        monitor(j,'measurements',1)
        monitor(j,'control',5)
        if hasattr(obs,'geometry'):monitor(obs,'geometry',3)
        if hasattr(obs,'_ledger'):monitor(obs,'_ledger',4)
        ordinary=obs.observe
        step=obs.completed
        def observe(t,bottom,velocity):
            i=w.ticks-self.start
            if self.armed is not None:
                # Only the exact next publication can consume the sealed result.
                check(self.armed==(i,t) and abs(obs.time-t)<1.e-9 and not obs.packet,'stale packet')
                self.armed=None
                self.clocks[i,8]=1
                return
            s=ns()
            value=ordinary(t,bottom,velocity)
            self.clocks[i,2]+=ns()-s
            return value
        def completed(t0,t1,bottom,velocity,force):
            value=step(t0,t1,bottom,velocity,force)
            i=w.ticks-self.start+1
            if i<n and len(getattr(obs,'packet',()))==10:
                self.clocks[i,7]=1
                if self.early:
                    check(self.armed is None and abs(obs.packet[-1][1]-t1)<1.e-9,'incomplete packet')
                    start=ns()
                    ordinary(t1,bottom,velocity)
                    self.clocks[i,6]=ns()-start
                    check(not obs.packet and abs(obs.time-t1)<1.e-9,'observer not published')
                    self.armed=(i,t1)
            return value
        obs.observe=observe
        obs.completed=completed

    def save(self,where):
        super().save(where)
        with np.load(where/'motion.npz',allow_pickle=False)as obj:
            costs=obj['costs']
        m=self.clocks[:len(costs)]
        actual=costs[:,-1].astype(float)
        # Full control cost already contains table preparation; charge early work exactly once.
        charged=actual+m[:,6]
        def summary(x):
            if len(x)==0:return None
            return dict(n=len(x),median_ms=float(np.median(x)*1e-6),
                        mean_ms=float(x.mean()*1e-6),p95_ms=float(np.quantile(x,.95)*1e-6),
                        over2=int((x>2e6).sum()),over20=int((x>20e6).sum()))
        times={}
        for name,ix in [('all',np.ones(len(m),bool)),('ordinary',costs[:,1]==0),('mpc',costs[:,1]==1)]:
            times[name]={v:summary(m[ix,q]) for q,v in enumerate(FIELDS[:7])}
            for label,x in [('sense',costs[:,3]),('pre_update',costs[:,4]),('solve',costs[:,5]),
                            ('plan',costs[:,8]),('wbc',costs[:,9]),('write',costs[:,10]),
                            ('sense_to_port',actual),('charged',charged)]:
                times[name][label]=summary(x[ix])
        look=np.asarray(self.p.lookups,float).reshape(-1,4)
        np.savez_compressed(where/'profile.npz',fields=FIELDS,clocks=m,lookups=look)
        save(where/'profile.json',dict(timing=times,observer=self.obs,table=self.p.make_table,
              build_ns=self.p.build_ns,lookup_ns=float(look[:,2].sum()),lookups=len(look),
              hits=self.p.hits,early=self.early,ready=int(m[:,7].sum()),consumed=int(m[:,8].sum()),
              remark='Nested timers overlap. No hardware or real-time claim; prior work charged.'))

def measure(out,index,n):
    parent=15104+index
    w,spec,stamp=acquire(out,parent,patch=index%2==1)
    if not w:
        put(out/'control.json',dict(status='no_entry',parent=parent,reason=stamp))
        return dict(status='no_entry',physical=0,positions=4)
    choices=[('direct',False,False),('table',True,False),('early',False,True),('both',True,True)]
    if index%2:choices=choices[::-1]
    results={}
    signatures=set()
    for arm,table,early in choices:
        put(out/'live.json',dict(at=now(),phase=arm,completed=len(results),planned=4))
        p=Candidate(arm,table)
        scene=Instrument(index%2,early)
        v=fork_one(w,spec,stamp,out,arm,1 if index%4<2 else -1,n,p,scene)
        root=out/('run-'+arm)
        profile=read(root/'profile.json')
        signatures.add((v['trace_hash'],v['ctrl_hash'],v['ticks'],v['actor'],v['stop'],v['lifts']))
        results[arm]=dict(profile=profile,trace=v['trace_hash'],cmd=v['ctrl_hash'],
            steps=v['steps'],stop=v['stop'],success=v['success'],bad=v['hard']['bad_ticks'])
        print(arm,v['ticks'],profile['hits'],profile['consumed'],v['trace_hash'][:14],flush=True)
    equal=len(signatures)==1
    put(out/'control.json',dict(parent=parent,n=n,arm_order=list(results),rows=results,equal=equal))
    return dict(status='measured' if equal else 'diverged',physical=4,positions=4,
                equal=equal,blocked=not equal,reason=None if equal else 'precompute changed motion')
