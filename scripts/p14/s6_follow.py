"""Follow-ups share the first legal support clock and the same prewrite checks."""
from .common import W,read
from .s6_scene import Release,Capacity,Scene,CHANNELS,CAPS,shape,phi,np
from .s6_signal import features,instantaneous
from .branches import score

class Policy(Release):
    def __init__(self,name,side,front,mode,stats,delay=None,tight=False):
        super().__init__(name,side,mode,front)
        self.stats=stats
        self.delay=delay
        self.tight=tight
        self.last_signal=None
        self.alert=None
        self.change=None
        self.anchor=None
        self.evidence=[]

    def observe(self,c,sid,s):
        role=self.mode
        feedback=role in ('fixed','feedback','screen')
        if not feedback:self.mode='preset'
        super().observe(c,sid,s)
        self.mode=role
        if not self.on:return
        if feedback:
            if self.tight and 0<=s<1:
                # A known temporary operating limit can only tighten the original bound.
                c.w62_upper[self.foot]=min(c.w62_upper[self.foot],.45*self.bw)
            return
        if not 0<=s<1:return
        k=int(c.start_tick)
        if self.packets and self.packets[-1][0]==k:
            pkt=self.packets[-1];reader=c.engine
            if self.anchor is None:
                anchor=min(len(reader.received)-2,max(0,round(self.start*500)-c.origin+65))
                if reader.stamps[-2]+c.origin-66>=self.start*500:
                    self.anchor=reader.received[anchor].copy()
                else:return
            stamps=np.asarray(reader.stamps[-10:-1])+c.origin-66
            feat=features(k,self.start,pkt,stamps,reader.received[-2],self.anchor,self.pair)
            if feat and (not self.last_signal or self.last_signal[0]!=pkt[1]):
                y=instantaneous(feat,self.stats['model'])
                self.evidence.append([k,pkt[1],*y])
                if self.last_signal and any(min(p,q)>2.5 for p,q in zip(y,self.last_signal[1])):
                    if self.alert is None:self.alert=dict(tick=k,source=int(pkt[1]),s=float(s))
                self.last_signal=(pkt[1],y)
        if role in ('recover06','continue06'):
            if self.alert and role=='recover06' and self.change is None and s<=.92:self.change=s
        elif self.choice is not None and self.choice['tick']==k:
            pre=self.stats['preset_b']
            self.b={'pre':pre,'read06':(-.12 if self.alert else (0. if len(self.evidence)>=2 else pre)),
                    'old':-.12,'new':-.12,'zero':0.,'positive':.12}[role]
            self.choice.update(reason=role,b=self.b)

    def fraction(self,z,orig):
        if not self.on:return orig
        if self.change is not None and z>self.change:
            z-=.12*(1-self.change)*phi((z-self.change)/(1-self.change))
        if self.b<0 and self.mode in ('new','pre','read06') and z>.52:
            return shape(z-.12*.48*phi(1.5*(z-.52)/.48),.52,0.,0.)
        # The original negative waveform remains a separate matched comparison.
        if self.mode in ('continue06','recover06'):return shape(z,.52,0.,0.)
        return super().fraction(z,orig)

    def wbc(self,c,row):
        super().wbc(c,row)
        r=self.committed
        if not r or r['tick']!=c.start_tick or 'preview_N'in r:return
        # Reuse this tick's geometry and wrench; compare candidates at 34 ms.
        # The next state and actual actuator commands are never read from the future.
        g=c.w62_allocation['G'];wrench=c.w62_allocation['required']
        requested=[]
        for b in (.12,0.,-.12):
            alpha=shape(.68,.52,self.front,b)
            wt=np.full(4,1+alpha)
            wt[c.next_pair]=1-alpha
            scale=np.repeat(wt,3)
            z=np.linalg.lstsq(g*scale,wrench,rcond=None)[0]
            f=(scale*z).reshape(4,3)+c.w59_action_reference
            requested.append(float(f[self.foot,2]))
        limit=float(c.w62_upper[self.foot])
        alert=bool(requested[0]>limit and requested[2]<=limit)
        # Directional advice, independent of the hard constrained solve on the actual arm.
        r.update(instantaneous_flag=r['strained'],strained=alert,preview_N=requested,
                 upper_N=limit if np.isfinite(limit) else None,negative_within=bool(requested[2]<=limit))

class TestSurface(Capacity):
    def __init__(self,level,h,family):
        super().__init__(CAPS[level][h],.78 if h else 1.)
        self.hidden=h;self.family=family
    def step(self,*a,**kw):
        if self.family=='capacity':return super().step(*a,**kw)
        return Scene.step(self,*a,**kw)

def options(stage,parent,block):
    import os
    if os.environ.get('P14_LANE')=='h':
        from .h import selection
    else:
        from .g import selection
    config=selection()
    side=parent%2
    if stage=='table':
        channel='clean' if (parent//2)%2==0 else 'wire'
        group=(parent-15712)//8
        family=('capacity','slip','threshold')[group]
        for h in (0,1):
            for a,front in enumerate((-.12,0.,.12)):
                for b,mode in enumerate(('new','zero','positive')):
                    label=f'h{h}a{a}b{b}'
                    yield label,channel,Policy(label,side,front,mode,config),TestSurface(config['level'],h,family)
                    if parent<15728 and (h,a,b)in ((0,1,1),(1,2,0)):
                        for suffix in ('_same','_name'):
                            name=label+suffix
                            p=Policy(label if suffix=='_same' else name,side,front,mode,config)
                            yield name,channel,p,TestSurface(config['level'],h,family)
    elif stage=='main':
        family='capacity' if parent<15616 else 'slip' if parent<15620 else 'threshold'
        channel='clean' if parent//2%2==0 else 'wire'
        for h in (0,1):
            for a in (0,1):
                for mode in ('pre','read06','old','new'):
                    name=f'h{h}a{a}_{mode}'
                    yield name,channel,Policy(name,side,.12*a,mode,config),TestSurface(config['level'],h,family)
    elif stage=='c2':
        for loss in (None,10,26,42):
            for mode in ('continue06','recover06'):
                key=f'l{loss or 0}_{mode}'
                yield key,('clean','wire')[parent//2%2],Policy(key,side,0.,mode,config),Capacity(10.,.52 if loss else 1.,loss or 0)
    else:
        for delay in (0,10,-1):
            for mode in ('fixed','screen','feedback'):
                key=f'd{delay if delay>=0 else "real"}_{mode}'
                yield key,'clean',Policy(key,side,.12,mode,config,delay,bool(block)),Capacity(10.)

def compare_options(stage,items,event,compare):
    if stage=='table':
        for h in (0,1):
            for a in range(3):
                mid=f'h{h}a{a}b1'
                t=items[mid]['start']
                for b in (0,2):
                    compare(mid,f'h{h}a{a}b{b}','choice',None if t is None else t+.026)
            for name in items:
                if name.startswith('h'+str(h)) and '_'in name:
                    compare(name.split('_')[0],name,'replica',None)
        for a in range(3):
            for b in range(3):
                event(f'h0a{a}b{b}',f'h1a{a}b{b}','hidden')
    elif stage=='main':
        for h in (0,1):
            for a in (0,1):
                group=f'h{h}a{a}_'
                for l,r in [('pre','read06'),('old','new'),('zero','new'),('pre','new')]:
                    if group+l in items:
                        start=items[group+l]['start']
                        compare(group+l,group+r,l+'_'+r,start+.026 if start is not None else None)
        for a in (0,1):
            for mode in ('pre','read06','old','new'):
                event('h0a'+str(a)+'_'+mode,'h1a'+str(a)+'_'+mode,'hidden')
    elif stage=='c2':
        for onset in (0,10,26,42):
            base=f'l{onset}_'
            change=items[base+'recover06']['adapt']
            compare(base+'continue06',base+'recover06','recovery',change)
    else:
        for delay in ('0','10','real'):
            base='d'+delay+'_'
            start=items[base+'fixed']['start']
            for mode in ('screen','feedback'):
                compare(base+'fixed',base+mode,'decision',start+.026 if start is not None else None)

def finalize(stage,root,pilot,item,doc):
    if stage=='c2':
        item['alert']=read(root/'recovery06.json')['alert']
        x=read(root/'recovery06.json')['change']
        item['adapt']=None if x is None else doc['start']+.05*x
        item.update(score(root,item,doc,item['origin']))
