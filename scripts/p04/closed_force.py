"""Causal force predictions before MotionWorld.step. No GRF, contact state or future commands."""
from collections import deque
from pathlib import Path
import time
from p04 import ft_frozen as ft
from p04.ft_frozen import np,torch,require,read,sha,PIN,POOL
from p04.force_timing import Stream

CHANNELS=('lo','median','hi','contact_prob','sustained_prob')


def student65(method,seed):
    """Independent adapter for closed 65-frame supervised, distilled or teacher tickets."""
    require(method in ('student','distill','teacher'),'65-frame variant')
    from p04.medium import medium_train as train
    key=f'P04-dev-MF-{method}-{seed}'
    ticket=POOL/'jobs'/(key+'.json')
    lease=read(ticket)
    require(lease['job']==key and lease['state']=='ended' and lease['exit_code']==0,'student ticket')
    root=Path(lease['runtime'])
    path=root/'work/p04'/key
    rec=read(path/'receipt.json')
    require(rec['ok'] and rec['id']==key and rec['training_complete'] and rec['evaluation_complete']
            and rec['optimizer_steps']==4096 and rec['roundtrip'] and rec['manifest']==PIN
            and rec['source'][:12]==root.name[-12:] and rec['method']==method and rec['seed']==seed
            and rec['history']==rec['first_tick']==65 and rec['latest_observation_lag']==1
            and rec['source']=='76a3a91cf84f192496ba97658a2ada9048a7a57f'
            and rec['model_sha']==sha(Path(train.__file__).with_name('medium_model.py'))
            and rec['train_sha']==sha(train.__file__)
            and rec['eval_sha']==sha(Path(train.__file__).with_name('medium_eval.py'))
            and rec['checkpoint']==rec['files']['weights.pt']==sha(path/'weights.pt')
            and rec['scores_sha256']==sha(path/'scores.json'),'student binding')
    net,cfg=train.load_net(path/'weights.pt','cpu')
    require(all(rec[k]==v for k,v in cfg.items()) and cfg['kind']==('teacher' if method=='teacher' else 'student'),
            'medium state')
    require(train.state_sha(net)==rec['final_parameters']!=rec['initial_sha256'],'medium parameter hash')
    return net,dict(id=key,source=rec['source'],history=65,weight_sha=rec['checkpoint'],
                    receipt_sha=sha(path/'receipt.json'),ticket_sha=sha(ticket))


def load(method,seed):
    # Constructing a network normally advances Torch RNG even if all weights are then overwritten.
    with torch.random.fork_rng(devices=[]):
        if method in ('pd1','pd9'):
            return None,dict(id=method,history=1 if method=='pd1' else 9,analytic=method,
                             first_tick=65,source_sha=sha(Path(ft.__file__).parent/'force_timing.py'))
        if method in ('student','distill','teacher'):
            return student65(method,seed)
        require(method=='temporal9' and seed==7651,'frozen FT control')
        return ft.model(method,seed)


class ClosedForce:
    """One object per live branch. Sample k is staged only after inference for decision k."""
    def __init__(self,net,binding,origin_tick,history=None,period=1,delay_ticks=0):
        require(type(period) is int and period>=1 and type(delay_ticks) is int and delay_ticks>=0,'clock')
        self.net=net
        self.binding=binding
        self.origin=self.next_tick=int(origin_tick)
        self.length=int(binding['history'])
        self.analytic=binding.get('analytic')
        self.needs_pd=self.length==65 or self.analytic is not None
        self.first=65 if self.needs_pd else 33
        require(self.length in (1,9,65),'history length')
        self.period,self.delay=period,delay_ticks
        self.window=np.zeros((self.length,39),dtype=np.float32)
        self.pd=np.zeros(4,dtype=np.float32)
        self.integrator=Stream(self.analytic or 'residual',0.) if self.needs_pd else None
        self.seen=0
        self.pending=deque()
        self.latest=self.last=None
        self.hold=deque(maxlen=21)
        if history is not None:
            self.prime(history)
        self.meta=dict(binding=binding,origin_tick=self.origin,initial_observations=self.seen,
                       first_eligible_tick=self.origin+max(0,self.first-self.seen),history=self.length,
                       input_lag=1,command_lag=2,period=period,delay_ticks=delay_ticks,
                       units='N',legs=['FL','FR','RL','RR'],device='cpu',feedback_hz=500)
        self.metadata=self.meta

    def _push(self,q,dq,gyro,previous):
        frame=np.empty(39,dtype=np.float32)
        frame[:12]=q
        frame[12:24]=dq
        frame[24:36]=previous
        frame[36:]=gyro
        require(np.isfinite(frame).all(),'nonfinite feedback')
        if self.needs_pd:
            if self.seen:
                self.pd[:]=self.integrator.pd(frame[:12],frame[12:24],frame[24:36],frame[36:])
            else:
                self.integrator.previous_gyro=frame[36:].astype(float)
        self.window[:-1]=self.window[1:]
        self.window[-1]=frame
        self.seen+=1

    def prime(self,rows):
        """Use a contiguous prefix ending at origin-1, retaining only causal sensor columns."""
        require(not self.seen and self.next_tick==self.origin and len(rows)<=self.origin,'prefix start')
        for j,row in enumerate(rows):
            tick=self.origin-len(rows)+j
            require(len(row)>=50 and round(float(row[0])*500)==tick,'noncontiguous approach history')
            previous=rows[j-1][38:50] if j else 0.
            self._push(row[8:20],row[26:38],row[23:26],previous)

    @torch.inference_mode()
    def predict(self):
        if self.analytic:
            require(np.isfinite(self.pd).all() and np.all(self.pd>=0.),'invalid analytical estimate')
            return dict(median=self.pd.copy(),lo=None,hi=None,contact_prob=None,sustained_prob=None)
        q,logits=self.net(torch.from_numpy(self.window[None]),torch.from_numpy(self.pd[None]))
        result=torch.cat((q,logits.sigmoid()),dim=-1)[0].numpy()
        require(result.shape==(4,5) and np.isfinite(result).all() and
                np.all(result[:,:2]<=result[:,1:3]) and np.all(result[:,0]>=0.),'invalid estimate')
        return {name:result[:,i].copy() for i,name in enumerate(CHANNELS)}

    def step(self,w):
        """Call once before each w.step. w.data.ctrl then holds the previous applied target."""
        start=time.perf_counter_ns()
        tick=int(w.ticks)
        d=w.data
        require(tick==self.next_tick and round(float(d.time)*500)==tick,'prediction clock drift')
        generated=self.seen>=self.first and (tick-self.meta['first_eligible_tick'])%self.period==0
        model_ms=0.
        if generated:
            before=time.perf_counter_ns()
            prediction=self.predict()
            model_ms=(time.perf_counter_ns()-before)/1.e6
            self.pending.append((tick,prediction))
        # Capture before the native update rewrites d.ctrl. These data enter only k+1 or later.
        self._push(d.qpos[7:19],d.qvel[6:18],d.qvel[3:6],d.ctrl[:12] if self.seen else 0.)
        self.next_tick+=1
        fresh=bool(self.pending and self.pending[0][0]+self.delay<=tick)
        if fresh:
            self.latest=self.pending.popleft()
            self.hold.append(self.latest)
        source,values=self.latest if self.latest is not None else (None,None)
        row=dict(tick=tick,ready=source is not None,fresh=fresh,generated=generated,
                 forecast_tick=source,age_ticks=None if source is None else tick-source,
                 obs_tick=None if source is None else source-1,
                 command_tick=None if source is None else source-2,model_ms=model_ms)
        for name in CHANNELS:
            row[name]=None if values is None or values[name] is None else values[name].copy()
        row['latency_ms']=(time.perf_counter_ns()-start)/1.e6
        self.last=row
        return row

    def gate(self,pair,native_allowed,threshold_N,channel='median',mode='shadow',sustain=False):
        """A one-sided veto. Stale or missing evidence never changes the native decision."""
        require(channel in ('lo','median','hi') and mode in ('shadow','sync'),'gate rule')
        require(self.last is not None,'call step before gate')
        legs=np.asarray(pair,dtype=int)
        require(legs.shape==(2,) and len(set(legs))==2 and np.all((0<=legs)&(legs<4)),'support pair')
        if mode=='shadow' or not native_allowed or not self.last['fresh']:
            return bool(native_allowed)
        require(not self.analytic or channel=='median','analytical reference has no quantiles')
        if sustain:
            if len(self.hold)!=21 or self.hold[-1][0]-self.hold[0][0]!=20:
                return bool(native_allowed)
            return all(bool(np.all(r[channel][legs]>=threshold_N)) for t,r in self.hold)
        return bool(self.last[channel][legs].sum()>=threshold_N)


def create(w,seed=7651,history=None,method='temporal9',period=1,delay_ticks=0):
    """Load validated CPU weights and optionally prime from MotionWorld's actual approach log."""
    if torch.get_num_threads()!=1:
        torch.set_num_threads(1)
    net,binding=load(method,seed)
    j=w.model.actuator_trnid[:,0]
    require(np.array_equal(w.model.jnt_qposadr[j],np.arange(7,19)) and
            np.array_equal(w.model.jnt_dofadr[j],np.arange(6,18)) and
            abs(w.model.opt.timestep-.0002)<1.e-10,'MotionWorld sensor order')
    if history is None:
        history=getattr(w,'trace',[])
    if method=='temporal9' and len(history)>66:
        history=history[-66:]
    return ClosedForce(net,binding,int(w.ticks),history,period,delay_ticks)
