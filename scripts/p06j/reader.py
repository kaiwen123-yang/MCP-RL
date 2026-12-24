"""Branch-local 500 Hz estimator. No force labels, phases or future packets in inference."""
import hashlib,time
from pathlib import Path
import numpy as np
import torch
from p04 import closed_force as old
from p04.force_timing import Stream
from p04.large import large_model as lf
from p04.closed_native import latency
from p03.f_clock import require,sha
from p02x.resident import POOL,read

NAME='P04-dev-X5-fit-both-7661'
SOURCE='b739cfaa183e854572fad4a33e0237aea75497f3'
WEIGHT='4ce00381d8b0a33556b72c092c63379d06022257c519d3ecef05a1bd904ed8f4'
RECEIPT='c3e96ce52da32320df6c7478c57fbe1643d12d7858c5509363358503d144e022'

def model(method):
    if method in ('pd9','student'):return old.load(method,7651)
    require(method in ('lf','fused'),'registered LF method')
    f=POOL/'jobs'/(NAME+'.json')
    job=read(f);root=Path(job['runtime'])
    require(job['state']=='ended' and job['job']==NAME and job['exit_code']==0 and
        root.name=='MCP-RL-p04-'+SOURCE[:12],'training identity')
    p=root/'work/p04'/NAME
    rec=read(p/'receipt.json')
    require(sha(p/'receipt.json')==RECEIPT and rec['ok'] and rec['steps']==4096 and rec['roundtrip'] and
            rec['id']==NAME and rec['source']==SOURCE and
            sha(p/'weights.pt')==rec['files']['weights.pt']==rec['checkpoint']==WEIGHT,'LF integrity')
    ck=torch.load(p/'weights.pt',map_location='cpu',weights_only=True);cfg=ck['config']
    require(ck['step']==4096 and cfg==rec['config'] and cfg['version']=='X5.1' and cfg['arm']=='both'
        and cfg['seed']==7661 and cfg['model_sha']==sha(Path(lf.__file__)) and cfg['parameters']==72679405
        and cfg['fit_sha']==sha(root/'scripts/p05/fit.py'),'LF training configuration')
    with torch.random.fork_rng(devices=[]):
        net=lf.LargeForce('free');net.load_state_dict(ck['model'],strict=True)
    require(sum(x.numel() for x in net.parameters())==72679405,'wrong architecture')
    return net.eval(),dict(id=NAME,source=SOURCE,weight_sha=WEIGHT,receipt_sha=RECEIPT,history=65,
        parameters=cfg['parameters'],model_sha=cfg['model_sha'],ticket_sha=sha(f))

def bytes_sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).digest()

class Sensor(old.ClosedForce):
    def __init__(self,method,profile,parent,origin,history,reuse=None):
        start=time.perf_counter_ns()
        net,bound=model(method) if reuse is None else reuse
        self.load_ms=(time.perf_counter_ns()-start)*1.e-6
        self.method=method;self.profile=profile;self.parent=parent
        self.packets=[];self.received=[];self.stamps=[];self.hashes=[];self.proxy=[];self.ns=[];self.mix=[]
        self.rand=np.random.default_rng(np.random.SeedSequence([6121306,parent]))
        self.bias=self.rand.uniform(-.003,.003,12)
        self.ref=Stream('pd9',0.)
        self.analytic9=np.zeros(4,np.float32)
        self.pair_prob=[]
        require(len(history)==66 and profile in ('clean','wire','delay','noise'),'history/profile')
        super().__init__(net,bound,origin,history)
        self.meta.update(method=method,profile=profile,load_ms=self.load_ms,
            sensor_clock='Frame staged after sensing. k consumes packets sourced at k-1-age and earlier, commands at k-2-age.',
            age_unit_ms=2,branch_local=True,seed=[6121306,parent],quantile_mode='linear blend, not calibrated' if method=='fused' else 'original')
    def _push(self,q,dq,gyro,previous):
        i=len(self.packets)
        row=np.empty(39,np.float32)
        row[:12]=q;row[12:24]=dq;row[24:36]=previous;row[36:]=gyro
        if self.profile in ('noise','wire'):
            row[:12]+=self.bias+self.rand.normal(0,.001,12)
            row[12:24]+=self.rand.normal(0,.025,12)
            row[36:]+=self.rand.normal(0,.010,3)
        self.packets.append(row)
        # Periodic age growth and recovery. A held packet includes its own command.
        j=i
        if self.profile in ('delay','wire'):
            phase=(i+17*self.parent)%193
            lag=(1,3,6,2)[((i+11*self.parent)//83)%4]
            j=max(i-lag,0)
            if self.stamps:
                j=self.stamps[-1] if 60<=phase<72 else max(j,self.stamps[-1])
        x=self.packets[j]
        self.received.append(x);self.stamps.append(j)
        super()._push(x[:12],x[12:24],x[36:],x[24:36])
        if i:self.analytic9[:]=self.ref.pd(x[:12],x[12:24],x[24:36],x[36:])
        else:self.ref.previous_gyro=x[36:].astype(float)
    @torch.inference_mode()
    def predict(self):
        self.hashes.append(np.frombuffer(bytes_sha(self.window),dtype='u1'))
        self.proxy.append(np.r_[self.pd,self.analytic9])
        age=self.seen-1-self.stamps[-1]
        start=time.perf_counter_ns()
        if self.method in ('lf','fused'):
            q,z,log=self.net.outputs(torch.from_numpy(self.window[None]),torch.from_numpy(self.pd[None]))
            prob=lf.tails(self.net.distribution(log))[0,:,:,-1].numpy()
            y=torch.cat((q,z.sigmoid()),dim=-1)[0].numpy()
            require(np.isfinite(prob).all() and np.isfinite(y).all(),'nonfinite LF')
            self.pair_prob.append(prob.copy())
            values={k:y[:,i].copy() for i,k in enumerate(old.CHANNELS)}
        else:
            values=super().predict()
        self.ns.append(time.perf_counter_ns()-start)
        alpha=1.
        if self.method=='fused':
            # Predeclared interpolation, independent of mission and truth.
            alpha=min(1.,.25+.125*age)
            for key in ('median','lo','hi'):
                values[key]=alpha*values[key]+(1-alpha)*self.analytic9
        require(np.isfinite(values['median']).all() and (values['median']>=0).all(),'invalid output')
        self.mix.append(alpha)
        return values
    def step(self,w):
        row=super().step(w)
        age=self.seen-2-self.stamps[-2]
        row.update(arrival_tick=row['tick']-1,extra_age=age,obs_tick=row['tick']-1-age,command_tick=row['tick']-2-age)
        require(row['fresh'] and age>=0,'packet clock')
        return row
    def finish(self,path):
        n=len(self.ns);idx=np.arange(n)+65
        dates=np.asarray(self.stamps);age=idx-dates[idx]
        require(n==len(dates)-66 and (age>=0).all() and (np.diff(dates)>=0).all(),'source chronology')
        f=path/'j6-clock.npz'
        np.savez_compressed(f,source_index=dates,at=self.origin+np.arange(n),observation=self.origin-66+dates[idx],
            previous_command=self.origin-67+dates[idx],extra_age=age,hashes=self.hashes,proxies=self.proxy,
            mix=self.mix,received=self.received,forward_ns=self.ns,diagonal_p40=self.pair_prob)
        return dict(method=self.method,profile=self.profile,ticks=n,load_ms=self.load_ms,sha=sha(f),
                    forward=latency(np.array(self.ns)),age_max=int(age.max(initial=0)),
                    mean_lf_weight=float(np.mean(self.mix)) if n and self.method in ('lf','fused') else None,
                    scope='batch one CPU forward, excluding feature and controller time; PD9 projection runs in packet staging')

def create(w,seed,history,method):
    require(w.p06j_method==method and torch.get_num_threads()==1,'reader configuration')
    return Sensor(method,w.p06j_profile,w.p06j_parent,w.ticks,history)
