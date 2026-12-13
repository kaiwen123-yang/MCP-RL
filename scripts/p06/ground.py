"""S6 native TM02 functional test. Shadow and controlled branches share a motion prefix.
The observer uses simulated previous measured vertical force, foot position and the soft mask.
No direct reads of hidden column states. Its cap-law observer is not TM02 ground truth.
"""
from p06.common import *
import numpy as np
import torch
from p04 import closed_domain as domain,closed_joint as joint,closed_transfer as transfer,closed_permission as permit
from p04 import native_p1 as native
from p05.revisit import model
from w62.motion.world import save
ARMS=('memory_off','memory_trace','memory_stats','memory_current')
# Distinct matched physical starts. Do not change the physical TM02 law between arms.
def spec_for(i):
    check(0<=i<12,'index')
    a=domain.design(1 if i%2==0 else 3)
    rng=np.random.default_rng([2026121321,i])
    m=[0.,.30,.55,.73,.82,.46][i//2]
    d=a['domain']
    mu=float([.5,.47,.44,.40,.36,.31][i//2])
    offset=[.065,(-1)**i*.068,.03] if m else [0.,0.,0.]
    d.update(parent=i,route='forward'if i%2==0 else 'reverse',hard_mu=mu,soft_mu=mu,
             yaw_rad=float(rng.uniform(-.042,.042)),vy_m_s=float(rng.uniform(-.015,.015)),
             id=PREFIX+f'ground-{i:02d}',tier='memory',source_group=f'ground-{i:02d}',
             random_key=[2026121321,i],load_kg=m,load_offset_body_m=offset,specimen=None,material_log_multipliers=None)
    a.update(parent=i,seed=2026121321,protocol=PREFIX+'ground',group='memory',method='pd9',route=d['route'],
             load_kg=m,load_offset_body_m=offset,arms=list(ARMS),domain=d,planned=4,
             cards={'short_brake':250}if (i//2)%2==0 else {'hidden_hold':750},reference=None,
             action='Compare the same PD9 prep plus a bounded pressure-history correction in the original legal window.',
             panel_sha256=sha(Path(__file__)),generator_sha256=sha(Path(__file__)))
    return a

class FootMap:
    def __init__(self):
        self.count=0;self.t=0.;self.entries={};self.previous={};self.accepted=0
    @staticmethod
    def cell(xy):return tuple(np.floor(np.asarray(xy)/.04).astype(int))
    def observe(self,now,foot,normal,soft):
        self.t=now;self.count+=1
        if self.count%10:return
        # One aggregated force sample per 2ms, accumulated only after the physical step.
        for leg,(v,f,on)in enumerate(zip(foot,normal,soft)):
            if not on or f<=1.:continue
            cell=self.cell(v[:2]);r=self.entries.get(cell)
            if r is None:
                r=dict(c=0.,q=0.,r=0.,last=now-.002,trace=[],visits=0,peak=0.,imp=0.,maximum=0.)
                self.entries[cell]=r
            dt=max(.002,now-r['last'])
            if dt>.040:
                self.previous[cell]=dict(last=r['last'],c=r['c'],q=r['q'],r=r['r'],peak=r['peak'],imp=r['imp'],
                    maximum=r['maximum'],trace=r['trace'].copy())
                r.update(trace=[],visits=r['visits']+1,peak=0.,imp=0.,maximum=0.)
            # P03 cap_slow proxy, previous measured pressure divided by 0.001 m².
            pressure=float(f)*1000.
            r['c']=max(r['c'],(pressure-60000.)/1.2e6)
            r['q']=np.exp(-dt/2)*r['q']+(1-np.exp(-.002/2))*1e-6*pressure
            r['r']=np.exp(-dt/16)*r['r']+(1-np.exp(-.002/16))*.5e-6*pressure
            pen=50.*(pressure/3e6+r['c']+r['q']+r['r'])
            r['peak']=max(r['peak'],float(f));r['imp']+=float(f)*.002;r['maximum']=max(r['maximum'],pen)
            r['trace'].append((float(f),pen));r['last']=now
            self.accepted+=1
    def query(self,xy,old=False):
        key=self.cell(xy);r=(self.previous if old else self.entries).get(key)
        if not r:return np.zeros(70),False,False
        gap=max(0.,self.t-r['last'])
        h=50*(r['c']+r['q']*np.exp(-gap/2)+r['r']*np.exp(-gap/16))
        pre=50*(r['c']+r['q']+r['r'])
        tr=np.array(r['trace'])
        # Normalize the observed episode prefix into 32 time bins; no continuation or future samples.
        samples=np.linspace(0,len(tr)-1,32);seq=[np.interp(samples,np.arange(len(tr)),x)for x in tr.T]
        return np.r_[h,gap,pre,r['peak'],r['imp'],r['maximum'],*seq],True,key in self.previous

def readout(arm):
    which={'memory_off':'trace','memory_current':'geo','memory_trace':'trace','memory_stats':'stats'}[arm]
    d,r=complete('P04-dev-X5-mem-'+which+'-8411')
    p=d/'model.pt';check(sha(p)==r['checkpoint'],'memory model')
    z=torch.load(p,weights_only=True,map_location='cpu')
    net=model().eval();net.load_state_dict(z['net'],strict=True)
    check(z['cfg']['arm']==which and z['cfg']['seed']==8411 and z['step']==4096,'model origin')
    def predict(x):
        with torch.inference_mode():
            raw=(torch.tensor(x,dtype=torch.float32)-z['mean'])/z['sd']
            pred=net(raw.clamp(-5,5)*z['mask'])*z['ys']+z['ym']
            check(bool(torch.isfinite(pred).all()),'predictor')
            return pred[:,2,0].clamp(0,200).numpy().astype(float),int(((raw.abs()>5)&(z['mask']>0)).sum())
    return predict,r['checkpoint']

class Materials(permit.Permission):
    def _redistribute(self,forces,mq,active,required=None):
        result,wrench=super()._redistribute(forces,mq,active,required)
        if not getattr(self,'mem_ready',False)or self.transfer_pending is None:return result,wrench
        p=self.transfer_pending
        if p['tick']!=self.start_tick:return result,wrench
        pair=p['pair']
        world=self.obs_world
        pos=world.data.geom_xpos[np.asarray(world.feet,int)[pair],:2]
        rows=[self.map.query(point)for point in pos]
        if not all(r[1]for r in rows):return result,wrench
        features=np.stack([r[0] for r in rows])
        pred,clipped=self.head(features)
        orig=result.copy();orig[pair,2]=p['old']
        weight=self.mass*9.81
        # Bias toward the stiffer of two patches. Retain the original cap and support floor.
        request=float(np.clip(.07*(pred[0]-pred[1]),-.015*weight,.015*weight))
        if self.label=='memory_off':request=0.
        v=np.zeros(4);v[pair]=p['estimated']+np.array([-1.,1.])*request/(2*transfer.GAIN)
        new,details=transfer.targets(orig,pair,v,self.w62_upper,self.cfg['force_pyramid_slope'],weight,
                          self.cfg['contact_events']['load_on_bodyweight_fraction']*weight)
        change=float(new[pair[0],2]-result[pair[0],2])
        if self.label=='memory_off':check(abs(change)<1e-10,'shadow intervention')
        self.mem.append(dict(tick=int(self.start_tick),pair=pair.tolist(),request=request,delta=change,
            previous_visit=[bool(r[2]) for r in rows],cells=[list(map(int,self.map.cell(k)))for k in pos],
            prediction=pred.tolist(),prior_samples=self.map.accepted,clipped=clipped,
            observed_before=float(self.map.t),time=float(world.data.time),raw_pd9=p['estimated'].tolist(),
            original_pd9_target=result[pair,2].tolist(),new_target=new[pair,2].tolist()))
        self.mem_x.append(features)
        check(self.map.t<=world.data.time+1e-9 and abs(new[pair,2].sum()-result[pair,2].sum())<1e-8,'clock and sum')
        self.transfer_counts['nonzero']+=int(abs(details[-1])>0)-int(abs(p['details'][-1])>0)
        p.update(new=new[pair,2].copy(),details=details)
        return new,wrench

def setup(path,spec,control):
    w=domain.build(path,spec,control)
    if w.stop:return w
    w.ctl.map=FootMap();w.ctl.obs_world=w
    native_after=w.joint.after_physics
    def observer(dt,actual):
        native_after(dt,actual)
        w.ctl.map.observe(float(w.data.time),w.data.geom_xpos[np.asarray(w.feet,int)],actual[:,2],w.joint.soft)
    w.joint.after_physics=observer
    return w
def configure(w,spec,card,arm,tr,a,b):
    joint.ARMS[arm]=joint.ARMS['ppo_pd9_prep']
    joint.configure(w,spec,card,arm,tr,a,b)
    c=w.ctl;c.permissions=[];c.live_permission=True
    c.mem_ready=True;c.mem=[];c.mem_x=[];c.label=arm
    c.head,c.mem_pin=readout(arm)
    return evaluate
def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    c=w.ctl
    result=domain.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    save(w.out/'memory.json',dict(records=c.mem,weight=c.mem_pin))
    np.savez_compressed(w.out/'features.npz',features=np.asarray(c.mem_x).reshape(-1,2,70))
    rows=[r for r in c.mem if abs(r['delta'])>1.e-9]
    mask=sum(any(r['previous_visit'])for r in c.mem)
    result['memory']=dict(queries=len(c.mem),corrections=len(rows),revisit_queries=mask,
        revisit_changes=sum(any(r['previous_visit'])for r in rows),model=c.mem_pin,
        max_correction_N=max([0.]+[abs(r['delta']) for r in rows]),clipped=sum(r['clipped']for r in c.mem),
        cells=len(c.map.entries),first=rows[0]['tick'] if rows else None,
        simulated_force_and_position=True,history_proxy='P03 cap observer, not simulator state')
    return result
def experiment(out,rev,i):
    torch.set_num_threads(1)
    spec=spec_for(i)
    save(out/'allocation.json',spec)
    v=native.execute(spec,out,control=Materials,setup=setup,select=domain.select,configure=configure)
    save(out/'result.json',v)
    check(v['status'] in ('complete','no_decision','no_source'),'technical interruption '+v['status'])
    checks=[]
    if v['status']=='complete':
        card=next(iter(spec['cards']))
        base=out/(card+'-'+ARMS[0])
        for arm in ARMS[1:]:
            live=out/(card+'-'+arm)
            with np.load(base/'signals.npz') as a,np.load(live/'signals.npz') as b:
                row=dict(arm=arm)
                for name in ('applied_ctrl','raw_fz','trace'):
                    n=min(len(a[name]),len(b[name]))
                    diff=np.flatnonzero(np.any(a[name][:n]!=b[name][:n],axis=1))
                    row[name+'_first_index']=None if not len(diff)else int(diff[0])
                checks.append(row)
    compact={k:{q:x.get(q)for q in ('success','completed','memory','physical','stop','work_J','slip_m','peak_force_N',
                'first_lift_ms','still200','directed_progress_m')}for k,x in v['rows'].items()}
    return dict(ok=True,condition=v['status'],planned=4,observed=len(compact),results=compact,first_effects=checks,
                problem=v.get('reason'),privileged_observer=True,scope='native simulated measured pressure and map location')
if __name__=='__main__':
    i=int(sys.argv[1]);run(f'ground-{i:02d}',experiment,i)
