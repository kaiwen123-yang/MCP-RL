"""Bounded changes of the soft tracking objective during measured descent, never of GRF."""
import time
import numpy as np
from p06j import control as prior,reader
from p04 import closed_audit as audit
from p04.native_review import check,read,sha,packet
from .design import ARMS,ANCHORS

def correction(h,v,slip,az,normal,tangent):
    # h is signed current sole clearance above the model's rigid reference plane.
    # Limit the *additional* desired acceleration. No change to hard constraints.
    d=np.zeros(3)
    if h<=0. or h>=.014 or v>=-.055:return d
    ramp=min(1.,(.014-h)/.004)
    if normal:
        need=max(0.,(v*v-.085**2)/(2.*max(.00035,h-.00055)))
        d[2]=ramp*min(22.,max(0.,need-az))
    if tangent:
        norm=float(np.linalg.norm(slip))
        d[:2]=-ramp*slip*min(18.,14./max(norm,1.e-12))
    return d

class Landing(prior.Combined):
    impact_context=None
    def wbc(self,t,data,mq,mission,scheduled,observed,grf,soft,material_info):
        # Only the WBC live evaluation sees this context; the MPC forecast, B0
        # landing coordinates, absolute time, apex and committed action are unchanged.
        if self.feedback_active:self.impact_context=(t,mq,scheduled,observed,soft)
        try:return super().wbc(t,data,mq,mission,scheduled,observed,grf,soft,material_info)
        finally:self.impact_context=None

    def _swing_reference(self,t,leg):
        p,v,a=super()._swing_reference(t,leg)
        if self.impact_context is None or self.r2_blocked or not self.j6_lifts:return p,v,a
        now,mq,scheduled,observed,soft=self.impact_context
        nz,xy,blind=self.impact_mode
        s=self.swing[leg]
        if not(nz or xy) or abs(t-now)>1.e-9 or scheduled[leg] or observed[leg] or s is None or t<s['apex'] or t>=s['end']:return p,v,a
        if not blind and (self.j6_lifts<5 or soft[leg]):return p,v,a
        vel=mq['foot_velocity'][leg];h=float(mq['feet'][leg,2]-self.radius[leg])
        cfg=self.cfg['wbc']
        native_a=a+cfg['swing_kp']*(p-mq['feet'][leg])+cfg['swing_kd']*(v-vel)
        slip=mq['contact_velocity'][leg,:2]
        d=correction(h,vel[2],slip,native_a[2],nz,xy)
        if d.any() and hasattr(self,'j6_brake'):
            d=self.j6_brake(leg,d,h,vel[2],slip)
        if d.any():
            # WBC stores the complete task acceleration, including position and velocity feedback.
            adjusted=(a+d)+cfg['swing_kp']*(p-mq['feet'][leg])+cfg['swing_kd']*(v-vel)
            self.impact_edits.append([self.start_tick,leg,self.j6_lifts,int(soft[leg]),h,vel[2],
                                      *slip,*a,*d,*p,*v,*native_a,*adjusted])
            return p,v,a+d
        return p,v,a

class ExactLookup(reader.Sensor):
    """Read-through memoization of a frozen, deterministic float32 function.
    Hash and proxy equality are checked before any prediction is reused. All
    features and policies are rebuilt online from this branch's own physics.
    """
    def attach(self,path):
        self.memo=None;self.hits=0
        if path is None or not (path/'result.json').is_file():return
        r=read(path/'result.json')
        check(r['model']['binding']['weight_sha']==reader.WEIGHT and r['online']['profile']=='clean' and
              r['online']['sha']==sha(path/'j6-clock.npz') and r['feedback_sha256']==sha(path/'feedback.npz'),'cache source')
        with np.load(path/'j6-clock.npz') as z:
            self.memo={k:z[k] for k in ('at','hashes','proxies','diagonal_p40')}
        with np.load(path/'feedback.npz') as z:
            self.memo.update({k:z[k] for k in (*reader.old.CHANNELS,'ready')})
        self.meta['memo_receipt']=sha(path/'result.json')
    def predict(self):
        c=self.memo;k=self.next_tick-self.origin
        if c is not None:
            if (k<len(c['at']) and c['at'][k]==self.next_tick and c['ready'][k] and
                reader.bytes_sha(self.window)==c['hashes'][k].tobytes() and
                np.array_equal(np.r_[self.pd,self.analytic9],c['proxies'][k])):
                self.hashes.append(c['hashes'][k].copy());self.proxy.append(c['proxies'][k].copy())
                self.mix.append(1.);self.ns.append(0);self.pair_prob.append(c['diagonal_p40'][k].copy())
                self.hits+=1
                return {n:c[n][k].copy() for n in reader.old.CHANNELS}
            self.memo=None
        return super().predict()
    def finish(self,path):
        res=super().finish(path)
        live=np.asarray(self.ns)[self.hits:]
        check((live>0).all(),'forward timing')
        res.update(cache_hits=self.hits,forward=prior.cl.latency(live),new_forwards=len(live),
            scope='batch-one CPU forward times exclude exact matches. Input processing and lookup included in the full loop.')
        return res

def base_path(spec,folder,card):
    if spec['parent'] in ANCHORS:return ANCHORS[spec['parent']]/(card+'-later')
    return folder/(card+'-base')

def configure(w,spec,card,arm,tr,a,b):
    from p06j.strict import accept
    w.p06j_accept=accept
    prior.joint.ARMS[arm]=('ppo','median_z','lf',True,False)
    w.p06j_method='lf';w.p06j_profile='clean';w.p06j_parent=spec['parent']
    def factory(world,seed,history,method):
        sensor=ExactLookup(method,'clean',spec['parent'],a,history)
        sensor.attach(None if arm=='base' else base_path(spec,w.out.parent,card))
        return sensor
    w.p06j_reader=factory
    c=w.ctl;c.j6_lifts=0;c.j6_later=True;c.j6_late_rows=[]
    c.impact_mode=ARMS[arm];c.impact_edits=[]
    prior.joint.configure(w,spec,card,arm,tr,a,b)
    c.live_permission=True;c.permissions=[]
    return evaluate

def evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard):
    result=prior.evaluate(w,spec,doc,raw,tr,omega,ctrl,soft,hard)
    edits=np.asarray(w.ctl.impact_edits,dtype=float).reshape(-1,26)
    a,b=doc['window']
    times,target,pos,vel,mode,mapped=packet(w.out/'w55-f','control-*.npz',
        ['time','feet_acceleration_reference','feet_position_reference','feet_velocity_reference','mode','mapped_u'])
    f=w.out/'impact.npz'
    np.savez_compressed(f,edits=edits,fields='tick leg lifts soft clearance vz vt1 vt2 ax ay az dx dy dz px py pz vx vy vz_ref native_ax native_ay native_az target_ax target_ay target_az')
    from w62.motion.world import save
    save(w.out/'before-readback.json',result)
    confirmed=0
    for row in edits:
        k=int(row[0])-a;j=int(row[1]);d=row[11:14]
        check(k>=b-a and np.linalg.norm(d[:2])<=14.00000001 and 0<=d[2]<=22.00000001,'edit bounds')
        if not w.ctl.impact_mode[2]:check(row[2]>=5 and row[3]==0,'eligibility')
        if k>=len(ctrl):continue
        check(round(times[k]*500)==k+a and mode[k,j]==0 and np.array_equal(mapped[k],ctrl[k]) and
              np.array_equal(pos[k,j],row[14:17]) and np.array_equal(vel[k,j],row[17:20]) and
              np.array_equal(target[k,j],row[23:26]),'WBC edit not applied')
        confirmed+=1
    result['impact']=dict(changes=len(edits),verified=confirmed,first_tick=int(edits[0,0]) if len(edits) else None,
        evidence=sha(f),method=doc['arm'],maximum_correction=np.abs(edits[:,11:14]).max(0,initial=0.))
    result['transfer']['scope']='All arms retain J6 later transfer after two lifts and full authorization.'
    return result
