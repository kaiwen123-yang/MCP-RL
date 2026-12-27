from . import u5 as m,u5_drive as d,h4
from .test_z5 import panel as synthetic
from .test_b4 import fixture
from pathlib import Path
import ctypes as ct,json,unittest,tempfile,numpy as np
from scipy.optimize import minimize_scalar
from unittest.mock import patch
from types import SimpleNamespace


def line(x):
    f=ct.CDLL(str(d.LIB)).c5_line;f.argtypes=[ct.c_void_p,ct.c_void_p];f.restype=ct.c_int
    v=np.ascontiguousarray(x,dtype='f8')
    assert v.shape==(41,)
    y=np.zeros(6)
    return f(v.ctypes.data,y.ctypes.data),y


def trial(n):
    rng=np.random.default_rng(7233)
    for _ in range(n):
        xy=rng.normal(size=2);xy*=.44/np.linalg.norm(xy)
        a=np.r_[xy,rng.uniform(-.12,.12)];b=np.zeros(3)
        force=rng.uniform(1.1,150.,size=2);mu=rng.uniform(.08,.60,size=2)
        theta=rng.uniform(-np.pi,np.pi,size=2)
        k=mu*force*rng.uniform(0.,1.,size=2)
        F=np.c_[k*np.cos(theta),k*np.sin(theta),force]
        x=np.r_[a,b,F.flatten(),mu,180.,180.,rng.uniform(-21.,21.,size=6),rng.normal(0.,.27,size=6),
                np.full(6,-22.),np.full(6,22.),4.3]
        yield x


class Internal(unittest.TestCase):
    def test_registry(self):
        reg,_=m.load();m.await_inputs(m.binding())
        self.assertEqual(len(reg),216)
        self.assertEqual(sum(a['positions']for a in reg.values()),19648)
        self.assertEqual(sum(a['cost'][2]>0 for a in reg.values()),10)
        self.assertEqual(set(reg[m.GATE]['needs']),{m.panel(i)for i in m.TRAIN})
        self.assertFalse(set(m.TRAIN)&set(m.TEST))
        self.assertFalse(set(m.VAL)&set(m.TEST))
        self.assertEqual([len(m.variants(k))+len(m.ANCHORS)for k in (False,True)],[17,40])
        for ids in [m.TRAIN,m.VAL,m.TEST]:
            counts=m.Counter()
            for i in ids:
                a,worlds,r=d.scene(i)
                self.assertEqual(len(worlds),4)
                self.assertTrue(r[:,0].min()>=.13 and r[:,0].max()<=.901 and np.abs(r[:,2]).max()<.7)
                self.assertTrue(all(g['profile'][0]==0 for g in worlds))
                self.assertEqual(worlds[0]['cond'][0],worlds[2]['cond'][0])
                self.assertEqual(worlds[1]['cond'][0],worlds[3]['cond'][0])
                self.assertEqual(worlds[2]['cond'][1:],worlds[3]['cond'][1:])
                counts[a['speed'],a['layout'],a['route']]+=1
            self.assertEqual(len(counts),32)
            self.assertEqual(min(counts.values()),max(counts.values()))

    def test_catalog_and_opportunity(self):
        rows,_=m.load()
        todo={q:dict(stage='new')for q in rows}
        todo[m.GATE]['stage']='done'
        with patch.object(m.s,'get',return_value={'summary':dict(eligible=False)}):m.before_admission(rows,todo)
        self.assertEqual(sum(r['stage']=='not_selected'for r in todo.values()),20)
        self.assertTrue(m.admit(rows[m.PACK],[],todo,rows))
        self.assertTrue(all(todo[m.panel(i)]['stage']=='new'for i in m.TEST))
        todo[m.validation(*m.PAIRS[0])]['stage']='running'
        self.assertFalse(m.admit(rows[m.PACK],[],todo,rows))

    def test_interval(self):
        # Independent scalar minimizer and direct wrench calculations.
        active=0
        for x in trial(400):
            ok,w=line(x);self.assertTrue(ok)
            a,b=x[:3],x[3:6];D=(a-b)/np.linalg.norm(a-b);dir=np.stack((D,-D))
            F=x[6:12].reshape(2,3);mu=x[12:14];n=F[:,2]
            def rho(t):
                new=F+t*dir
                return np.max(np.linalg.norm(new[:,:2],axis=1)/(mu*new[:,2]))
            def allowed(t):
                motor=x[16:22]+t*x[22:28];force=F+t*dir
                return bool(np.all(motor>=x[28:34]-1.e-8) and np.all(motor<=x[34:40]+1.e-8)
                    and np.all(force[:,2]>=np.minimum(n,14.917486248)-1.e-8) and np.all(force[:,2]<=180.+1.e-8)
                    and rho(t)<=1.+1.e-7)
            def endpoint(sign):
                low,high=0.,500.
                for _ in range(40):
                    mid=.5*(low+high)
                    if allowed(mid*sign):low=mid
                    else:high=mid
                return sign*low
            lo,hi=endpoint(-1),endpoint(1)
            self.assertLess(max(abs(lo-w[0]),abs(hi-w[1])),.0003)
            for t in [w[2],w[3]]:
                self.assertTrue(allowed(t))
                new=F+t*dir
                self.assertLess(np.max(abs(new.sum(0)-F.sum(0))),1.e-11)
                self.assertLess(np.linalg.norm(np.cross(np.stack((a,b)),new-F).sum(0)),1.e-11)
            self.assertLessEqual(w[3],4.300000001);self.assertGreaterEqual(w[3],0.)
            self.assertLessEqual(w[5],w[4]+1.e-10)
            best=minimize_scalar(rho,bounds=(w[0],w[1]),method='bounded',options={'xatol':1.e-12})
            self.assertLessEqual(w[5]-best.fun,5.1e-6)
            active+=abs(w[2])>0.
        self.assertGreater(active,150)

    def test_abstain(self):
        x=next(trial(1));x[0:3]=[0.,0.,.2]
        self.assertFalse(line(x)[0])
        x=next(trial(1));x[12]=0.
        self.assertFalse(line(x)[0])
        x=next(trial(1));x[16]=33.
        self.assertEqual(line(x)[1][2],0.)
        self.assertEqual(line(x)[1][3],0.)

    def test_physics(self):
        i=16320;start=d.w2.sim.inputs(i)
        mission,worlds,ref=d.scene(i);env=d.w2.sim.environment(d.LIB)
        surface=worlds[0]
        motion,log,*_=d.rollout(env,start,mission,surface,ref,d.config(0,0))
        old=SimpleNamespace(options=h4.w4.options,SURFACES={'nominal':surface},observe=h4.w4.observe)
        ref_run=m.scoped(h4.trial,w4=old)
        lookup,prior,*_=ref_run(d.w2.sim.environment(h4.LIB),mission,start,ref,'nominal','clean','balance')
        self.assertEqual(motion['ctrl_hash'],lookup['ctrl_hash'])
        np.testing.assert_array_equal(log[:,:49],prior[:,:49])
        active,z,*_=d.rollout(env,start,mission,surface,ref,d.config(0,1))
        self.assertGreater(active['balanced_ticks'],0)
        self.assertLess(active['peak_wrench_change'],1.e-7)
        self.assertLess(active['peak_violation'],1.e-7)
        self.assertGreater(active['rho_saved_s'],0.)
        pre,w,*_=d.rollout(env,start,mission,surface,ref,d.config(7,0))
        self.assertGreater(pre['probe_internal_ticks'],0)
        self.assertEqual(pre['before_packet'],motion['before_packet'])
        self.assertEqual(active['before_decision'],motion['before_decision'])
        self.assertGreaterEqual(pre['first_probe'],pre['event'])
        self.assertLess(pre['first_probe'],pre['decision']-1)
        self.assertLessEqual(pre['stimulated_ticks'],3)
        self.assertLessEqual(pre['probe_internal_ticks'],3)
        self.assertNotEqual(active['ctrl_hash'],motion['ctrl_hash'])
        self.assertTrue(all(q['no_substep_access']for q in (motion,active,pre)))

    def test_full_tree(self):
        i=16320;start=d.w2.sim.inputs(i)
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as path:
            root=Path(path);out=root/m.panel(i)/'field-0';out.mkdir(parents=True)
            branch=m.tree(out,start,i,0)
            json.dumps(branch,allow_nan=False)
            rows,(x,y,v,u,legal,r)=m.block_reader(root,i,0,branch)
            self.assertEqual(len(rows),18);self.assertTrue(legal.all())
            self.assertTrue(all(s['observer']==2 for s in rows))
            self.assertTrue((v[:,1::2,7]<=v[:,::2,7]+.16).all())
            self.assertTrue(all(s['first_difference']<0 or s['first_difference']>=s['decision']
                                for s in rows if s['assigned_post']))

    def test_online(self):
        i=16320;s=d.w2.sim.inputs(i);models=synthetic()
        cases=['origin','internal','fixed','rule_screen','rule_return','rule_1_screen','rule_1_return',
               'rule_2_screen','rule_2_return','multi','multi_screen','multi_return','multi_p2_screen',
               'multi_p2_return','knn','masked','direct']
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as td:
            q=m.online(Path(td),i,0,s,models,True,subset=cases)
            json.dumps(q,allow_nan=False)
            self.assertEqual(q['physical'],len(cases)+2)
            self.assertEqual(len({r['before_packet']for r in q['rows'][:-2]}),1)
            self.assertEqual([r['observer']for r in q['rows'][-2:]],[0,1])
            self.assertTrue(all(r['winner_parity']for r in q['rows']))

    def test_deadline(self):
        i=16320;s=d.w2.sim.inputs(i);models=synthetic()
        mission,worlds,ref=d.scene(i);env=d.w2.sim.environment(d.ONLINE)
        arm=m.variants(True)['multi_return'];param=m.policy.parameters(models,arm)
        param[7]=1.e-12
        a,*values=d.rollout(env,s,mission,worlds[0],ref,param,library=d.ONLINE)
        m.policy.verify_actor(a,values[-2],models,arm)
        self.assertTrue(a['probe_miss'] and a['post_miss'])
        self.assertEqual((a['pre'],a['selected']),(0,0))

    def test_fitted_export(self):
        # Synthetic outcomes can exercise the positive gate without touching any mission split.
        from . import b4_learn as learn
        t=fixture(16,1900);t['U'][t['U']<.2]=0.
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as td:
            p=Path(td)
            result=learn.train(p,t,2,71,device='cpu',steps=2,updates=3)
            with np.load(p/'actor.npz')as z:w={k:z[k]for k in z.files}
            models=m.policy.make_table(t,[w])
            i=16320;s=d.w2.sim.inputs(i)
            sub=p/'online';sub.mkdir()
            a=m.online(sub,i,0,s,models,True,subset=['origin','multi_screen','multi_return','direct','masked','knn'],anchors=False)
            self.assertEqual(a['physical'],6)
            self.assertTrue(all(q['winner_parity']for q in a['rows']))
            self.assertEqual(result['possible_outcomes'],16*4*3*6)
