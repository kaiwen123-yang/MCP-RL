from . import z,o_sim as sim,p,p3
from .common import *
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest, numpy as np

def model(d,m):
    rng=np.random.default_rng(7812)
    return {k:rng.normal(0,.04,s).astype('f4') if k!='scale' else np.ones(s,'f4') for k,s in
            dict(center=(5,1,d),scale=(5,1,d),W=(5,d,32),b=(5,1,32),V=(5,32,m),c=(5,1,m)).items()}
def actor():
    return z.export_one(['case'],model(104,3),model(218,6),'case')

class Receding(unittest.TestCase):
    def test_layout(self):
        z.await_inputs(z.binding())
        rows,_=z.load()
        self.assertEqual(len(rows),50)
        self.assertEqual(len(set(a[0]for a in z.options([0,0]))),16)
        self.assertEqual(sum(v['positions']for v in rows.values()),1584)
        self.assertEqual(len(set(z.design(i)['params'][3] for i in z.PARENTS)),24)
        self.assertEqual(len(actor()),56545)
    def test_actor_feature_parity(self):
        env=sim.environment(z.LIB);obs=sim.observer('history_2601');q0=sim.inputs(16320)
        for masked in [0,1]:
            w=z.arrange(actor(),-1,-1,2,masked,1.e6)
            r,x,e,_=sim.run(env,q0,16320,.9,n=1860,obs=obs,terrain='grip16',
                    map_params=[.16,1.e4,0.,0.],policy=w)
            diff=z.verify_scores(r,x,e,w)
            self.assertLess(diff,.002)
            j=r['decision'];self.assertGreater(j,0)
            self.assertNotEqual(float(e[j,150:198].sum()),0)
            self.assertEqual(e[j,129],np.argmax(e[j,139:145]))
    def test_speculative_control_never_actuates(self):
        weights=sim.observer('history_2601');q0=sim.inputs(16320)
        env=sim.environment(z.LIB);old=sim.environment(p3.LIB)
        args=dict(start=q0,parent=16320,speed=.9,n=1850,obs=weights,terrain='slick')
        h=z.arrange(None,1,2,2,budget=1.e6,threshold=1.e4)
        a,m,e,_=sim.run(env,**args,policy=h)
        b,u,d,_=sim.run(old,**args,pre=1,post=2)
        np.testing.assert_array_equal(m[:,:49],u[:,:49])
        self.assertEqual(a['ctrl_hash'],b['ctrl_hash'])
        v,x,q,_=sim.run(env,**args,policy=z.arrange(None,1,4,2,budget=0.))
        w,y,_,_=sim.run(old,**args)
        self.assertEqual(v['ctrl_hash'],w['ctrl_hash'])
        self.assertEqual(v['consumed'],-1)
        self.assertTrue(q[-1,131] and q[-1,132])
    def test_outer(self):
        from . import m_run
        i=16424
        with TemporaryDirectory(dir=z.W)as path:
            root=Path(path);directory=root/z.entry(i);directory.mkdir()
            heads=root/z.CHECK;heads.mkdir()
            a=actor()
            np.savez(heads/'heads.npz',**{n:a for n in ['ips','constant_dr','direct_dr','first_dr','multi_dr','old_dr']})
            np.savez(directory/'integration.npz',q0=sim.inputs(16320)[0],state=sim.inputs(16320)[1])
            def local(k):
                if k==z.CHECK:return dict(ready=True,sha256=sha(heads/'heads.npz'),fixed=[0,0])
                return dict(entered=True,state=sha(directory/'integration.npz'))
            def mock(*args,**kw):
                L=np.zeros((100,128));E=np.zeros((100,256));ref=np.zeros((100,3))
                E[:,128]=max(0,kw['policy'][1]);L[:,116]=30
                d=dict(event=40,watch=0,decision=44,consumed=44 if kw.get('cut',12)>4 else -1,
                  patch_tick=39,stop=None,success=True,loaded_success=True,rmse=.05,slip_m=.03,work_J=2.,
                  max_yield_m=0.,attainment=1.,target_m=3.,parent=i,projection_Nms=.1)
                return d,L,E,ref
            with patch.object(z,'W',root),patch.object(z,'local',side_effect=local),patch.object(sim,'run',side_effect=mock),patch.object(z,'verify_scores',return_value=0.),patch.object(sim,'save'):
                val=z.trial(root,i)
                data=z.compare([val])
                self.assertEqual(data['physical'],65)
                self.assertEqual(data['scored'],64)
                self.assertEqual(len(data['methods']),16)
                json.dumps(data,allow_nan=False)
