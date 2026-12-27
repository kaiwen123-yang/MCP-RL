from . import c6 as m,c6_choice as c
from .test_z5 import panel as fixture
from pathlib import Path
from unittest.mock import patch
import numpy as np,unittest,tempfile,json,ctypes as ct


class Clock(unittest.TestCase):
    def test_design(self):
        a,_=m.load()
        m.await_inputs(m.binding())
        self.assertEqual(len(a),99)
        self.assertEqual(sum(t['positions']for t in a.values()),9120)
        self.assertEqual(len({tuple(c.mission(i)[0][k]for k in ('speed','route','layout'))for i in c.NEW}),32)
        stages={k:dict(stage='new')for k in a};stages[m.PACK]['stage']='done'
        with patch.object(m.s,'get',return_value=dict(enabled=False)):m.before_admission(a,stages)
        self.assertEqual(sum(t['stage']=='not_selected'for t in stages.values()),64)
        self.assertTrue(all(stages[m.job(i)]['stage']=='new'for i in m.NEW))

    def test_nesting(self):
        fn=ct.CDLL(str(c.LIB)).c6_check
        fn.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p];fn.restype=None
        rng=np.random.default_rng(19)
        for _ in range(600):
            x=rng.uniform(0,.44,(6,8))
            x[:,5]-=.20
            now=(x[:,0]<=.22)&(x[:,1]<=.25)&(x[:,2]>=.1)
            reserve=(x[:,3]<=.22)&(x[:,4]<=.25)
            x[:,6]=(now|(reserve&(np.arange(6)>=4)))&(x[:,5]>=-.005)
            U=rng.uniform(size=6)
            ceiling=[]
            for level in [0,1,2]:
                y=np.empty_like(x);fn(level,x.ctypes.data,y.ctypes.data)
                np.testing.assert_allclose(y,c.revise(x,level),atol=1.e-12,rtol=0.)
                np.testing.assert_array_equal(y[:,:6],x[:,:6])
                ceiling.append(max(U[list(c.effective(y))]))
            self.assertTrue(ceiling[0]<=ceiling[1]<=ceiling[2])

    def test_wrong_clock(self):
        x=np.zeros((6,8));x[:,0]=.98;x[:,3]=.102;x[:,5]=.07;x[4:,6]=1
        x[:4,7]=1.34;x[4:,7]=.72
        self.assertEqual(c.effective(x),(4,5))
        self.assertEqual(c.effective(c.revise(x,1)),(0,4,5))
        self.assertEqual(c.effective(c.revise(x,2)),tuple(range(6)))
        x[:4,5]=-.01
        self.assertEqual(c.effective(c.revise(x,2)),(0,4,5))
        x[:,3]=.23;x[:,6]=0.
        self.assertEqual(c.effective(c.revise(x,2)),(0,))

    def test_rule_programs(self):
        self.actual(False)

    def test_learned_interface(self):
        self.actual(True)

    def actual(self,learned):
        i=16320
        start=c.drive.w2.sim.inputs(i)
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as area:
            models=fixture()if learned else {}
            out=c.matrix(Path(area),i,0,start,models,learned)
            self.assertEqual(out['physical'],len(c.configs(learned)))
            self.assertEqual(len(out['comparisons']),len(list(c.comparators(learned))))
            self.assertTrue(all(v['winner_parity']for v in out['rows']))
            json.dumps(out,allow_nan=False)
            prior=c.drive.ONLINE
            env=c.drive.w2.sim.environment(prior)
            for label in ['origin','multi_old_screen'if learned else'natural_old_screen']:
                args=c.policy.parameters(models,c.configs(learned)[label][:5])
                d,worlds,r=c.mission(i)
                a,*v=c.drive.rollout(env,start,d,worlds[0],r,args,library=prior)
                c.policy.verify_actor(a,v[-2],models,c.configs(learned)[label][:5])
                other=next(r for r in out['rows']if r['key']==label)
                if not any(t['probe_miss'] or t['post_miss']for t in (a,other)):
                    self.assertEqual(other['ctrl_hash'],a['ctrl_hash'])
