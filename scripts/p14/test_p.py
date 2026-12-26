from . import p, o_sim
from .common import read,sha
import numpy as np
import unittest
class Table(unittest.TestCase):
    def test_design(self):
        rows,_=p.load()
        self.assertEqual(len(rows),41)
        self.assertEqual(sum(x['positions']for x in rows.values()),2960)
        self.assertEqual(len(rows[p.END]['needs']),40)
        p.await_inputs(p.binding())
        self.assertEqual(len(set(p.design(i)['conditions'][3]for i in p.PARENTS)),40)
        for g in range(5):
            subs=[p.design(i)for i in p.PARENTS if p.design(i)['fold']==g]
            self.assertEqual(len(set((r['route'],r['length'],r['parent']%2)for r in subs)),8)
    def test_mask(self):
        rng=np.random.default_rng(64)
        z=rng.normal(size=(115,128));e=rng.normal(size=z.shape)
        x=p.observe(z,e,100,104,1)
        self.assertEqual(x.shape,(8,52))
        z[103:]=0.;e[104:]=0.;z[:,:37]=10
        e[:,12:64]=0.
        y=p.observe(z,e,100,104,1)
        np.testing.assert_array_equal(x,y)
    def test_upper_bound(self):
        a=np.ones((5,4,3,6))
        self.assertEqual(p.oracle(a)[2].max(),0)
        for i in range(4):a[:,i,:,i]=2
        self.assertAlmostEqual(p.oracle(a)[2].mean(),.75)
        self.assertFalse(p.summary([dict(spec={'parent':1},rows=[],physical=0)])['permission'])
    def test_same_prefix(self):
        source=o_sim.inputs(16320)
        obs=o_sim.observer('history_2601')
        env=o_sim.environment()
        kw=dict(env=env,start=source,parent=16320,n=1900,obs=obs,route=0,terrain='slick',
                map_params=p.design(p.BEGIN)['conditions'][1],length=.135)
        a,z,e,ref=o_sim.run(**kw)
        td=a['decision']
        self.assertGreater(td,0)
        b,v,w,_=o_sim.run(**kw,post=2)
        self.assertTrue(p.same(z,v,td))
        self.assertTrue(np.array_equal(p.observe(z,e,a['event'],td,a['watch']),p.observe(v,w,b['event'],td,b['watch'])))
        self.assertEqual(len(p.milestones(a,z,e,ref)),24)
        self.assertEqual(len(p.loss(a)),2)
