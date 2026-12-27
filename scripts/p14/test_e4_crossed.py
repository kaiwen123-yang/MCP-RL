from . import e4_crossed as m
import unittest,itertools,numpy as np


class Crossed(unittest.TestCase):
    def test_joint_draw(self):
        x=np.array([[1.,2.,4.],[2.,8.,5.]])
        y=[]
        for s in itertools.product(range(2),repeat=2):
            for p in itertools.product(range(3),repeat=3):
                y.append(x[np.ix_(s,p)].mean())
        h=m.joined(x,1000)
        self.assertAlmostEqual(h['crossed_se_exact'],np.std(y))
        self.assertAlmostEqual(h['mean'],np.mean(y))

    def test_identical(self):
        x=np.array([[1.,3.,-.1]]*3)
        a=m.joined(x,5000)
        self.assertAlmostEqual(a['share_seed_se'],0.)
        self.assertAlmostEqual(a['share_parent_se'],a['crossed_se_exact'])
        self.assertAlmostEqual(a['share_interaction_se'],0.)
        q=m.joined(x.T,5000)
        self.assertAlmostEqual(q['parent_low'],q['parent_high'])
        self.assertGreater(q['crossed_high'],q['crossed_low'])
        with self.assertRaises(ValueError):m.joined(x[:1])
        x[0,0]=np.nan
        with self.assertRaises(ValueError):m.joined(x)
