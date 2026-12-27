from itertools import combinations
from math import comb
from unittest import TestCase
import numpy as np
from .branch_value import labels, latent, separate, subset_opportunity, ordering


class TestBranchValue(TestCase):
    def test_order_invariant(self):
        self.assertEqual(labels([[5],[2],[5],[2]]),[0,1,0,1])
        self.assertEqual(labels([[2],[5],[2],[5]]),[0,1,0,1])

    def test_mechanics_only(self):
        u=np.array([[[1],[0]],[[0],[1]]])
        v=np.ones_like(u)
        out=separate([0,0],[0,1],[0,1],u,v)
        self.assertEqual(out['partition'][0],0.)
        self.assertEqual(out['interaction'][0],-.5)
        self.assertEqual(out['payoff'][0],0.)
        self.assertEqual(out['prior_difference'][0],.5)

    def test_information_only(self):
        u=np.array([[[1],[0]],[[0],[1]]],float)
        out=separate([0,0],[0,0],[0,1],u,u)
        self.assertEqual(out['partition'][0],.5)
        self.assertEqual(out['interaction'][0],.5)
        self.assertEqual(out['payoff'][0],0.)
        with self.assertRaises(ValueError):latent([1],u)

    def test_subset(self):
        x=np.array([0,0,.2,.5,.7,.9])
        for mask in [np.array([i<j for i in range(6)])for j in range(7)]:
            for k in range(1,7):
                n,p,e=subset_opportunity(x,mask,k)
                best=[max(x[i]*mask[i]for i in group)for group in combinations(range(6),k)]
                self.assertEqual(len(best),comb(6,k))
                self.assertAlmostEqual(p,sum(v>0 for v in best)/len(best))
                self.assertAlmostEqual(e,np.mean(best))
                self.assertEqual(n,np.sum(mask&(x>0)))

    def test_ordering(self):
        v=[.2,0.,0.,0.,0.]
        score=[.3,.2,.5,.3,0.]
        self.assertEqual(ordering(v,score,[1,1,1,1,0]),[1,1,1])
        self.assertEqual(ordering(v,score,[0,1,1,1,0]),[0,0,0])
