from . import feedback_margin as m
import numpy as np,unittest,math


class GradedFeedback(unittest.TestCase):
    def test_sharp(self):
        # A two-choice distribution attaining the extremal total variation.
        for delta in [0.,.03,.5,1.,4.]:
            scores=np.array([0.,-.5*delta*m.PEN,0.,0.,0.,0.])
            cost=np.array([delta,0.,0.,0.,0.,0.])
            q=m.margin(scores,cost,[0,1])
            self.assertAlmostEqual(q['rule_tv'],q['any_score_tv_bound'],places=11)

    def test_sufficient_and_exact(self):
        rng=np.random.default_rng(73)
        for _ in range(1000):
            s=rng.normal(size=6)*.03;cost=rng.random(6)
            ids=np.arange(6)[rng.random(6)>.4].tolist()or [1]
            r=m.margin(s,cost,ids)
            self.assertEqual(r['screen'],max(ids,key=lambda i:s[i]))
            self.assertEqual(r['feedback'],max(ids,key=lambda i:s[i]-m.PEN*cost[i]))
            if r['spread_lock']or r['exact_lock']or r['one_choice']:self.assertFalse(r['changed'])
            self.assertLessEqual(r['rule_tv'],r['any_score_tv_bound']+1.e-11)
        self.assertFalse(m.margin(np.zeros(6),np.ones(6),[0,5])['changed'])
        self.assertTrue(m.margin(np.zeros(6),np.arange(5,-1,-1),[0,5])['changed'])

    def test_scale_and_comparison(self):
        a=np.zeros(320);v=a[200:248].reshape(6,8)
        v[:2,6]=1.;v[0,7]=.03
        a[256:262]=[.025,0.,0.,0.,0.,0.]
        self.assertFalse(m.learned_margin(a,False)['changed'])
        self.assertTrue(m.learned_margin(a,True)['changed'])
        common=dict(input_sha='fixture',consumed=5,probe_miss=False,post_miss=False,
              policy_time_ok=True,qualified=True,utility=.71,actor_trace=0)
        first=dict(common,feedback=2,variant='joint_return',selected=1)
        ref=dict(common,feedback=1,variant='joint_screen',selected=0)
        q=m.comparison(first,ref,[a],True,lambda r:np.ones((4,12))*r['selected'])
        self.assertTrue(q['changed']and q['issued']and q['network'])
        q=m.comparison(dict(first,post_miss=True),ref,[a],True,lambda r:np.ones((4,12)))
        self.assertFalse('spread'in q)
        with self.assertRaises(ValueError):m.comparison(dict(first,selected=0),ref,[a],True,lambda r:np.ones((4,12)))

    def test_before_eligibility(self):
        with self.assertRaises(ValueError):m.margin(np.zeros(6),np.ones(6),[])
        z=m.margin(np.zeros(6),np.ones(6),[0])
        self.assertTrue(z['one_choice'])
        self.assertEqual(z['rule_tv'],0.)
        self.assertIsNone(z['remaining_margin'])
