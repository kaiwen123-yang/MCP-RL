"""Deterministic numerical tests. No leases, CUDA use, file writes, or simulator calls."""
import json
import unittest
import numpy as np

from p04 import e12_train as tr, e12_eval as ev, e12_score as sc, e12_compare as comp


class Channels(unittest.TestCase):
    def test_ablation(self):
        class LikeTensor(np.ndarray):
            def new_zeros(self,shape):
                return np.zeros(shape)
        current = np.full((4,3),4.)
        previous = np.full((4,3),2.)
        last = np.ones((4,12)).view(LikeTensor)
        for arm in tr.ARMS:
            g,h = tr.channels(arm,current,previous,last)
            self.assertTrue(np.all(g==(3. if arm.endswith('avg') else 4.)))
            self.assertTrue(np.all(h==int(arm.startswith('keep'))))
        self.assertTrue(np.all(last==1.) and np.all(current==4.) and np.all(previous==2.))

    def test_matrix(self):
        orig = ev.schedule('now')
        selected = orig['restart']>=0
        self.assertEqual(selected.sum(),320)
        for p in ('lag30','straight'):
            x = ev.schedule(p)
            for k in x:
                if k!='omega':
                    np.testing.assert_array_equal(x[k],orig[k])
            np.testing.assert_array_equal(x['omega'][:,~selected],orig['omega'][:,~selected])
            for j in np.flatnonzero(selected):
                b = x['restart'][j]
                u,v = x['omega'][:,j],orig['omega'][:,j]
                np.testing.assert_array_equal(u[:b],v[:b])
                if p=='straight':
                    self.assertFalse(u[b:].any())
                else:
                    self.assertEqual(np.count_nonzero(u[b:]),145)
                    np.testing.assert_array_equal(u[b+30:b+175],v[b:b+145])

    def test_support(self):
        for n in (0,1,20,21,100):
            f = np.zeros((500,4))
            f[:n,[0,3]] = 100
            f[110:110+n,[1,2]] = 100
            f[220:220+n,[0,3]] = 100
            self.assertEqual(sc.exchanges(f)[0],2 if n>=21 else 0)
        self.assertEqual(sc.exchanges(np.ones((500,4))*40),(0,-1,-1))
        self.assertEqual(sc.exchanges(np.tile([100,0,0,100],(500,1))),(0,-1,-1))


class Gate(unittest.TestCase):
    def setUp(self):
        self.orig = {k:np.zeros(320,bool) if k in comp.BINARY else np.ones(320)
                     for k in comp.FIELDS}
        self.orig.update(draw=np.arange(320)%32,full=np.ones(320,bool),
                         world=np.arange(64,384),stop=np.full(320,180),restart=np.full(320,230),
                         group=np.arange(320)//32)

    def contrast(self,**changes):
        other = {k:v.copy() for k,v in self.orig.items()}
        for k,v in changes.items():
            if k in comp.BINARY:
                other[k][:v] = True
            elif k=='full':
                other[k][v:] = False
            else:
                other[k] += v
        result = comp.pair(self.orig,other)
        json.dumps(result,allow_nan=False)
        return result

    def test_zero_or_frequency_only(self):
        for changes in ({},{'ctrl_share':-.8,'force_share':-.6}):
            c = self.contrast(**changes)
            self.assertFalse(comp.gate(c,c)['qualifies'])

    def test_unpaired_missing(self):
        c = self.contrast(post_position_m=.05,ctrl_share=-.25,force_share=-.15,full=159)
        self.assertFalse(comp.gate(c,c)['qualifies'])
        self.assertEqual(c['post_position_m']['missing'],161)
        c = self.contrast(post_position_m=.05,full=0)
        self.assertIsNone(c['post_position_m']['value'])

    def test_cost_dependence(self):
        c = self.contrast(post_position_m=.03,post_J_m=-.3)
        self.assertFalse(comp.gate(c,c)['qualifies'])
        c = self.contrast(post_position_m=.03,post_J_m=-.3,post_work_J=-.12)
        self.assertTrue(comp.gate(c,c)['qualifies'])

    def test_recurring_effect(self):
        primary = self.contrast(post_position_m=.02,ctrl_share=-.10,force_share=-.10)
        secondary = self.contrast(post_position_m=.01,ctrl_share=-.05,force_share=-.05)
        self.assertTrue(comp.gate(primary,secondary)['qualifies'])
        secondary = self.contrast(post_position_m=-.01,ctrl_share=-.05,force_share=-.05)
        self.assertFalse(comp.gate(primary,secondary)['qualifies'])

    def test_fall_threshold(self):
        primary = self.contrast(fall=80)
        self.assertTrue(comp.gate(primary,self.contrast(fall=40))['qualifies'])
        self.assertFalse(comp.gate(primary,self.contrast(fall=39))['qualifies'])

    def test_support_and_motion(self):
        primary = self.contrast(switch_complete=8,post_position_m=.01)
        secondary = self.contrast(switch_complete=8,post_position_m=.005)
        self.assertTrue(comp.gate(primary,secondary)['qualifies'])

    def test_interaction(self):
        rows = {a:{k:v.copy() for k,v in self.orig.items()} for a in tr.ARMS}
        rows['drop_avg']['post_position_m'] += .2
        r = comp.factorial(rows)
        self.assertAlmostEqual(r['post_position_m']['interaction']['mean'],.2)
        self.assertAlmostEqual(r['post_position_m']['drop']['mean'],.1)
        self.assertAlmostEqual(r['post_position_m']['average']['mean'],.1)
        json.dumps(r,allow_nan=False)

    def test_seed_summary(self):
        from p04 import e12_seeds as aggregate
        rows = []
        for idx in range(3):
            cells = {a:{k:v.copy() for k,v in self.orig.items()} for a in tr.ARMS}
            cells['drop_avg']['post_position_m'] += .1*(idx+1)
            cells['drop_avg']['post_J_m'][90:] = np.nan
            panel = dict(factorial=comp.factorial(cells),
                         edges={a+'__'+b:comp.pair(cells[a],cells[b]) for a,b in comp.EDGES},
                         counts={a:{'n':320} for a in comp.ARMS})
            rows.append({'panels':{p:panel for p in comp.PANELS}})
        summary = aggregate.summarize(rows)
        self.assertTrue(summary['now']['factorial']['post_position_m']['interaction']['same_nonzero_all'])
        self.assertEqual(summary['now']['factorial']['post_J_m']['drop']['missing'],3)
        self.assertEqual(summary['now']['edges']['keep_avg__drop_avg']['post_J_m']['n'],0)
        self.assertTrue(aggregate.describe([None,-.1,-.2])['later_pair_same_nonzero'])
        self.assertNotIn('median',aggregate.describe([None,-.1,-.2]))
        json.dumps(summary,allow_nan=False)


if __name__=='__main__':
    unittest.main()
