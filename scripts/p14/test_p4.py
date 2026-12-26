from . import p4,p,decision_bound
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np,json,unittest
class Menu(unittest.TestCase):
    def test_general_menu_and_last_entry(self):
        for ab in [(3,6),(3,10),(2,4)]:
            for pair in np.ndindex(*ab):
                tbl=np.zeros((2,4,*ab))
                tbl[:,:,pair[0],pair[1]]=1.
                summary=decision_bound.decompose(tbl)
                self.assertEqual(tuple(summary['best_fixed_pair']),pair)
                self.assertEqual(summary['fixed'],1.)
                self.assertEqual(summary['net_packet']['mean'],0.)
        for invalid in (np.ones((1,2,3)),np.zeros((2,3,1,0)),np.full((5,2,3,3),np.nan)):
            with self.assertRaises(ValueError):decision_bound.decompose(invalid)
    def test_protocol(self):
        p4.await_inputs(p4.binding())
        rows,_=p4.load()
        self.assertEqual((len(rows),sum(a['positions']for a in rows.values())),(41,1960))
        self.assertEqual(max(p4.ACTIONS),9)
        self.assertTrue(all(p4.old(i)[0]['eligible']for i in p.PARENTS))
    def test_loop(self):
        with TemporaryDirectory(dir=p.W)as work:
            x=p4.physical(Path(work),16384,True)
            self.assertTrue(x['replica']['identity'] and x['paired'])
            self.assertEqual(x['rows'][0]['post'],6)
            self.assertGreater(x['rows'][0]['active_ticks'],0)
            json.dumps(x,allow_nan=False)
    def test_extension(self):
        source,bank,args=p4.prepare(16384)
        result,z,e,r=p4.evaluate(args,source,1,1,8)
        h=p.observe(z,e,result['event'],result['decision'],result['watch'])
        np.testing.assert_array_equal(h,bank['features'][1,1,0])
        self.assertTrue(np.all(e[:result['decision'],61]==0))
        self.assertEqual(e[result['decision'],61],5)
        v=np.zeros((40,4,3,10))
        v[:,0,0,1]=1;v[:,1,0,8]=1
        d=p4.bounds(v)
        self.assertAlmostEqual(d['net_packet']['mean'],.25)
        self.assertEqual(d['all_failed'],80)
