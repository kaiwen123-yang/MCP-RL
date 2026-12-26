from . import z2,z,p
import numpy as np,json,unittest
class ZContinuations(unittest.TestCase):
    def test_count(self):
        z2.await_inputs(z2.binding())
        rows,_=z2.load()
        self.assertEqual(len(rows),25)
        self.assertEqual(sum(t['positions']for t in rows.values()),1028)
        self.assertEqual(sum(z2.CFG['reuse']),724)
    def test_replay(self):
        known,arms,run,replica=z2.replay(16441)
        common=[]
        for h,a in [(1,1),(2,0)]:
            b=next(i for i in range(6)if(h,a,i) not in known)
            v,tr,obs,_=run(h,a,b);d=v['decision']
            self.assertEqual(p.hash_rows(tr[:d,:49]),arms[h,'fresh'+str(a)]['decision_prefix'])
            self.assertEqual(v['ctrl_hash'],p.hash_rows(tr[:,37:49]))
            common.append(p.observe(tr,obs,v['event'],d,v['watch']))
        np.testing.assert_array_equal(common[0][:4],common[1][:4])
    def test_conservative(self):
        rows=[]
        for t in [0,16,18,None]:
            rows.append(dict(screen=False,feedback=False,multi=False,potential=int(t is not None),
                             earliest_screen=t,earliest_return=t,earliest_multi=t))
        result=z2.opportunity(rows)
        self.assertEqual(result['screen'],dict(strict=0,salvageable=3,early=2,later=1,failed_all_posts=1))
        json.dumps(result,allow_nan=False)
