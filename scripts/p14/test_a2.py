from . import a2
from .common import *
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest,numpy as np
class Probe(unittest.TestCase):
    def test_graph(self):
        a2.await_inputs(a2.binding())
        rows,_=a2.load()
        self.assertEqual((len(rows),sum(t['positions']for t in rows.values())),(65,1536))
        self.assertNotIn(1,a2.MODES)
    def test_expiry_and_instrument(self):
        run=a2.make(16423)
        for mode in (0,2):
            r,z,e,_,old=run(1,mode)
            self.assertTrue(old)
            self.assertEqual(r['consumed'],-1)
            self.assertEqual(e.shape[1],192)
            self.assertGreater(np.max(abs(e[:,128:136])),0.)
    def test_feasible_segment(self):
        with TemporaryDirectory(dir=a2.W)as t:
            rows=a2.trial(Path(t),16441,True)
            self.assertEqual(len(rows),6)
            self.assertEqual([r['replicated']for r in rows],[True,True,False,False,False,False])
            self.assertEqual(rows[0]['stimulus_N'],0.)
            for row in rows:
                self.assertLessEqual(row['scale_actual'],row['scale_before_servo']+1.e-8)
                self.assertLessEqual(row['scale_before_servo'],1.)
            json.dumps(rows,allow_nan=False)
    def test_gate(self):
        groups=[]
        for i in a2.IDS:
            arms=[dict(parent=i,field=h,variant=m,available_N=3. if m==3 else 0.,delta_v_decision=.001,
                 qualified=True,success=True,nonzero_ticks=3,any_command_change=True,consumed=30)for h in range(4)for m in a2.MODES]
            groups.append(dict(arms=arms,replicas=8))
        g=a2.report(groups)
        self.assertEqual(g['eligible'],[3])
        self.assertEqual(g['replicas'],512)
        json.dumps(g,allow_nan=False)
