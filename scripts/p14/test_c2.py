from . import c2
from .common import *
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
class Recovery(unittest.TestCase):
    def test_design(self):
        c2.await_inputs(c2.binding())
        rows,_=c2.load()
        self.assertEqual((len(rows),sum(a['positions']for a in rows.values())),(49,1392))
    def test_sentinel(self):
        with TemporaryDirectory(dir=c2.W)as d:
            result=c2.physical(Path(d),16200,True)
            self.assertEqual(len(result['arms']),8)
            self.assertEqual(result['physical'],8)
            self.assertFalse(c2.report([result])['admitted'])
            json.dumps(c2.report([result]),allow_nan=False)
    def test_guard(self):
        sample=[]
        for i in c2.j2.IDS:
            rows=[]
            for h in range(4):
                for m in range(8):
                    a=dict(field=h,slot=True,parent=i,swing_tick=12,qualified=bool(m in (3,6) and h==2),success=True,
                      speed=.9,route=0,terrain=str(h),stop='',unverified_lifts=int(m==3),lift_requests=2,rmse=0,
                      work_J=0,slip_m=0,max_yield_m=0,projection_Nms=0)
                    rows.append(c2.annotate(a,m))
            sample.append(dict(arms=rows))
        self.assertEqual(c2.report(sample)['admitted'],[6])
