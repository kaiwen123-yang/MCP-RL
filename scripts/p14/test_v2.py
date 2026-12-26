import numpy as np,unittest,json
from tempfile import TemporaryDirectory
from . import v2
from pathlib import Path
class MovingBoundary(unittest.TestCase):
    def test_protocol(self):
        v2.await_inputs(v2.binding());rows,_=v2.load()
        self.assertEqual((len(rows),sum(a['positions']for a in rows.values())),(49,720))
    def test_replay(self):
        with TemporaryDirectory(dir=v2.W) as d:
            v=v2.trial(Path(d),16200)
            rows=v['arms']
            self.assertEqual(v['physical'],15)
            self.assertTrue(all(a['model_valid'] for a in rows))
            self.assertTrue(all(a['command_complete'] for a in rows if a['forced']))
            self.assertEqual(sum(a['identity']for a in rows),7)
            self.assertGreater(max(a['reference_adjustment'] for a in rows if a['mode']==2),0.)
            z=v2.assess([a for a in rows if a['field']>=2 and a['mode']!=3])
            self.assertEqual(z['comparisons']['coupled_closed']['n'],2)
            json.dumps(v,allow_nan=False);json.dumps(z,allow_nan=False)
    def test_gaps(self):
        a=np.array([0.,1.,0.,2.,3.,0.]);b=np.array([15.,2.,18.,4.,7.,10.])
        self.assertEqual(v2.statistics(a,b,6),dict(zero=3,flips=4,discord=1,n=6))
    def test_summary(self):
        sample=[]
        for i in v2.j2.IDS:
            for h,k,o in v2.conditions(i):
                sample.append(dict(parent=i,field=h,mode=k,forced=o,speed=.9,route=0,variant=v2.MODES[k],terrain=str(h),
                  identity=k in (0,3)or h<2,scene=str(h),model_valid=True,success=True,qualified=True,full_window=True,
                  command_complete=True,contact_in_window=True,window_n=60,zero=0,discord=0,flips=0,delta_zero=0,
                  delta_discord=0,delta_flips=0,coupling_mismatch=0.,stop='',rmse=.1,slip_m=0.,work_J=1.,
                  projection_Nms=0.,max_yield_m=0.,reached_bottom=False,unverified_lifts=0,lift_requests=1))
        m=v2.summarize(sample)
        self.assertEqual(m['additional47']['comparisons']['lag_closed']['n'],94)
        self.assertTrue(m['model_check'])
        json.dumps(m,allow_nan=False)
