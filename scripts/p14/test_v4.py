from . import v4
import unittest,json
class Factor(unittest.TestCase):
    def test_registration(self):
        v4.await_inputs(v4.binding())
        rows,_=v4.load()
        self.assertEqual((len(rows),sum(r['positions']for r in rows.values())),(25,912))
        self.assertEqual(len(v4.WET),6)
    def test_switches(self):
        prior,sim=v4.setup(16480)
        for name in ('base','Y5','both'):
            a,*_=sim('mild',name,0)
            self.assertEqual(a['ctrl_hash'],prior['mild',name]['ctrl_hash'])
        r,*_=sim('mild','guard',2)
        self.assertEqual(r['sense'],3);self.assertLess(r['rate_error'],1e-5)
        json.dumps(r,allow_nan=False)
    def test_interaction(self):
        rows=[]
        for i in v4.x2.TEST:
            data=[]
            for name in v4.MODES:
                for m in (0,2):
                    for f in v4.WORLDS:
                        p=f in v4.WET
                        data.append(dict(scene=f,stage='primary'if i<16480 else 'wide',parent=i,model=m,variant=name,
                            qualified=bool(name=='both'and m==2 and p),success=True,saw=True,stop='',rate_error=0.,
                            speed=.9,route=0,terrain=f,rmse=0.,slip_m=0.,work_J=0.,projection_Nms=0.,max_yield_m=0.,ctrl_hash='test',
                            cohort='yielding'if p else 'dry',unverified_lifts=0,lift_requests=1,utility=0.))
            rows.append(dict(parent=i,arms=data,replicas=[1,2]))
        t=v4.summarize(rows)
        self.assertEqual(t['primary_all']['interaction']['change']['mean'],.5)
        self.assertEqual(t['wide_yielding']['interaction']['coupled']['mean'],1.)
        json.dumps(t,allow_nan=False)
