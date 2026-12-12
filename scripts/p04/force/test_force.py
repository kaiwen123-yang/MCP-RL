"""NumPy-only local checks. No robot simulation or weights are created."""
import unittest
from force_data import *
from force_score import point_metrics,timing,event_summary,score_branch,ref_prediction
class ForceTests(unittest.TestCase):
    def test_prefix(self):
        rng=np.random.default_rng(7651)
        q,v,u,g=[rng.normal(size=(180,d))for d in (12,12,12,3)]
        x,p,d=sensor_history(q,v,u,g)
        k=100
        self.assertTrue(np.allclose(x[k-1,24:36],u[k-2]))
        self.assertTrue(np.allclose(d[k],p[k-8:k+1].mean(0)))
        for z in (q,v,g):z[k:]+=2.
        u[k-1:]+=2.
        a,b,c=sensor_history(q,v,u,g)
        self.assertTrue(np.array_equal(x[:k],a[:k]))
        self.assertTrue(np.array_equal(p[:k+1],b[:k+1]))
        self.assertTrue(np.array_equal(d[:k+1],c[:k+1]))
    def test_40ms_native(self):
        force=np.full((600,4),20.)
        force[9,0]=2.
        f=sustained(force,15.,60)
        self.assertEqual(f[21,0],0)
        self.assertEqual(f[22,0],1)
        self.assertEqual(f[21,1],1)
        self.assertEqual(first_run(np.ones(201,bool),201),200)
        self.assertIsNone(first_run(np.ones(200,bool),201))
    def test_event(self):
        m=dict(release=80,events=[dict(lift=110,end=205,pair=[0,3],truth_ms=150.,last_touch_ms=110.,
                                      lift_ms=60.,ordinal=1,censored=False)])
        f=np.zeros((250,4));f[135:155,[0,3]]=20
        m['threshold']=15.
        self.assertEqual(timing(m,f,{},'median')[0]['state'],'miss')
        f[155,[0,3]]=20
        self.assertEqual(timing(m,f,{},'median')[0]['error_ms'],0.)
        m['events'][0]['truth_ms']=None
        self.assertEqual(timing(m,f,{},'median')[0]['state'],'spurious')
        m['events'][0]['censored']=True
        self.assertEqual(timing(m,f,{},'median')[0]['state'],'censored')
        self.assertEqual(event_summary([])['events'],0)
    def test_non_event_and_partial(self):
        n=180
        m=dict(parent='R2-00',split='stress',branch='long-edge',route='forward',case='A',
             completed=False,stop='interruption',release=160,threshold=15.,n=n,events=[])
        y=np.full((n,4),20.);y[:,0]=0.
        z=dict(y=y,sustained=np.zeros((n,4)),transition=np.zeros(n,bool),pd=np.full_like(y,20.))
        rows,ev=score_branch(m,z,ref_prediction(z,'pd1'))
        hold=next(x for x in rows if x['window']=='hold200')
        self.assertEqual((hold['four_fp'],hold['false_pos'],hold['release1_available'],len(ev)),(100,100,0,0))
    def test_clock_labels(self):
        r=dict(window=[25,100],completed=True,contacts=[dict(kind='liftoff_committed',time_s=.25,target_event_ids=['a','b'])],
            post_release_pair_events=[dict(pair=[0,3],lift_ms=50.,ids=['a','b'],touches_after_ms=[240.,250.],confirmed_load_ms=290.)])
        actual=np.zeros((2600,4));actual[2249:2450,[0,3]]=20
        events=events_for(r,actual,0,260,15.)
        self.assertEqual(events[0]['truth_ms'],290.)
        actual[2300,3]=0
        with self.assertRaises(ValueError):events_for(r,actual,0,260,15.)
if __name__=='__main__':unittest.main()
