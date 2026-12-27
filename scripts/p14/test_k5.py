from . import k5 as m,k5_replay as k,w2
import unittest,numpy as np


def packets(n):
    x=np.zeros((n,46));x[:,36]=1.;x[:,45]=9.81
    x[:,:12]=np.tile([0.,.79,-1.62],4)
    x[:,26:36:3]=5.2
    return x


class PublicData(unittest.TestCase):
    def test_registry(self):
        a,_=m.load()
        self.assertEqual(len(a),10)
        self.assertTrue(all(r['positions']==0 and r['cost'][2]==0 for r in a.values()))
        opt=w2.params('period',.9,w2.sim.environment(w2.LIB),1200)['obs']
        np.testing.assert_array_equal(k.OPT,opt[:17])

    def test_causality_and_highpass(self):
        rng=np.random.default_rng(9608)
        x=packets(1000)
        x[:,24:36]+=rng.normal(0.,.1,size=(len(x),12))
        y=x.copy();y[800:,24:36]+=6
        modes=[]
        for mode in range(1,7):
            a,z=k.estimate(x,mode,True);b=k.estimate(y,mode)
            np.testing.assert_array_equal(a[:800],b[:800])
            self.assertTrue(np.isfinite(a).all())
            modes.append(a)
            bound=np.max(np.linalg.norm(np.cumsum(.002*(z[:,9:12]-z[:,3:6]),0),axis=1))
            if mode==6:self.assertLessEqual(bound,k.HIGH+1e-8)
            if mode==4:self.assertEqual(bound,0.)
        for i,j in [(3,1),(4,0),(5,1)]:
            np.testing.assert_array_equal(modes[i][:,3:7],modes[j][:,3:7])
        for i,j in [(3,0),(4,1)]:
            np.testing.assert_array_equal(modes[i][:,8:11],modes[j][:,8:11])
        # A near-equilibrium fixture must remain stationary. Explicitly bias measured effort separately.
        self.assertLess(abs(modes[1][-1,2]),.1)
        biased=packets(600);biased[:,26:36:3]=8.
        self.assertGreater(abs(k.estimate(biased,2)[-1,2]),1.)
        self.assertLess(abs(k.estimate(biased,4)[-1,2]),.1)
        self.assertLess(abs(modes[3][-1,2]),.1)
        self.assertLess(k.HIGH,.05)

    def test_frame_conventions(self):
        n=2001;t=np.arange(n,dtype='i8')*k.DT
        x=packets(n)
        q=np.sqrt(.5)
        x[:,36:40]=[q,0,0,q] # IMU moves north with heading +90 degrees
        u=np.tile([0.,.25,0.],(n,1))
        v=np.zeros((n,7));v[:,0]=.25*t*1e-6;v[:,6]=1. # Marker clock in mm, forward along +x.
        result,trace=k.outcomes(t,x,{'estimate':u},(t,v),100,'as_recorded',0)
        self.assertLess(result[0]['rmse'],1e-10)
        self.assertLess(result[0]['heading_vector_rmse'],1e-10)
        turn,_=k.outcomes(t,x,{'estimate':-u},(t,v),100,'as_recorded',0)
        self.assertLess(turn[0]['rmse'],1e-10)
        self.assertAlmostEqual(turn[0]['heading_vector_rmse'],.50)
        self.assertEqual(len(trace['observed']),15)
        v[832,:3]+=120.
        new,_=k.outcomes(t,x,{'estimate':u},(t,v),100,'as_recorded',0)
        self.assertEqual(new[0]['invalid'],1)

    def test_arrival_times(self):
        t=np.arange(210,dtype='i8')*2_000_000
        joint=packets(len(t))[:,:36];joint[:,0]=np.arange(len(t))
        imu=np.zeros((len(t),10));imu[:,3]=1.;imu[0,:]=np.nan
        items=[(t,joint),(t,imu),(t+500000,np.ones((len(t),4))),(t,np.ones((len(t),14)))]
        tc,x,c,g,ages,_,n=k.sample(items)
        self.assertEqual(n,[0,1,0,0])
        self.assertEqual(tc[0],2_000_000)
        np.testing.assert_array_equal(x[:,0],np.arange(1,len(t)-1))
        self.assertTrue((ages>=0).all())
        self.assertTrue(np.all(ages[:,2]==1.5))

    def test_pairing_and_counts(self):
        sensors=[];metrics=[]
        for h in [100,1000]:
            for name in [*k.MODES,'center_gait','center_knee','center_pressure']:
                raw=float(name=='velocity_only' or name=='balance')
                metrics.append(dict(method=name,phase_ns=0,case='as_recorded',ticks=h,valid=300,rmse=raw,mae=raw,
                       vertical_rmse=raw,heading_vector_rmse=raw,bias=0.))
        p=m.combine([dict(trial=i,sensors=sensors,metrics=metrics) for i in range(1,10)])
        diff=next(v for v in p['contrasts']if v['arm']=='force_only'and v['reference']=='balance')
        self.assertEqual(diff['parents'],8)
        self.assertEqual(diff['mean'],-1.)
        self.assertTrue(all(v['mean']==0 for v in p['contrasts']if v['arm']=='interaction'))
