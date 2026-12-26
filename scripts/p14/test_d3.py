from . import d3
import numpy as np,unittest,json,zipfile
class Signed(unittest.TestCase):
    def test_counts(self):
        d3.await_inputs(d3.binding())
        self.assertEqual(len(d3.load()[0]),46)
        self.assertEqual(len(d3.tracks(1)['tracks']),3)
    def test_no_future(self):
        with zipfile.ZipFile(d3.d2.RAW) as z:
            for f in d3.CFG['feet']:
                a=d3.trace(z,f,'mw',0)
                for d in d3.CFG['depth_mm']:
                    x,j=d3.prefix(a,d)
                    b={k:v.copy()if isinstance(v,np.ndarray)else v for k,v in a.items()}
                    b['y'][j+1:]=-1.e4
                    self.assertTrue(np.array_equal(x,d3.prefix(b,d)[0]))
    def test_energy(self):
        p=dict(A=1.,n=1.2,b=.3,S=40.,L=.8,E=20.,p=.5)
        x=np.r_[np.linspace(0,40,500),np.linspace(40,0,500),np.linspace(0,20,500),np.linspace(20,0,500)]
        z=np.maximum.accumulate(x)
        y=d3.predict(x,z,**p)
        self.assertLess(y.min(),0.)
        self.assertGreater(d3.work(x,y),0.)
        self.assertAlmostEqual(d3.work(x[1000:],y[1000:]),0.,places=8)
    def test_fold(self):
        a=d3.fold('f',4)
        self.assertEqual(len(a['cycles']),12);self.assertEqual(len(a['early']),72)
        json.dumps(a,allow_nan=False)
