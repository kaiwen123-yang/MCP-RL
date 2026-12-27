from . import t5 as m
from pathlib import Path
import numpy as np,unittest,ctypes as ct,json,tempfile,math


class Mapping(unittest.TestCase):
    def test_registry(self):
        a,_=m.load();m.await_inputs(m.binding())
        self.assertEqual(len(a),65)
        self.assertEqual(sum(v['positions']for v in a.values()),1808)
        self.assertEqual(sum(m.test_origin(i)for i in m.IDS),8)

    def test_location(self):
        dll=ct.CDLL(str(m.LIB));dll.t5_set.argtypes=[ct.c_int]*3;dll.t5_set.restype=None
        dll.t5_bin.argtypes=[ct.c_double,ct.c_double,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int)]
        dll.t5_bin.restype=None
        rng=np.random.default_rng(37)
        try:
            for h,ix,iy in m.SPECS:
                dll.t5_set(h,ix,iy);pitch=h/1000.
                for _ in range(600):
                    x=rng.uniform(.00001,8.7);y=rng.uniform(-1.65,1.65)
                    i,j=ct.c_int(),ct.c_int()
                    dll.t5_bin(x,y,ct.byref(i),ct.byref(j))
                    self.assertEqual(i.value,math.floor(x/pitch+.5*ix))
                    self.assertEqual(j.value,math.floor(y/pitch+.5*iy)+40)
                    self.assertTrue(0<=i.value<200 and 0<=j.value<80)
        finally:dll.t5_set(*m.ORIGINAL)

    def test_phase_average(self):
        a=np.arange(20000)*np.pi/40000
        for r in [0.,.1,.37,1.,1.02,1.35,1.42,1.9]:
            q=np.maximum(0,1-r*np.sin(a))*np.maximum(0,1-r*np.cos(a))
            self.assertAlmostEqual(m.random_grid(r*.12,.12),float(q.mean()),places=7)
        self.assertEqual(m.disk(0.),1.)
        self.assertEqual(m.disk(.044),0.)
        self.assertAlmostEqual(m.disk(.022),2./3.-math.sqrt(3.)/(2.*math.pi))
        self.assertTrue(all(np.diff([m.disk(d)for d in np.arange(.0,.06,.001)])<=0.))

    def test_paired_motion(self):
        with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as d:
            obj=m.panel(Path(d),16272,profiles=['thin_coupled'],specs=[m.ORIGINAL,(120,1,1),(60,0,0)])
            self.assertEqual(len(obj['checks']),1)
            self.assertEqual(len(obj['rows']),6)
            self.assertEqual(obj['physical'],1+sum(r['producer']=='T5'for r in obj['rows']))
            self.assertTrue(all(r['numerical_ok'] for r in obj['rows']))
            for r in obj['rows']:
                if r['producer']=='T5':self.assertEqual(r['file_sha'],m.sha(Path(d)/(r['alias']+'.npz')))
            self.assertEqual(len({r['input_sha']for r in obj['rows']}),1)
            json.dumps(obj,allow_nan=False)
