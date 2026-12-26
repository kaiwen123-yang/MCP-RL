from . import d2
import numpy as np,unittest,tempfile,json
from pathlib import Path
class Slab(unittest.TestCase):
    def test_counts(self):
        d2.await_inputs(d2.binding());r,_=d2.load()
        self.assertEqual((len(r),d2.options().shape),(31,(448,4)))
        for w in d2.SETS:
            for i in range(10):
                a,m=d2.read_trace(w,i)
                self.assertGreater(m['mean_speed_mm_s'],6.)
                self.assertLess(m['mean_speed_mm_s'],8.)
                self.assertTrue(np.all(np.diff(a[0])>0))
    def test_reference(self):
        import mujoco as mj
        xml='<mujoco><option timestep="0.0002" cone="elliptic" gravity="0 0 0" tolerance="1e-12"/><worldbody><geom type="plane" size="1 1 .1" solref=".002 1" solimp=".99 .999 .001 .5 2"/><body><joint type="slide" axis="0 0 1"/><geom type="sphere" size=".022" mass="1.05" solref=".002 1" solimp=".99 .999 .001 .5 2"/></body></worldbody></mujoco>'
        m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);fun=d2.kernel()
        for x in [1.e-5,.0001,.0005,.0009,.001,.005]:
            for v in [-.15,.007,.12]:
                d.qpos[0]=.022-x;d.qvel[0]=-v;mj.mj_forward(m,d)
                F=d.efc_force[0]
                sig=(np.array([0.,.0002]),np.array([x,x]),np.array([v,v]),np.zeros(1),1)
                zz=d2.curve(fun,sig,[0,0,0,0],1.05,0,.0002)
                self.assertAlmostEqual(F,zz[0,0],places=7)
                rate=d2.curve(fun,sig,[10,.002,0,.16],1.05,1,.0002)[0,0]
                self.assertLessEqual(rate,F+1.e-8)
                z=min(.36,max(0.,(rate-10)*.002))
                self.assertAlmostEqual(rate,max(0.,F-1.05*d.efc_KBIP[0][2]*d.efc_KBIP[0][1]*z),places=7)
    def test_assay(self):
        with tempfile.TemporaryDirectory(dir=d2.W)as t:
            a=d2.assay(Path(t),'lw',0);self.assertEqual(a['evaluated'],2784)
            json.dumps(a,allow_nan=False)
