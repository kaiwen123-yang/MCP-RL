import unittest,numpy as np
from . import s,s2,o_sim as u
from .common import *
class Correction(unittest.TestCase):
    def test_grid(self):
        s2.await_inputs(s2.binding())
        rows,_=s2.load()
        self.assertEqual((len(rows),sum(r['positions']for r in rows.values())),(34,616))
        self.assertEqual(len(list(s2.grid('check',0,'joint'))),14)
        self.assertEqual(len(list(s2.grid('sensor',2,None))),21)
    def test_disabled(self):
        i=16320
        a,z,e,_=u.run(u.environment(s2.LIB),u.inputs(i),i,.9,n=450,**s2.parameters('prior'))
        src=s2.SW/s.job('sensor',i,2)/'mean_0.9_0_hard_0.npz'
        with np.load(src)as f:np.testing.assert_array_equal(z[:,37:49],f['command'][:450])
        self.assertTrue(np.isfinite(e[:,192:208]).all())
        self.assertTrue(np.all(e[:,196:200]<=e[:,4:8]))
        self.assertGreater(np.abs(e[:,202]).max(),.1)
    def test_packet_age(self):
        env=u.environment(s2.LIB)
        for tag,age in [('joint',0),('late',1)]:
            a,z,e,_=u.run(env,u.inputs(16320),16320,.9,n=300,**s2.parameters(tag))
            np.testing.assert_array_equal(e[:,207],np.maximum(0,np.arange(len(e))-age))
            s.audit(a,z,e)
            self.assertFalse(np.array_equal(e[:,4:8],e[:,12:16]))
