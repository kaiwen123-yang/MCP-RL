from . import packet_cadence as c
import unittest,numpy as np


class Cadence(unittest.TestCase):
    def test_causal(self):
        t=np.array([0,1000,2000,2400,3000,5000],dtype='i8')
        x=np.array([[0,0],[0,0],[0,1],[0,0],[1,0],[1,0]])
        q=np.array([999,1500,2430,2999,3000,5010],dtype='i8')
        index,step,age,held=c.held(t,x,q)
        np.testing.assert_array_equal(index,[0,1,3,3,4,5])
        np.testing.assert_array_equal(step,[1,1,3,3,4,4])
        np.testing.assert_allclose(age*1e6,[999,500,30,599,0,10])
        np.testing.assert_allclose(held*1e6,[999,1500,30,599,0,2010])
        with self.assertRaises(ValueError):c.held(t,x,np.array([-1,100]))

    def test_duplicate_and_reordered(self):
        t=np.arange(7)*1000000
        v=np.array([[i//2]for i in range(7)])
        a=c.channel(t,v)
        self.assertEqual(a['repeat_fraction'],.5)
        self.assertAlmostEqual(a['received_hz'],1000.)
        self.assertAlmostEqual(a['changed_hz'],500.)
        with self.assertRaises(ValueError):c.channel(t[::-1],v)

    def test_alternating(self):
        t=np.arange(800,dtype='i8')*1000000
        v=np.tile((1.+np.arange(len(t))//4)[:,None],(1,24))
        rows=[a for k,a in c.experience([(t,v)]*3,3)if k=='delivery'and a['channel']=='joint_and_imu']
        for a in rows:
            self.assertEqual(a['distinct_receipt'],a['ticks'])
            self.assertEqual(a['changed_twice'],0)
            self.assertEqual(a['two_spaced'],a['ticks'])
