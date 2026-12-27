"""Synthetic regression cases for clustered summaries, signed status and report labels."""
import unittest
from . import motion_stats as s, motion_export as output, motion_reports as r
import numpy as np


class Pairing(unittest.TestCase):
    def test_pairs(self):
        data=[dict(parent=i,condition=j,variant=k,qualified=(i==k),sample=i+k,completed=i>0,input_sha=str(i))
              for i in (0,1)for j in range(1+i*5)for k in (0,1)]
        a=s.paired(data,['condition'],{1:1,0:-1},'qualified','demo',1,0)
        self.assertEqual(a['positive'],6)
        self.assertEqual(a['negative'],1)
        self.assertEqual(a['mean'],0.)
        self.assertEqual(a['parents'],2)
        b=s.paired(data,['condition'],{1:1,0:-1},'sample','demo',1,0)
        self.assertEqual(b['parents'],1)
        self.assertEqual(b['pairs'],6)
        self.assertEqual(b['assigned'],7)
        with self.assertRaises(ValueError):s.paired(data[:-1],['condition'],{1:1,0:-1},'qualified','demo',1,0)
        with self.assertRaises(ValueError):s.paired(data+data[:1],['condition'],{1:1,0:-1},'qualified','demo',1,0)

    def test_factor_interaction(self):
        rows=[dict(parent=j,profile='one',clock='clean',cohort='grid',speed=.5,variant=k,qualified=k=='period',
                  completed=True,ctrl_hash=k,input_sha=str(j))
              for j in (7,9) for k in ('short','swing','overlap','period','middle')]
        # The function also expects the registered timing arms.
        rows=rows+[dict(t,clock='fifo')for t in rows]+[dict(t,clock='band_fifo')for t in rows if t['variant'] in ('short','period')]
        a=r.gait_effects(rows)
        delta={v['arm']:v['mean']for v in a if v['block']=='grid/clean'and v['metric']=='qualified'}
        self.assertEqual(delta['interaction'],1.)
        self.assertEqual(delta['swing_factor'],.5)
        self.assertEqual(delta['overlap_factor'],.5)

    def test_repeat(self):
        self.assertEqual(s.interval([1.,0.,.3]),s.interval([1.,0.,.3]))
        self.assertEqual(s.interval([0.,0.]),(0.,0.,0.))
        with self.assertRaises(ValueError):s.interval([1.,np.nan])
