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


    def test_paired_observers(self):
        original=[];updated=[]
        for j in (3,7):
            for name in ('shadow','velocity','force','joint'):
                q=dict(parent=j,variant=name,clock='clean',speed=.5,profile='hard',input_sha=str(j),
                    key=str(j)+name,hold=1,ctrl_hash=name,trajectory_sha256='old'+name,completed=True,
                    qualified=(j==3 and name=='joint'))
                original.append(q)
                if name in ('joint','force'):
                    new=dict(q,before=q['trajectory_sha256'],source_arm=q['key'],unchanged=(name=='joint'),
                             first_change=None,first_clipped=2)
                    if name=='force':
                        new.update(first_change=3,ctrl_hash='altered',trajectory_sha256='updated',qualified=True)
                    updated.append(new)
        rows=list(r.match_force(original,updated))
        self.assertEqual(len(rows),12)
        effects={t['arm']+'-'+t['reference']:t['mean'] for t in r.force_effects(rows)
                 if t['block']=='pooled/all'and t['metric']=='qualified'}
        self.assertEqual(effects['force_positive-force'],1.)
        self.assertEqual(effects['joint_positive-joint'],0.)
        self.assertEqual(effects['bound_by_velocity-components'],-1.)
        with self.assertRaises(ValueError):list(r.match_force(original,updated[:-1]))
        for bad in [dict(input_sha='other'),dict(unchanged=True),dict(first_change=2),dict(before='else')]:
            with self.assertRaises(ValueError):list(r.match_force(original,[dict(updated[0],**bad)]+updated[1:]))
