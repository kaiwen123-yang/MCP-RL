from unittest import TestCase
from .t4_interaction import PROFILES, METRICS, contrasts, t4, geometry_rows


class TestT4Interaction(TestCase):
    @staticmethod
    def table():
        rows=[]
        for i in (1,2,3):
            for p in PROFILES:
                for m in t4.CFG['modes']:
                    r=dict(parent=i,input_sha=str(i),profile=p,variant=m,completed='True',
                           speed='0.3',mission='forward',layout='A')
                    r.update({k:'True' if k in ('qualified','strict_3cm')else .1*i for k in METRICS})
                    if p==PROFILES[1] and m=='clear_other_leg':r['slip_m']-=.001
                    rows.append(r)
        return rows

    def test_direction(self):
        table=list(contrasts(self.table()))
        self.assertEqual(len(table),24)
        for r in table:
            y=-.001 if r['metric']=='slip_m' and r['arm']=='clear_other_leg'else 0.
            for f in ('mean','lower','upper','leave_one_min','leave_one_max'):
                self.assertAlmostEqual(r[f],y)

    def test_coverage(self):
        rows=self.table()
        for bad in (rows[1:],rows+[rows[0]]):
            with self.assertRaises(ValueError):list(contrasts(bad))

    def test_match_completion_and_finite(self):
        for field,value in [('input_sha','other'),('completed','False'),('work_J','nan')]:
            rows=self.table()
            rows[-1][field]=value
            with self.assertRaises(ValueError):list(contrasts(rows))
    def test_same_foot_not_cross(self):
        row=dict(mode='0',parent='1',variant='persistent',profile=PROFILES[0],bookings=2,
                 speed=.3,other_leg=1,overlapping=1)
        a=dict(row,loaded='True',inherited='True',cross='False',same_disk='True',front_to_rear='False')
        b=dict(a,cross='True',same_disk='False',front_to_rear='True',foot=3,last_foot=1,
               previous_sources=1,separation_at_load=.054,approach_distance=.034,estimated_separation=.054)
        z,=geometry_rows([row],[a,b])
        self.assertEqual((z['n_cross'],z['disk44'],z['leg_13'],z['approach_false_positive']),(1,0,1,1))
        with self.assertRaises(ValueError):list(geometry_rows([row],[a,b,a]))
