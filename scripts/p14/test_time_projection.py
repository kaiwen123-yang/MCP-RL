"""Small synthetic schedules and whole-table accounting tests for ETA scenarios."""
from unittest import TestCase
from .time_projection import (simulate,selected,positions,remaining,local,stamp,
                               unit,service,percentile,FINISHED)


def row(lane,work,rank=0,deps=(),state='new',gpu=0):
    return dict(lane=lane,remaining=work,gpu=gpu,rank=rank,deps=list(deps),
                start=0,issue=0,state=state)


class TestProjection(TestCase):
    def test_chain(self):
        q={'a':row('x',5),'b':row('y',3,0,['a']),'c':row('z',4,0,['b','p'])}
        t=simulate(q,{'p'},dict(x=1,y=1,z=1),4,1)
        self.assertEqual(t,{'a':5,'b':8,'c':12})

    def test_gate_and_limit(self):
        q={str(i):row('x',10,i,gpu=1)for i in range(5)}
        t=simulate(q,set(),dict(x=5),6,1)
        self.assertEqual([10,10,20,20,30],sorted(t.values()))
        self.assertEqual(max(simulate(q,set(),dict(x=1),6,1).values()),50)
        self.assertEqual(max(simulate(q,set(),dict(x=2),1,1).values()),50)

    def test_fraction_and_cycle(self):
        self.assertEqual(simulate({'x':row('a',1)},set(),{'a':1},.25,1),{'x':4})
        with self.assertRaises(ValueError):simulate({'x':row('a',1,deps=['x'])},set(),{'a':1},1,1)
        with self.assertRaises(ValueError):simulate({'x':row('a',1,deps=['z'])},set(),{'a':1},1,1)

    def test_fifo_pending_work(self):
        a=dict(row('a',8,state='waiting'),issue=2)
        b=dict(row('b',5,state='running'),issue=3,start=4)
        c=dict(row('c',7,state='submitted'),issue=1)
        out=simulate(dict(a=a,b=b,c=c),set(),dict(a=1,b=1,c=1),1,1)
        self.assertEqual(out,dict(b=5,c=12,a=20))
        self.assertEqual(remaining(b,11,5),1)
        for s in FINISHED:self.assertEqual(remaining(dict(state=s),11,5),0)

    def test_gates_keep_competitors(self):
        for l,s,flag in [('h7','learned',False),('h7','stress',True),('c6','rule',True),('c6','learned',False),
                         ('u6','transfer',False),('u6','independent',True),('b5','summary',True),
                         ('b5','pack',False),('b4','validation',True),('b4','evaluate',False),
                         ('u5','validation',True),('u5','fit',False),('z5','online',True)]:
            r=dict(lane=l,stage=s)
            self.assertEqual(selected(r,0,0),flag)
            self.assertTrue(selected(r,1,1))
        self.assertEqual(positions(dict(lane='z5',stage='online',n=34),0,1),11)
        self.assertEqual(positions(dict(lane='u5',stage='online',n=161),1,0),69)

    def test_nonoverlap_window(self):
        # One job for half of a one-hour window, 1800 seconds of reference work.
        a=dict(issue=8,start=10,end=3610,published=3613,state='done',physical=18,lane='j4',stage='tree',n=18)
        stats=service({'j':a},{('j4','tree',18):(4,3600,2)},5410,1)
        self.assertEqual(stats['capacity'],.5)
        self.assertEqual(stats['occupied'],.5)
        self.assertEqual(stats['release_p90_s'],3.)
        self.assertEqual(percentile([1,5],.5),3.)

    def test_long_and_time_zone(self):
        t,b,method=unit(dict(lane='w4',stage='long',n=12),{('w4','matrix',36):(20,100,50)})
        self.assertEqual((t,b),(250.,125.))
        self.assertEqual(local(stamp('2026-12-27T21:00:00+00:00')),'2026-12-28T05:00:00+08:00')
