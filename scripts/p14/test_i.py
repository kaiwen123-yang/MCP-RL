import unittest
from unittest.mock import patch
from . import i
from .i_material import coupon
from p12 import engine
from types import SimpleNamespace

class Tests(unittest.TestCase):
    def test_graph(self):
        rows,stamp=i.load()
        self.assertEqual(sum(x['positions'] for x in rows.values()),264)
        tasks={k:dict(stage='new')for k in rows}
        issued=[]
        def issue(k,*args,**kwargs):
            self.assertNotIn(k,issued)
            issued.append(k);return SimpleNamespace(pid=1)
        with patch.object(engine,'plan',i,create=True),patch.object(engine,'start_job',side_effect=issue),patch.object(engine,'holds',return_value=[]),patch.object(engine,'frozen',return_value='dry'),patch.object(engine,'check_seal'):
            for t in range(180):
                active=[]
                engine.submit(rows,tasks,'dry',stamp,{},active,0,170,[],dict(cores=5,io=0,throttled=0))
                if not active:break
                if any(k.endswith('-serial')for k in active):self.assertEqual(1,len(active))
                for k in active:tasks[k].update(stage='done',assets=[k])
        self.assertEqual(len(issued),len(rows))
        self.assertEqual(issued[0],i.HISTORY)
        self.assertEqual(issued[-1],i.END)
        self.assertTrue(all(k.endswith('-serial')for k in issued[-7:-1]))
        tasks[issued[1]]['assets']=[]
        self.assertFalse(i.admit(rows[i.END],[],tasks,rows))
    def test_physics(self):
        for m in ('rigid','elastic','yield','break'):
            _,r=coupon(m,.1,'reload',0,2,.0002)
            self.assertLessEqual(r['ratio'],.1000001)
            self.assertEqual(r['collapse'],m=='break')
            self.assertGreaterEqual(r['min_balance_J'],-1e-7)
    def test_limits(self):
        from .i_native import request
        for v in (.2,.5,.9,1.2):
            self.assertAlmostEqual(request(5,v,'turn',-1)[0],v)
            self.assertAlmostEqual(request(7.8,v,'brake',1)[0],.4*v)
            self.assertAlmostEqual(request(11,v,'brake',1)[0],v)
if __name__=='__main__':unittest.main()
