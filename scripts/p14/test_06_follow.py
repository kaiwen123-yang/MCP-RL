"""Run the production ready queue with ticket issuance stubbed, plus 16..20-arm accounting."""
import os,unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from p12 import engine
from . import g,h,s6_review as review,s6_handover as swap
from .common import read,put
from .s6_control import grid

class TestFollow(unittest.TestCase):
    def test_zeros(self):
        for mask in range(16):
            arms={}
            for i in range(4):
                start=f'h{i//2}a{i%2}_'
                for m in ('pre','read06','old','new'):
                    arms[start+m]=dict(choice={'b':-.12 if (m!='pre' or (1<<i)&mask)else 0.})
                if (1<<i)&mask:arms[start+'zero']=dict(choice={'b':0.})
            n=len(arms)
            j=dict(positions=20,physical=n)
            d=dict(j,arms=arms,stage='main')
            review.verify_arms(d,j)
            k='h0a0_zero'
            if k in arms:del arms[k]
            else:arms[k]=dict(choice=None)
            j['physical']=d['physical']=len(arms)
            with self.assertRaises(ValueError):review.verify_arms(d,j)
        with self.assertRaises(ValueError):review.verify_arms(dict(stage='s',positions=4,arms={'a':1},physical=1),dict(positions=4,physical=1))

    def test_dispatch(self):
        for module,main,feedback,table,expected in [
                (g,False,False,False,240),(g,False,True,False,456),
                (g,True,True,False,1032),(g,True,True,True,1528),
                (h,True,True,False,792),(h,True,True,True,1288)]:
            rows,stamp=module.load()
            tasks={k:dict(stage='new')for k in rows}
            sent=[]
            def fake_issue(k,*a,**kw):
                self.assertNotIn(k,sent)
                sent.append(k)
                return SimpleNamespace(pid=1)
            answer=lambda:dict(main=main,c2=main,c3=feedback,outcome='gate')
            count=lambda path:dict(counts=dict(open_table=table))
            with patch.object(engine,'plan',module,create=True),patch.object(engine,'start_job',side_effect=fake_issue), \
                 patch.object(engine,'holds',return_value=[]),patch.object(engine,'frozen',return_value='ok'), \
                 patch.object(engine,'check_seal'),patch.dict(module.before_admission.__globals__,selection=answer,read=count), \
                 patch.dict(module.admit.__globals__,read=count):
                for i in range(len(rows)+1):
                    module.before_admission(rows,tasks)
                    active=[]
                    engine.submit(rows,tasks,'ok',stamp,{},active,0,220,[],dict(io=0,cores=0,throttled=0))
                    for k in active:
                        self.assertTrue(all(tasks[n]['stage']=='done' for n in rows[k]['needs']))
                        tasks[k].update(stage='done',assets=[k])
                    if not active:break
            self.assertEqual(tasks[module.END]['stage'],'done')
            self.assertEqual(sum(rows[k]['positions']for k in sent),expected)
            self.assertFalse(any(v['stage']=='new'for v in tasks.values()))

    def test_owner(self):
        rows,_=h.load()
        self.assertEqual(set(rows)-{h.GATE},{h.rename(k)for k in h.REST})
        self.assertEqual(240,sum(h.SOURCE[k]['positions']for k in h.FIRST))
        conf=dict(level=0,preset_b=0.,model={})
        with patch.dict(os.environ,P14_LANE='h'),patch.object(h,'selection',return_value=conf):
            for k in h.REST:
                q=rows[h.rename(k)]
                for field in ('kind','args','cost','positions'):self.assertEqual(h.SOURCE[k][field],q[field])
                self.assertEqual(q['needs'],[h.rename(n)for n in h.SOURCE[k]['needs']])
                if q['kind']=='control':
                    self.assertEqual(len(list(grid(*q['args'])))+4*int(q['args'][0]=='main'),q['positions'])
        with TemporaryDirectory(dir=g.W)as tmp,patch.object(h,'GD',Path(tmp)):
            f=h.GD/'HOLD'
            with patch.object(swap,'preview',return_value=dict(main=False)):
                self.assertFalse(swap.claim('test'))
                self.assertFalse(f.exists())
            with patch.object(swap,'preview',return_value=dict(main=True)):
                self.assertTrue(swap.claim('test'))
                self.assertEqual(read(f),h.mark('test'))
                with self.assertRaises(ValueError):swap.claim('other')
                (h.GD/'intents').mkdir()
                put(h.GD/'intents'/(next(iter(h.REST))+'.json'),{})
                with self.assertRaises(ValueError):swap.claim('test')
if __name__=='__main__':unittest.main()
