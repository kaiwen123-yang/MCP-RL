import unittest
from . import k,i
from unittest.mock import patch
from p12 import engine
from types import SimpleNamespace

class Handoff(unittest.TestCase):
    def test_all(self):
        rows,_=k.load()
        tasks={j:dict(stage='new')for j in rows}
        self.assertEqual({a for a in rows if rows[a]['kind']=='import'},{k.rename(v) for v in k.INHERIT})
        self.assertEqual(sum(v['positions']for v in rows.values())+sum(k.SOURCE[x]['positions']for x in k.INHERIT),264)
        self.assertTrue(k.MIXED.isdisjoint(k.INHERIT))
        proof={s:dict(stage='done',assets=[1])for s in k.INHERIT}
        with patch.object(engine,'plan',k,create=True),patch.object(engine,'start_job',return_value=SimpleNamespace(pid=1)),patch.object(engine,'holds',return_value=[]),patch.object(engine,'frozen',return_value='test'),patch.object(engine,'check_seal'),patch.object(k,'read',return_value=dict(tasks=proof)):
            for it in range(151):
                active=[]
                engine.submit(rows,tasks,'test','stamp',{},active,0,170,[],dict(cores=5,io=0,throttled=0))
                if not active:break
                for key in active:tasks[key].update(stage='done',assets=[key])
        self.assertTrue(all(t['stage']=='done' for t in tasks.values()))
