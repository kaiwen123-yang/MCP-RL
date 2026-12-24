"""Dry-run the real scheduler with the issue primitive replaced, including negative gates."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from p12 import engine
from . import j
from .j_review import route,feedback,detection,opportunity
class Stages(TestCase):
    def test_choices(self):
        from .j_cases import menu
        from .j_scene import dispatch
        rows,_=j.load();parents={}
        for r in rows.values():
            if r['kind']!='control':continue
            stage,p,_,b,_=r['args']
            self.assertEqual(parents.setdefault(p,stage),stage)
            q=list(menu(stage,b))
            self.assertEqual(len(q),len(set(q)))
            self.assertEqual(len(q),r['positions'])
        self.assertEqual(len(parents),192)
        self.assertEqual(dispatch('screen',[0,2],2,True),1)
        self.assertEqual(dispatch('feedback',[0,2],2,True),2)
        self.assertFalse(route([])['passed'])
        self.assertFalse(feedback([])['passed'])
        self.assertFalse(detection([])['passed'])
        self.assertFalse(opportunity('05a',[])['passed'])
    def test_forks(self):
        rows,stamp=j.load()
        for gate,count in [('start',0),('05a',384),('05b',2480),('06',2480),('08',2480),('07',2480),('09',2864),('pass',3056)]:
            tasks={k:dict(stage='new')for k in rows};sent=[]
            def fake(k,*a,**kw):
                self.assertNotIn(k,sent)
                self.assertTrue(all(tasks[m].get('assets')for m in rows[k]['needs']))
                sent.append(k)
                return SimpleNamespace(pid=1)
            def measured(k):return dict(passed=rows[k]['args'][0]!=gate)
            with patch.object(engine,'plan',j,create=True),patch.object(engine,'start_job',side_effect=fake), \
                 patch.object(engine,'holds',return_value=[]),patch.object(engine,'frozen',return_value='dry'), \
                 patch.object(engine,'check_seal'),patch.object(j,'measured',side_effect=measured):
                for n in range(500):
                    j.before_admission(rows,tasks)
                    active=[]
                    engine.submit(rows,tasks,'dry',stamp,{},active,0,170,[],dict(cores=5,io=0,throttled=0))
                    if not active:break
                    for k in active:tasks[k].update(stage='done',assets=[k])
            self.assertEqual(sent[-1],j.END)
            self.assertEqual(sum(rows[k]['positions']for k in sent),count)
            self.assertFalse(any(v['stage']=='new'for v in tasks.values()))
