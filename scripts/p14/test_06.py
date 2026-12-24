"""Exercise real input grids, release gates, optional branches and denominators."""
import unittest
from unittest.mock import patch
from . import g
from .s6_control import grid
from .s6_review import decision,preference
from .s6_scene import CHANNELS,Release,Capacity
from .s6_signal import alarm
from .trajectory import shape
from .s6_follow import Policy
import numpy as np

class Test06(unittest.TestCase):
    def test_inputs(self):
        rows,_=g.load()
        self.assertEqual(len(rows),141)
        self.assertEqual(sum(v['positions'] for v in rows.values()if not v['needs']),240)
        with patch.object(g,'selection',return_value=dict(level=1,model={},preset_b=0.)):
            for key,row in rows.items():
                if row['kind']=='read':
                    self.assertTrue(all(rows[j]['kind']=='control' for j in row['needs']))
                if row['kind']!='control':continue
                trials=list(grid(*row['args']))
                n=len(trials)+4*int(row['args'][0]=='main')
                self.assertEqual(n,row['positions'])
                self.assertEqual(len(trials),len({item[0] for item in trials}))
        self.assertEqual(len(rows[g.report('s')]['needs']),36)
        self.assertEqual(len(rows[g.report('c1')]['needs']),12)
        self.assertEqual(len(rows[g.report('clock')]['needs']),48)

    def test_delivery_and_admission(self):
        rows=g.build()
        for main,c3,table,expected in [(False,False,False,240),(False,True,False,456),
                                       (True,True,False,1032),(True,True,True,1528)]:
            tasks={k:dict(stage='new')for k in rows}
            for k,r in rows.items():
                if r['args']and r['args'][0] in ('c1','s','clock'):tasks[k].update(stage='done')
            self.assertFalse(g.admit(rows[g.GATE],[],tasks,rows))
            for k,t in tasks.items():
                if t['stage']=='done':t.update(assets=[k])
            self.assertTrue(g.admit(rows[g.GATE],[],tasks,rows))
            tasks[g.GATE].update(stage='done',assets=[g.GATE])
            with patch.object(g,'selection',return_value=dict(main=main,c2=main,c3=c3,outcome='x')), \
                 patch.object(g,'read',return_value=dict(counts=dict(open_table=table))):
                for i in range(12):
                    g.before_admission(rows,tasks)
                    for k,r in rows.items():
                        if tasks[k]['stage']=='new' and all(tasks[n]['stage']=='done'for n in r['needs']) and g.admit(r,[],tasks,rows):
                            tasks[k].update(stage='done',assets=[k])
            self.assertEqual(tasks[g.END]['stage'],'done')
            self.assertFalse(any(v['stage']=='new' for v in tasks.values()))
            self.assertEqual(sum(rows[k]['positions'] for k,v in tasks.items() if v['stage']=='done'),expected)

    def test_no_entry(self):
        from . import s6_control
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory(dir=g.W)as tmp,patch.object(s6_control,'acquire',return_value=(None,None,dict(reason='missed'))):
            for k in ('s','c1'):
                rec=s6_control.run_group(Path(tmp),dict(args=[k,15520,0],positions=4 if k=='s'else 8))
                self.assertEqual((rec['physical'],rec['positions']),(0,4 if k=='s'else 8))

    def test_shape(self):
        for a in (0.,.12,-.12):
            x=Policy('name',0,a,'new',{})
            x.a=a;x.b=-.12;x.on=True
            z=np.arange(1001)/1000
            y=[x.fraction(t,0.)for t in z]
            self.assertTrue(np.min(np.diff(y))>0)
            self.assertEqual(y[-1],1.)
            self.assertTrue(all(v==shape(t,.52,a,0.) for t,v in zip(z,y) if t<=.52))

    def test_scientific_routing(self):
        s=dict(counts=dict(both_changed_parents=12),opportunity=True,selected=1)
        c=dict(counts=dict(negatives=48),signal=False,calibration={})
        t=dict(counts={'26':{'new':185}})
        self.assertEqual(decision(s,c,t)['outcome'],'feedback_only')
        c.update(signal=True)
        self.assertTrue(decision(s,c,t)['main'])
        s.update(opportunity=False)
        self.assertFalse(decision(s,c,t)['main'])
        a=dict(stop=None,success=True,progress_m=.71,target_m=.72)
        self.assertIsNone(preference(a,dict(a,stop='physical_material_domain_exit',success=False)))
        self.assertEqual(preference(a,dict(a,progress_m=.712)),0)

if __name__=='__main__':unittest.main()
