import unittest, tempfile
from collections import Counter
from pathlib import Path
from unittest import mock
import numpy as np
from . import o8 as o,o8_motion as m,o8_learn as learn

class Contract(unittest.TestCase):
    def test_registered_graph(self):
        rows,_=o.load();seen=set()
        for k,v in rows.items():
            self.assertTrue(set(v['needs'])<=seen);seen.add(k)
        self.assertEqual(len(rows),614)
        self.assertEqual(sum(v['positions']for v in rows.values()),38408)
        self.assertTrue(o.read(o.REG)['deadline']is None)
        self.assertFalse(o.read(o.REG)['kill_on_conversation_end'])
        o.await_inputs({})
    def test_new_parent_balance(self):
        for block in (m.TRAIN,m.VAL,m.SHORT,m.LONG):
            scenes=[m.mission(i,block==m.LONG)[0]for i in block]
            self.assertEqual(Counter(d['speed']for d in scenes),{.9:3*len(block)//4,.5:len(block)//4})
            self.assertEqual(set(Counter(d['route']for d in scenes).values()),{len(block)//4})
        for i in set(x[0]for x in o.limit.cases()):
            self.assertLess(i,min(m.TRAIN))
    def test_admission(self):
        rows,_=o.load()
        for enabled in (True,False):
            tasks={k:dict(stage='new')for k in rows}
            tasks[o.GATE]['stage']='done'
            with mock.patch.object(o,'get',return_value={'enabled':enabled}):
                o.before_admission(rows,tasks)
            self.assertEqual(o.admit(rows[o.FREEZE],[],tasks,rows),not enabled)
            if enabled:
                for k in o.fit_keys():tasks[k]['stage']='done'
                self.assertTrue(o.admit(rows[o.FREEZE],[],tasks,rows))
                tasks[o.fit_keys()[0]]['stage']='error'
                with mock.patch.object(o,'get',return_value={'enabled':True}):o.before_admission(rows,tasks)
                self.assertEqual(tasks[o.FREEZE]['stage'],'blocked')
    def test_options(self):
        a=m.design('joint12',True)
        self.assertEqual(a['single'][0],a['B_active_guard'][0])
        self.assertEqual(a['B_active_guard'][1][2]-a['single'][1][2],4)
        for j in range(3):
            x,y=[a[f'packet_{j}_{k}']for k in [0,1]]
            self.assertEqual(x[1],y[1]);self.assertEqual((x[0][3:],y[0][3:]),((0,0),(1,0)))
        u=np.zeros((96,4,3,6))
        for s in m.CFG['seeds']:
            sampled=learn.bt.inclusion(u,s,2)
            self.assertTrue((sampled.sum(-1)==2).all())
            prior=np.ones_like(u)
            np.testing.assert_equal(learn.bt.adjusted(prior,u,sampled),np.where(sampled,-2.,1.))
    def test_bookkeeping(self):
        # Synthetic action tree checks training/validation formats and exact menu matching.
        with tempfile.TemporaryDirectory()as tmp:
            base=Path(tmp);rows={}
            for i in range(16928,16930):
                path=base/o.job('tree',i);path.mkdir()
                (path/'integration.npz').write_text(str(i))
                a=dict(entered=True,state=o.sha(path/'integration.npz'),groups=[])
                rows[i]=a
                for h in range(4):
                    field=path/f'field-{h}';field.mkdir()
                    f=field/'trace.npz';X=np.zeros((18,16,272));X[:,:,252]=1
                    np.savez(f,events=X,y=np.zeros((18,6,10)),arms=list(m.design('tree',False)))
                    sample=dict(utility=1.,numerical_ok=True,reserve_targets=[[.15,1.]]*6,
                                slip_per_m=.08,joint_margin=.06)
                    a['groups'].append(dict(parent=i,field=h,digest=o.sha(f),rows=[sample]*18))
            with mock.patch.object(o.j8,'W',base),mock.patch.object(o,'get',side_effect=lambda k:rows[int(k.split('-')[-1])]):
                t,states,bad=o.dataset(range(16928,16930))
            self.assertEqual(len(states),2);self.assertEqual(bad,0)
            self.assertEqual(t['Y'].shape,(2,4,3,6,6,10))
            self.assertTrue((t['U']<t['original']).all())
            self.assertTrue((t['Y'][...,7]==1.).all())

if __name__=='__main__':unittest.main()
