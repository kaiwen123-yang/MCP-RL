from . import u6 as m, u6_control as c
from .test_z5 import panel as fixture
from unittest.mock import patch
from pathlib import Path
import numpy as np, tempfile, unittest, json


class Queue(unittest.TestCase):
    def test_build_and_gate(self):
        rows,_=m.load()
        m.await_inputs(m.binding())
        self.assertEqual(len(rows),67)
        self.assertEqual(sum(r['positions']for r in rows.values()),7200)
        self.assertEqual(len({tuple(c.scene(i)[0][k]for k in ('speed','route','layout'))for i in c.PARENTS}),32)
        t={k:dict(stage='new')for k in rows};t[m.PACK]['stage']='done'
        with patch.object(m.s,'get',return_value=dict(enabled=False)):m.before_admission(rows,t)
        self.assertTrue(all(t[m.job(i,True)]['stage']=='not_selected'and t[m.job(i)]['stage']=='new'for i in c.PARENTS))
        self.assertEqual(sum(r['positions']for k,r in rows.items()if t[k]['stage']=='new'),2848)

    def test_upstream_record(self):
        payload=dict(enabled=True,source=m.CFG['U5'],excluded_states=['training','validation'])
        m.check_transfer('unseen',payload)
        for key in ('training','validation'):
            with self.assertRaises(ValueError):m.check_transfer(key,payload)
        with self.assertRaises(ValueError):m.check_transfer('unseen',dict(payload,source='other'))
        with self.assertRaises(ValueError):m.check_transfer('unseen',dict(payload,enabled=False))

    def test_old_timing(self):
        self.assertEqual(c.reserve_tick([1.,0.,0.],101),101)
        self.assertEqual(c.reserve_tick([50.,3.,60.,0.,10.],201),204)
        for q in ([1.],[1.,40.,1.],[]):self.assertEqual(c.reserve_tick(q,99),-1)
        self.assertEqual(c.reserve_tick([.1*c.BW,0.],100),-1)
        self.assertEqual(c.reserve_tick([0,0],-1),-1)

    def test_airborne_is_too_late(self):
        a=dict(input_sha='Z',profile='hard',event=2,hold=1,clock='planned',sensor='force_only',
               before_decision='same',pre=0,consumed=7,policy_time_ok=True,post_miss=False,probe_miss=False,
               first_unloading=10,off_tick=9,off_tick_05=11,off_tick_20=8,old_load_count=14,
               qualified=True,utility=.86,variant='ret')
        b=dict(a,qualified=False,utility=0,variant='screen')
        x=np.zeros((16,12));u=x.copy();u[7]=1;v=x.copy();v[6,4]=.11
        q=c.compare(a,b,u,x,v,x,'return')
        self.assertTrue(q['qualified_rescue']and not q['high_threshold'])
        v[6,4]=.09;v[7,4]=.12
        q=c.compare(a,b,u,x,v,x,'return')
        self.assertTrue(q['before_lift']and q['low_threshold']and not q['qualified_rescue'])
        v[6,4]=.11
        for item in [dict(a,off_tick=-1),dict(a,policy_time_ok=False),dict(a,first_unloading=7)]:
            self.assertFalse(c.compare(item,b,u,x,v,x,'return')['qualified_rescue'])
        u[6]=1
        with self.assertRaises(ValueError):c.compare(a,b,u,x,v,x,'return')

    def test_instantaneous_equivalence(self):
        i=16320;start=c.w2.sim.inputs(i)
        d,w,r=c.scene(i)
        e=c.w2.sim.environment(c.LIB)
        eq=c.w2.sim.environment(c.c6.LIB)
        rule=('rule',2,-1,0,2)
        q=c.c6.params({},rule+(2,))
        a,z,*_=c.run(e,start,d,w[0],r,{},('instant','balance',rule))
        b,s,_,_,_,_,tr,_=c.c6.rollout(eq,start,d,w[0],r,q)
        c.c6.verify_actor(b,tr,{},rule+(2,))
        self.assertTrue(a['winner_parity'])
        if not any(a[k]for k in ['probe_miss','post_miss'])and not any(b[k]for k in ['probe_miss','post_miss']):
            np.testing.assert_array_equal(z[:,:49],s[:,:49])

    def test_effective_clock(self):
        i=16320
        start=c.w2.sim.inputs(i);d,w,r=c.scene(i);env=c.w2.sim.environment(c.LIB)
        a,z,*_=c.run(env,start,d,w[0],r,{},c.configs(False)['origin'])
        b,y,*_=c.run(env,start,d,w[0],r,{},c.configs(False)['stimulus2'])
        self.assertTrue(a['event']==b['event']>=0)
        t=a['event']
        self.assertEqual(a['first_new_packet'],b['first_new_packet'])
        self.assertEqual(a['before_packet'],b['before_packet'])
        np.testing.assert_array_equal(z[:t+1,:49],y[:t+1,:49])
        if not b['probe_miss']:
            self.assertEqual(b['applied_probe'],[t+1,t+2])
            self.assertNotEqual(a['second_new_packet'],b['second_new_packet'])

    def test_real_and_synthetic(self):
        i=16320
        start=c.w2.sim.inputs(i)
        for use in (False,True):
            with tempfile.TemporaryDirectory(dir=m.ROOT/'work')as d:
                a=c.matrix(Path(d),i,1,start,fixture()if use else {},use)
                self.assertEqual(len(a['comparisons']),35 if use else 22)
                self.assertEqual(a['physical'],34 if use else 22)
                json.dumps(a,allow_nan=False)
                self.assertEqual(a['source'],m.sha(Path(d)/'trace.npz'))
                self.assertTrue(all(row['force_signal']==c.scene(i)[1][1]for row in a['rows']))
