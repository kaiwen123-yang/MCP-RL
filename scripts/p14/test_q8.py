"""Q8 contracts: no simulation is started by these tests."""
from .common import *
from . import q8 as plan,q8_motion as m,q8_learn as learn
from unittest.mock import patch
import numpy as np,unittest,tempfile
from collections import Counter
from pathlib import Path

class TestQ8(unittest.TestCase):
    def test_assignment(self):
        plan.await_inputs({})
        rows,stamp=plan.load()
        self.assertEqual(len(rows),778)
        self.assertEqual(sum(q['positions']for q in rows.values()),54304)
        self.assertEqual(len(plan.fits()),30)
        ids=set()
        for k,r in rows.items():
            self.assertTrue(k.startswith(plan.PREFIX))
            self.assertTrue(set(r['needs'])<=ids)
            ids.add(k)
        doc=read(plan.REG)
        self.assertIsNone(doc['deadline'])
        self.assertFalse(doc['wall_deadline_enabled'] or doc['kill_on_conversation_end'])
        for tag in ('danger','validation','probe','handover','short','long'):
            u=m.BLOCKS[tag]
            self.assertEqual(Counter(m.settings(i)[3]for i in u),{0:len(u)//2,1:len(u)//2})
        self.assertEqual(sum(m.settings(i)[0]==1 for i in m.TRAIN),80)
    def test_mirror(self):
        import mujoco as mj
        model=m.w2.sim.environment(m.LIB)[0]
        data=mj.MjData(model)
        rng=np.random.default_rng(841)
        data.qpos[:]=rng.normal(size=19);data.qpos[3:7]=np.array([.5]*4)
        data.qvel[:]=rng.normal(size=18);data.qacc_warmstart[:]=rng.normal(size=18)
        data.ctrl[:]=rng.normal(size=12)
        flag=mj.mjtState.mjSTATE_INTEGRATION
        stage=np.empty(mj.mj_stateSize(model,flag))
        mj.mj_getState(model,data,stage,flag)
        q0=np.r_[data.time,data.qpos,data.qvel]
        a=m.reflect_entry((q0,stage),model);b=m.reflect_entry(a,model)
        np.testing.assert_array_equal(b[0],q0);np.testing.assert_array_equal(b[1],stage)
        self.assertEqual(a[0][8],-q0[11]);self.assertEqual(a[0][9],q0[12])
        np.testing.assert_array_equal(a[0][[1,3]],q0[[1,3]])
    def test_ground_and_command(self):
        for i in m.BLOCKS['cross']:
            cases=[m.mission(i,True,c)for c in range(4)]
            self.assertEqual([(d['bend'],d['phase'])for d,w,r in cases],[(-1,0),(-1,1),(1,0),(1,1)])
            for d,w,r in cases:
                self.assertEqual(w,cases[0][1])
                self.assertEqual(d['layout'],cases[0][0]['layout'])
                self.assertEqual(d['frac'],cases[0][0]['frac'])
                np.testing.assert_array_equal(r[:,0],cases[0][2][:,0])
                np.testing.assert_array_equal(r[:,1:]*d['bend'],-cases[0][2][:,1:])
            rc=plan.build() if i==m.BLOCKS['cross'].start else None
            if rc:
                for j in range(4):self.assertIn(plan.entry(i),rc[plan.key(i,j)]['needs'])
    def test_balanced_arms(self):
        for long in [False,True]:
            tag='long'if long else 'short'
            v=m.design(tag,long)
            self.assertEqual(v['P8_later'][0],('later',-1,-1,0,1))
            self.assertEqual(v['rule'][0],('rule',0,-1,0,1))
            self.assertEqual(v['Q8'][1][:-1],v['menu_only'][1][:-1])
            self.assertEqual(v['Q8'][1][5]^v['no_handover'][1][5],m.HAND)
            self.assertEqual(v['Q8'][1][5]^v['no_renew'][1][5],m.RENEW)
            for j in range(3):
                a,b=[v[f'packet_{j}_{k}']for k in (0,1)]
                self.assertEqual(a[1],b[1]);self.assertEqual(a[0][1],b[0][1])
                self.assertEqual((a[0][3:],b[0][3:]),((0,0),(1,0)))
    def test_credit_and_gate(self):
        rng=np.random.default_rng(951)
        t=dict(X=rng.normal(size=(8,4,3,199)),U=rng.random((8,4,3,6)),keep=np.ones((8,4,3,6),bool),
               q_valid=rng.random((8,4))>.1,L=np.ones((8,4,3),bool))
        t['X'][...,99]=1
        selected=learn.bt.inclusion(t['U'],17,2)
        p=dict(folds=np.arange(8)%4,selection=selected,prediction=rng.random(t['U'].shape))
        b=dict(p,prediction=rng.random(t['U'].shape))
        g,diag=learn.gates(t,[(p,b)])
        z=dict(t,U=t['U'].copy(),X=t['X'].copy())
        z['U'][~selected]+=1000;z['U'][~t['q_valid']]+=1000;z['X'][...,100:]+=1000
        gg,_=learn.gates(z,[(p,b)])
        for k,x in g.items():
            np.testing.assert_array_equal(x,gg[k])
            self.assertEqual(x.shape,(503,))
        _,v=learn.gates(t,[(p,p)])
        self.assertEqual(max(map(abs,v['info']['training_mean'])),0.)
    def test_eligibility_clock(self):
        z=np.zeros((24,128));e=np.zeros((24,256));timer=np.zeros((24,20));lifts=np.zeros((2,9))
        lifts[:,0]=[3,19];timer[[3,19],10]=1;timer[3,0]=0;timer[:,5]=-.2;timer[16:20,5]=.001
        e[16:19,13:15]=60.
        x,delay,ok=m.signals(timer,z,e,lifts,0)
        self.assertEqual(x[0,4],18)
        self.assertEqual(x[0,3],16)
        self.assertAlmostEqual(delay,.004)
        self.assertFalse(ok[17,1]);self.assertTrue(ok[18,1])
    def test_conditional_release(self):
        r,_=plan.load()
        for allowed in [True,False]:
            t={k:{'stage':'new'}for k in r};t[plan.GATE]['stage']='done'
            with patch.object(plan,'get',return_value=dict(enabled=allowed)):
                plan.before_admission(r,t)
                self.assertEqual(plan.admit(r[plan.FREEZE],[],t,r),not allowed)
                if allowed:
                    for k in plan.fits():t[k]['stage']='done'
                    self.assertTrue(plan.admit(r[plan.FREEZE],[],t,r))
                    t[plan.fits()[0]]['stage']='error'
                    plan.before_admission(r,t)
                    self.assertEqual(t[plan.FREEZE]['stage'],'blocked')
    def test_unreachable(self):
        with tempfile.TemporaryDirectory()as tmp:
            f=Path(tmp)
            t,meta=learn.dataset(f,[17952],lambda _:({'entered':False},f))
            self.assertFalse(t['q_valid'].any())
            self.assertFalse(meta['enabled'])
            self.assertEqual(meta['no_entry'],[17952])
if __name__=='__main__':unittest.main()
