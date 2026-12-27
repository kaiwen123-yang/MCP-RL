"""Check the packet arithmetic with an independent dense inverse-dynamics calculation."""
from . import h4 as h
import numpy as np
import mujoco as mj
import unittest,json


def force_balance(z,e,k,acceleration):
    m,_=h.w4.m_speed.plant()
    d=mj.MjData(m)
    m.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_CONTACT)
    d.qpos[:3]=0;d.qpos[3:7]=e[k,115:119];d.qpos[7:]=e[k,64:76]
    d.qvel[:3]=0;d.qvel[3:6]=e[k,112:115];d.qvel[6:]=e[k,76:88]
    mj.mj_fwdPosition(m,d);mj.mj_fwdVelocity(m,d)
    M=np.zeros((18,18))
    mj.mj_fullM(m,M,d.qM)
    ad=np.r_[acceleration,(e[k,112:115]-e[k-1,112:115])/.002,(e[k,76:88]-e[k-1,76:88])/.002]
    tau=M@ad+d.qfrc_bias-d.qfrc_passive
    q=.55*e[k-1,64:76]+.45*e[k,64:76]
    vel=.55*e[k-1,76:88]+.45*e[k,76:88]
    motor=np.clip(60*(z[k-1,37:49]-q)-5*vel,*m.actuator_forcerange.T)
    tau[6:]+=m.dof_frictionloss[6:]*np.tanh(10*vel)-motor
    residual=tau[:3].copy()
    for f,name in enumerate(('FL','FR','RL','RR')):
        geom=m.geom(name).id
        pt=d.geom_xpos[geom]-np.array([0.,0.,.022])
        J=np.zeros((3,18))
        mj.mj_jac(m,d,J,None,pt,m.geom_bodyid[geom])
        b=slice(6+3*f,9+3*f)
        r=J[:,b]
        # Augmented least squares, distinct from the per-leg normal solve.
        force=np.linalg.lstsq(np.vstack([r.T,np.eye(3)*np.sqrt(2e-5)]),np.r_[tau[b],np.zeros(3)],rcond=None)[0]
        residual-=J[:,:3].T@force
    return residual


class Packet(unittest.TestCase):
    def test_registry(self):
        rows,_=h.load()
        self.assertEqual(len(rows),129)
        self.assertEqual(sum(v['positions']for v in rows.values()),3840)
        h.await_inputs(h.binding())
        self.assertEqual(list(h.IDS),list(h.g4.MAIN))
        self.assertIsNone(h.CFG['deadline'])
        self.assertFalse(h.CFG['kill_on_conversation_end'])

    def test_consistency(self):
        d=dict(parent=16320,cohort='fixture',speed=.9,route=0,layout='corridor_to_end',mission='steady',bend=1,frac=.5)
        start=h.w2.sim.inputs(16320);ref=h.w2.commands(d,1200)
        env=h.w2.sim.environment(h.LIB)
        for field,clock in [('hard','clean'),('smooth','planned')]:
            prior,old,*_=h.g4.trial(h.w2.sim.environment(h.g4.LIB),d,start,ref,field,'period',clock,0.)
            for tag in ['reference',*h.CFG['modes']]:
                a,z,e,_,_,_,y=h.trial(env,d,start,ref,field,clock,tag)
                json.dumps(a,allow_nan=False)
                self.assertEqual(prior['input_sha'],a['input_sha'])
                if tag=='reference':
                    self.assertEqual(a['ctrl_hash'],prior['ctrl_hash'])
                    np.testing.assert_array_equal(z[:,:49],old[:,:49])
                if tag in ('right','balance','robust'):
                    self.assertEqual(a['packets'],len(z)-1)
                    np.testing.assert_array_equal(z[:1+int(a['hold']),:49],old[:1+int(a['hold']),:49])
                    self.assertTrue(a['no_substep_access'])
                if tag=='balance':
                    for k in (11,213,907):
                        base=force_balance(z,e,k,y[k,3:6])
                        after=force_balance(z,e,k,y[k,9:12])
                        np.testing.assert_allclose(-base,y[k,21:24],atol=1e-7,rtol=0.)
                        np.testing.assert_allclose(after,y[k,24:27],atol=1e-7,rtol=0.)
                        self.assertGreater(a['min_mass'],1.)
                        self.assertLess(a['after_momentum_rms'],a['before_momentum_rms'])

    def test_invalid_timing(self):
        for j in (0,1,2):
            y=np.zeros((30,32))
            with self.assertRaises(ValueError):h.measures({},np.zeros((30,128)),np.zeros((30,256)),y,j,1)
        with self.assertRaises(KeyError):h.options('badname')
