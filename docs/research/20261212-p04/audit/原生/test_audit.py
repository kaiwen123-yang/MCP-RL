"""Regression tests on generated arrays. No simulation, SSH, or writes."""
import unittest
import numpy as np
import audit_p1 as a

def sample():
    return dict(bits=np.zeros((12,3),bool),Fz=np.ones((120,4)),actual_ctrl=np.ones((12,12)),body=np.ones((12,16)),
                mpc_times=np.array([0,10]),mpc_contacts=np.ones((2,14,4),bool),mpc_f0=np.zeros((2,4,3)))

class ReceiptTests(unittest.TestCase):
    def test_zero_column_inclusion(self):
        from first_scenario import inclusion
        p=np.eye(348);q=np.zeros(348);m=np.zeros((572,348));force=np.concatenate([np.arange(12)+40+40*k for k in range(14)])
        m[force,180:]=np.eye(168)
        l=-np.ones(572);h=np.ones(572);u=l.copy();v=h.copy()
        l[40]=h[40]=0.;hold=m.copy();hold[7,180]=12
        go=(p,q,m,l,h,None);wait=(p,q,hold,u,v,None)
        self.assertTrue(inclusion(go,wait)['minimax_reduces_to_go'])
        hold[7,181]=1.e-20
        self.assertFalse(inclusion(go,wait)['go_subset_wait'])
        hold[7,181]=0.;v[55]=.9
        self.assertFalse(inclusion(go,wait)['go_subset_wait'])
    def test_threshold_endpoints(self):
        self.assertIsNone(a.confirm(np.ones(200,bool),201))
        self.assertEqual(a.confirm(np.r_[False,np.ones(201,bool)],201),201)
        self.assertEqual(a.confirm(np.ones(21,bool),21),20)
    def test_different_only_after_release(self):
        x=sample();y=sample()
        y['bits'][5,1]=True;y['actual_ctrl'][5,0]=-.5;y['Fz'][50,1]=0.
        out=a.compare(x,y,True)
        self.assertTrue(out['prefix_pass'])
        self.assertEqual(out['first_since_fork_ms']['actual_ctrl'],10.)
        self.assertEqual(out['first_since_fork_ms']['Fz'],10.2)
    def test_presignal_small_disagreement(self):
        x=sample();y=sample();y['bits'][5,0]=True;y['Fz'][49,0]+=1.e-12
        out=a.compare(x,y,True)
        self.assertFalse(out['prefix_pass'])
        self.assertIsNone(out['first_since_fork_ms']['Fz_eps1e-9'])
    def test_unobserved_signal(self):
        x=sample();y=sample()
        out=a.compare(x,y,True)
        self.assertFalse(out['prefix_pass'])
        self.assertFalse(out['distinct_edge_observed'])
    def test_omitted_clock(self):
        x=sample();y=sample();y['bits'][11,1]=True;y['mpc_times'][1]=11
        out=a.compare(x,y,True)
        self.assertFalse(out['prefix_pass'])
    def test_infinite_limit(self):
        u=np.array([[np.inf],[1.]])
        self.assertIsNone(a.difference(u,u,eps=1.e-9))
        self.assertEqual(a.difference(u,np.array([[9.],[1.]]),eps=1.e-9),0.)
    def test_factor_flags(self):
        s=np.zeros((20,14));s[:,0]=np.arange(20);s[:5,1]=0;s[5:,1]=-1
        signal=np.ones((20,3),bool)
        s[5:,2]=1
        for arm,flags in a.FACTORS.items():
            s[5:,3:5]=flags
            s[5:,8]=s[5:,0]*.002+(.07 if flags[0] else .002)
            s[5:,9]=-1 if flags[1] else 0
            v=a.schedule_test(s,arm,0,signal,None)
            self.assertEqual((v['bad_flags'],v['bad_edits']),(0,0))
            s[2,8]=.07
            self.assertEqual(a.schedule_test(s,arm,0,signal,None)['bad_edits'],1)
            s[2,8]=0.
    def test_active_signal_cut(self):
        x=sample();y=sample();x['bits']=np.c_[x['bits'],np.zeros(12)];y['bits']=x['bits'].copy()
        y['bits'][7:,3]=18.
        self.assertEqual(a.compare(x,y,True)['first_external_ms'],14.)
    def test_yaw_score(self):
        n=500;h=3750
        tr=np.zeros((n+h,16));tr[:,8]=np.pi/2;tr[n:,7]=.2
        tr[n:,4]=np.arange(h)*.2*.002
        omega=np.zeros((len(tr),3))
        d=a.turn_diagnostics(tr,np.zeros((len(tr)*10,4)),omega,omega,omega,
                             {'after_ticks':h,'yaw_sign':1},n,{'fresh_pair':True,'load2_ms':700.})
        self.assertAlmostEqual(d['full']['target_axis_m'],1.4996)
        self.assertTrue(d['full']['settled_heading'])
        self.assertAlmostEqual(d['fixed4']['body_forward_m'],.8)
        self.assertEqual(d['full']['fresh_recovery_ms'],800)
if __name__=='__main__':unittest.main()
