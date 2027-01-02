"""Readout contracts. Never run or enqueue simulated control."""
from datetime import datetime, timedelta, timezone
import unittest
import numpy as np
from . import r9 as p, r9_progress as progress
from .r9_branch_audit import ceiling
from .r9_trace_audit import replay_gate
from collections import Counter

class Health(unittest.TestCase):
    def setUp(self):
        self.t=datetime.now(timezone.utc)
        self.rows={'a':dict(needs=[],positions=7),'b':dict(needs=['a'],positions=5),
                   'c':dict(needs=['b'],positions=0)}
        self.jobs={'a':dict(stage='done',ended=(self.t-timedelta(hours=3)).isoformat()),
                   'b':dict(stage='new'),'c':dict(stage='new')}
        self.data=dict(phase='running',at=self.t.isoformat(),free_gib=121,upload_backlog_gib=0,
                       holds=[],load=dict(cores=2.,io=.1,throttled=0))
    def detail(self):
        return progress.status_detail(self.jobs,self.rows,self.data,self.t)
    def test_stalled(self):
        self.data.update(free_gib=54.)
        r=self.detail()
        self.assertEqual(r['activity'],'waiting_admission')
        self.assertEqual(r['shortfall_GiB'],p.FREE_GIB-54)
        self.assertEqual(r['unissued_positions'],5)
        self.assertEqual(r['new_with_explicit_dependencies_done'],1)
        self.assertEqual(r['idle_since_last_finish_s'],10800)
        x={}
        self.assertTrue(progress.annotate_eta(x,r))
        self.assertEqual(x['time_origin'],'after_admission')
    def test_healthy_and_working(self):
        self.data.update(free_gib=p.FREE_GIB)
        self.assertEqual(self.detail()['activity'],'awaiting_dispatch')
        self.jobs['b']['stage']='waiting'
        self.assertEqual(self.detail()['activity'],'lease_pending')
        self.jobs['b']['stage']='running'
        self.data['load']['cores']=24.
        self.assertEqual(self.detail()['activity'],'computing')
        self.assertEqual(self.detail()['admission_limits'],['cpu'])
        self.assertFalse(progress.annotate_eta({},self.detail()))
    def test_multiple_limits(self):
        self.data.update(free_gib=50,upload_backlog_gib=25,
                         load=dict(cores=21.6,io=8.,throttled=2))
        self.assertEqual(set(self.detail()['admission_limits']),
            {'disk','publish_backlog','cpu','io','cpu_throttled'})
    def test_stale_or_finished(self):
        self.data['at']=(self.t-timedelta(minutes=3)).isoformat()
        self.assertEqual(self.detail()['activity'],'stale')
        self.data.update(at=self.t.isoformat(),phase='complete')
        for r in self.jobs.values():r['stage']='done'
        self.assertEqual(self.detail()['activity'],'complete')
    def test_finished_snapshot_does_not_expire(self):
        self.data.update(at=(self.t-timedelta(days=1)).isoformat(),phase='complete',finished=True)
        for job in self.jobs.values():job['stage']='done'
        detail=self.detail()
        self.assertEqual(detail['activity'],'complete')
        self.assertFalse(detail['admission_limits'])
        self.assertGreater(detail['snapshot_age_s'],120)
        self.assertFalse(progress.annotate_eta({},detail))

    def test_terminal_failures_remain_visible(self):
        self.data.update(at=(self.t-timedelta(days=1)).isoformat(),phase='inspect',finished=True)
        for job in self.jobs.values():job['stage']='done'
        self.jobs['c']['stage']='error'
        self.assertEqual(self.detail()['activity'],'inspect')

    def test_old_unsettled_queue_stays_stale(self):
        self.data.update(at=(self.t-timedelta(minutes=5)).isoformat(),
                         phase='await_publication',finished=False)
        self.assertEqual(self.detail()['activity'],'stale')

    def test_fixed_action_opportunity(self):
        z=[{'keep':0,'change':1},{'keep':1,'change':0}]
        self.assertEqual(ceiling([z],['keep','change']),1)
        self.assertEqual(ceiling([[t]for t in z],['keep','change']),2)
    def test_distinct_telemetry(self):
        obs=np.zeros(272);obs[99]=1;obs[248]=222;obs[269]=3
        old=np.r_[np.zeros(100),np.ones(100),np.zeros(303)]
        newer=old.copy();newer[200+201]=2.
        rec=dict(event=222,chosen_probe=3,estimated_open=1/(1+np.exp(-2)),
                 scores_before=dict(net=[.5]*3),veto=False,probe_miss=False,post_miss=False,pre=3)
        result=Counter()
        replay_gate(rec,obs,newer,old,result)
        self.assertEqual(result['legacy_would_change_veto'],1)
        with self.assertRaises(ValueError):
            replay_gate(dict(rec,veto=True),obs,newer,old,result)
        replay_gate(dict(rec,probe_miss=True,pre=0),obs,newer,old,result)
        self.assertEqual(result['pre_timeouts'],1)

from . import r9_permit_audit as veto
from .r9_mirror_split import flip

class Reflection(unittest.TestCase):
    def test_input_involution(self):
        x=np.arange(96.).reshape(2,48)
        observed=flip(x)
        np.testing.assert_array_equal(observed[0,:8],[1,0,3,2,5,4,7,6])
        self.assertEqual(observed[0,9],-9.)
        np.testing.assert_array_equal(flip(observed),x)
    def test_symmetric_scores(self):
        x=np.random.default_rng(147).normal(size=(10,48))
        w=veto.j2.params()['obs']
        direct=veto.alternatives(x,w)
        mirrored=veto.alternatives(flip(x),w)
        for key in ('average','conservative'):
            np.testing.assert_allclose(direct[key],mirrored[key][:,::-1],atol=1.e-12)
        self.assertTrue((direct['conservative']<=direct['raw']).all())
    def test_support_only(self):
        l=np.full((7,4),61.)
        l[1,0]=1.
        l[6,1]=20.;l[6,2]=20.
        assert veto.observed(l,np.array([2,3,4,5,6]),np.array([0,1,0,0,1])).tolist()==[False,True,True,True,False]
    def test_joint_transfer_attribution(self):
        s={'actuator_1mrad':2,'lift':1}
        from .r9_mirror_split import difference
        left={k:np.zeros((4,n))for k,n in [('command',12),('events',15),('estimate',12),('history',16),('loads',4),('clock',11)]}
        right={k:v.copy()for k,v in left.items()}
        left['events'][1,1]=1
        right['command'][2,0]=.05
        diag=difference(left,right)
        self.assertTrue(all(diag[k]==v for k,v in s.items()))
        self.assertEqual(diag['load_1N'],-1)

if __name__=='__main__':unittest.main()
