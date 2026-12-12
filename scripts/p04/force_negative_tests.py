"""Synthetic boundary cases for censored events and the force-only shadow gate."""
import unittest
import numpy as np
from p04.force_negative import candidates, censor, gates, gate_row, probe_rows, confusion
from force_data import sustained


class TestNegative(unittest.TestCase):
    def test_rule_is_bound_once(self):
        from p04.force_negative import event_rows
        event=dict(ordinal=1,lift=31,end=70,truth_ms=42.,lift_ms=2.,last_touch_ms=2.,pair=[0,3],censored=False)
        meta=dict(parent='P1-00',branch='probe',release=30,events=[event],threshold=10.)
        r,=event_rows(meta,'pd1','median',np.full((70,4),20.),['new_commit'])
        self.assertEqual((r['rule'],r['state'],r['owner']),('median','within10','new_commit'))

    def test_administrative_tail(self):
        meta = dict(release=850)
        e = dict(lift=2835,end=2850,truth_ms=None,last_touch_ms=None,censored=False)
        self.assertEqual(censor(meta,e),'fewer_than_21_observations_from_lift')
        e.update(lift=2700,last_touch_ms=3960)
        self.assertEqual(censor(meta,e),'less_than_40ms_after_touch')
        e.update(last_touch_ms=3958)
        self.assertEqual(censor(meta,e),'')

    def test_brief_dip_is_a_negative_when_instantaneous_measurement_is_high(self):
        n=180
        raw=np.full((10*n,4),30.)
        raw[899,0]=14.8
        m=dict(n=n,release=100,threshold=15.,parent='P1-XX',branch='sample',
               events=[dict(ordinal=1,pair=[0,3],last_touch_ms=150.,end=n)])
        z=dict(sustained=sustained(raw,15.,n),y=np.full((n,4),30.))
        rows=candidates(m,z,raw)
        hard=[r for r in rows if r['probe']=='hard_negative' and r['status']=='observed']
        self.assertEqual(len(hard),1)
        self.assertEqual(hard[0]['pair'],'0+3')
        self.assertEqual(hard[0]['current_raw_min_N'],30.)
        self.assertFalse(hard[0]['label'])
        self.assertEqual(rows[-1]['status'],'censored_before_anchor')
        detections=list(probe_rows(hard,'pd1','median',z['y']))
        self.assertEqual(confusion(detections)['fp'],1)

    def test_shadow_cannot_override_other_bits(self):
        n=100
        gate=np.ones((n,16))
        gate[:,0]=np.arange(n)*.002
        gate[:,1:3]=[0,3]
        gate[:,3]=120.
        gate[:,15]=0.
        gate[70:72,15]=1.
        gate[71,3]=20.
        gate[71,9]=0.
        measured=np.full((n,4),60.)
        measured[71]=10.
        doc=dict(window=[0,60],contacts=[dict(kind='liftoff_committed',time_s=.14,commit_id=4)])
        m=dict(n=n,release=60,threshold=15.,parent='P1-XX',branch='sample')
        native=gates(m,doc,gate,measured)
        pred=np.full((n,4),65.)
        pred[70]=8.
        observed=gate_row(m,'history','median',pred,native)
        self.assertEqual(observed['candidates'],2)
        self.assertEqual(observed['would_veto'],1)
        self.assertEqual(observed['would_allow'],1)
        self.assertEqual(observed['first_disagreement_ms'],20)


if __name__=='__main__':
    unittest.main()
