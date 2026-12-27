from . import h7 as m,h7_driver as d
from .test_b5 import pack
from .common import ROOT,sha
from unittest.mock import patch
from pathlib import Path
import tempfile,json,unittest,numpy as np


class ActionIntervention(unittest.TestCase):
    def test_selected(self):
        r,_=m.load()
        m.await_inputs(m.binding())
        self.assertEqual(len(r),164)
        self.assertEqual(sum(v['positions']for v in r.values()),4352)
        t={k:dict(stage='new')for k in r}
        t[m.GATE]['stage']='done'
        with patch.object(m.s,'get',return_value=dict(enabled=False)):m.before_admission(r,t)
        self.assertEqual(sum(v['stage']=='not_selected'for v in t.values()),32)
        self.assertEqual(sum(v['positions']for k,v in r.items()if t[k]['stage']=='new'),3584)
        self.assertTrue(all(t[m.job('learned',i,g)]['stage']=='not_selected'for i,g in m.ids('learned')))
        self.assertTrue(all(t[m.job('rule',i,g)]['stage']=='new'for i,g in m.ids('rule')))
        self.assertEqual(d.configs(True)['delayed_joint_return'],d.b5.c.configs()['delayed_joint_return'])

    def test_frozen_reference(self):
        i=d.h5.IDS.start
        k=d.h5.entry(i);t=d.signed(d.h5,k);start=d.initial(d.h5,k,t)
        source=d.h5.job(i,0);q=d.signed(d.h5,source)
        old=next(r for r in q['rows']if r['key']=='hard_effort_100_force_only')
        raw=d.root(d.h5)/source/(old['key']+'.npz')
        env=d.w2.sim.environment(d.LIB);target=d.h5.design(i);ref=d.w2.commands(target,d.h5.CFG['ticks'])
        v,diag=d.measured(d.LIB,0,len(ref),d.scoped(d.h5.trial,LIB=d.LIB),env,target,start,ref,'hard',1.,'force_only')
        a,z,e,r,wet,lifts,_=v
        self.assertEqual(a['changed_ticks'],0)
        self.assertTrue(d.match_existing(raw,old,z,e,r,wet,lifts))
        d.compare(a,z[:,37:49],old,raw)
        self.assertFalse(a['shifted'])
        e[5,0]+=.01
        self.assertFalse(d.match_existing(raw,old,z,e,r,wet,lifts))

    def test_overlapping_commands(self):
        u=np.zeros((10,12));v=u.copy()
        self.assertIsNone(d.first(u,v));v[2,3]=.27
        self.assertEqual(d.first(u[:5],v),2)
        with self.assertRaises(ValueError):d.first(u[:2],v)

    def test_instant(self):
        target=d.h5.design(d.h5.IDS.start);target['parent']=16320
        ref=d.w2.commands(target,1300);env=d.w2.sim.environment(d.LIB)
        start=d.w2.sim.inputs(16320)
        observed={}
        for method,(source,rule)in d.CFG['observer'].items():
            value,trace=d.measured(d.LIB,rule,len(ref),d.scoped(d.h5.trial,LIB=d.LIB),env,target,start,ref,'hard',.85,source)
            observed[method]=value[0]['changed_ticks']
            self.assertEqual(trace.shape,(value[0]['ticks']-1,9))
            self.assertLessEqual(value[0]['bounded_step_max'],.0063000001)
        self.assertGreater(observed['force_dwell'],0)

    def test_two_control_paths(self):
        i=16320;start=d.w2.sim.inputs(i)
        for use in (False,True):
            with tempfile.TemporaryDirectory(dir=ROOT/'work')as tmp:
                models=pack() if use else {}
                folder=Path(tmp)
                q=d.one(folder,i,0,start,models,use,3)
                json.dumps(q,allow_nan=False)
                self.assertEqual(len(q['rows']),3 if use else 5)
                self.assertEqual(q['source'],sha(folder/'trace.npz'))
                for r in q['rows']:
                    self.assertTrue(r['winner_parity'])
                    self.assertEqual(sha(folder/r['correction_file']),r['observer_sha256'])
                    self.assertEqual(r['hold'],1)
                self.assertEqual(len(q['comparisons']),2)

    def test_archive_alias(self):
        i=16320;start=d.w2.sim.inputs(i)
        with tempfile.TemporaryDirectory(dir=ROOT/'work')as tmp:
            folder=Path(tmp)
            d1=folder/'source';d2=folder/'new';d1.mkdir();d2.mkdir()
            q=d.one(d1,i,0,start,{},False,3)
            saved={r['variant']:r for r in q['rows']}
            r=d.one(d2,i,0,start,{},False,3,saved,d1)
            for row in r['rows']:
                prior=saved[row['variant']]
                if not any(x['post_miss']or x['probe_miss']for x in [row,prior]):
                    self.assertIsNotNone(row['reused_motion'])
                    self.assertFalse((d2/(row['saved_as']+'.npz')).is_file())
