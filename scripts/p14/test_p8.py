import ctypes,tempfile,unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import numpy as np
from . import p8 as o,p8_motion as m,p8_learn as alg

class P8(unittest.TestCase):
    def test_graph(self):
        rows,h=o.load();seen=set();o.await_inputs({})
        for k,r in rows.items():
            self.assertTrue(set(r['needs'])<=seen);seen.add(k)
            self.assertTrue(k.startswith('P04-dev-PX14P8-'))
        self.assertEqual(len(rows),625)
        self.assertEqual(sum(r['positions']for r in rows.values()),51392)
        self.assertEqual(len(o.fits()),30)
        self.assertFalse(set(m.TRAIN)&{i for ids in m.BLOCKS.values()for i in ids})
        self.assertFalse(o.read(o.REG)['wall_deadline_enabled'])
        self.assertFalse(o.read(o.REG)['kill_on_conversation_end'])
        self.assertIsNone(o.read(o.REG)['deadline'])
    def test_guard(self):
        rows,_=o.load()
        for enabled in [False,True]:
            t={k:dict(stage='new')for k in rows}
            t[o.GATE]['stage']='done'
            with patch.object(o,'get',return_value={'enabled':enabled}):
                o.before_admission(rows,t)
                self.assertEqual(o.admit(rows[o.FREEZE],[],t,rows),not enabled)
                if enabled:
                    for k in o.fits():t[k]['stage']='done'
                    self.assertTrue(o.admit(rows[o.FREEZE],[],t,rows))
                    t[o.fits()[3]]['stage']='error';o.before_admission(rows,t)
                    self.assertEqual(t[o.FREEZE]['stage'],'blocked')
    def test_sign_and_parity(self):
        lib=ctypes.CDLL(str(m.LIB))
        x=np.random.default_rng(512).normal(size=(30,199))
        x[:,99]=np.arange(30)%2;original=x.copy()
        y=m.align(x)
        self.assertTrue((y[:,99]==1).all())
        np.testing.assert_array_equal(y[1::2],x[1::2])
        for z,q in zip(x.copy(),y):
            m.plant.configure(lib,'p8_reflect','p',z)
            np.testing.assert_array_equal(z,q)
        for k in [0,48,100,148]:
            self.assertEqual(y[0,k+1],-x[0,k+1])
            self.assertEqual(y[0,k+24],-x[0,k+27])
            self.assertEqual(y[0,k+46],x[0,k+47])
            self.assertEqual(y[0,k+20],x[0,k+19])
        np.testing.assert_array_equal(y[:,196:],x[:,196:])
        np.testing.assert_array_equal(m.align(x[:,:100]),y[:,:100])
        y[:,99]=x[:,99];np.testing.assert_array_equal(m.align(y)[:,:99],x[:,:99])
        np.testing.assert_array_equal(x,original)
    def test_no_after_packet(self):
        t=m.oldset();w,meta=alg.predictor(t)
        self.assertEqual(meta['events'],384)
        z=t['X'].copy()
        z[...,100:]=np.random.default_rng(375).normal(size=z[...,100:].shape)
        np.testing.assert_array_equal(w,alg.predictor(dict(t,X=z))[0])
        self.assertTrue(np.array_equal(m.probabilities(z[0,0,0],w),m.probabilities(t['X'][0,0,0],w)))
    def test_new_inputs(self):
        self.assertEqual(Counter(m.ASSIGN.values()),{0:24,5:18,10:18,15:18,20:18})
        for k in ['short','long']:
            roots=m.BLOCKS[k]
            d=[m.mission(i,m.is_long(i))[0]for i in roots]
            self.assertEqual(sum(r['speed']==.9 for r in d),3*len(roots)//4)
            for task in range(4):
                self.assertEqual({r['bend']for r in d if r['route']==task},{-1,1})
        self.assertEqual(set(m.LATE),{i for i in m.TRAIN if m.skip(i)>0})
    def test_counterfactuals(self):
        for long in [True,False]:
            a=m.design('long'if long else 'short',long)
            for x,y in [('BA_early','BA_base'),('BA_early','ungated'),('unified','later')]:
                self.assertEqual(a[x][0][1:],a[y][0][1:])
            self.assertEqual(a['BA_early'][1][2]-a['ungated'][1][2],16)
            self.assertEqual(a['BA_early'][1][4]^a['ungated'][1][4],2)
            self.assertEqual(a['BA_early'][1][4]^a['BA_base'][1][4],12)
            if long:self.assertEqual(a['BA_early'][1][2]-a['once'][1][2],4)
            for j in range(3):
                q,v=a[f'packet_{j}_0'],a[f'packet_{j}_1']
                self.assertEqual(q[1],v[1]);self.assertEqual(q[0][1],j)
    def test_skip_unavailable(self):
        with tempfile.TemporaryDirectory()as root:
            f=Path(root);np.savez(f/'trace.npz',events=[],y=[])
            self.assertIsNone(alg.unpack(dict(digest=o.sha(f/'trace.npz'),reached=False),f))
    def test_mixed_missing_and_closed(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);path=root/'closed';path.mkdir()
            names=['p0_k0']+[f'p{j}_k{k}'for j in [1,2]for k in range(6)]
            rows=[dict(variant=k,utility=.5,joint_margin=.08,slip_per_m=.02)for k in names]
            x=np.zeros((len(rows),272));x[:,99]=1;x[1:7,250]=3;x[7:,250]=7
            x[1:,252]=1;x[1:,254]=np.tile(np.arange(6),2);x[1:,206:248:8]=1
            np.savez(path/'trace.npz',events=x,y=np.zeros((len(rows),6,10)))
            a=alg.unpack(dict(digest=o.sha(path/'trace.npz'),rows=rows,reached=True),path)
            self.assertEqual(a['L'].tolist(),[False,True,True])
            self.assertEqual(a['keep'].sum(1).tolist(),[1,6,6])
            self.assertTrue((a['U'][0]==.5).all())
            original=m.oldset();prior=m.prior('gate')[0]
            def getfield(i):
                data=[dict(parent=i,field=h,skip=m.skip(i),rows=[dict(numerical_ok=True,stop='joint_range')],physical=1)for h in range(4)]
                return dict(entered=True,state=prior['states'][i-m.TRAIN.start],groups=data),root
            with patch.object(alg,'unpack',return_value=None):
                t,report=alg.dataset(root,list(m.TRAIN),getfield)
            self.assertFalse(report['enabled'])
            self.assertEqual(len(report['missing']),288)
            self.assertFalse(t['new_state'].any())
            np.testing.assert_array_equal(t['X'],original['X'])
            np.testing.assert_array_equal(t['U'],original['U'])
            def mock_input(g,f):
                h=g['field']
                return {k:original[k][g['parent']-m.TRAIN.start,h].copy()for k in ('X','Y','U','L','keep','risk','original')}
            with patch.object(alg,'unpack',side_effect=mock_input):
                t,report=alg.dataset(root,list(m.TRAIN),getfield)
            self.assertEqual(report['observed'],288)
            self.assertFalse(report['enabled']) # O8 first events alone cannot satisfy coverage.
            self.assertEqual(t['new_state'].sum(),288)
if __name__=='__main__':unittest.main()
