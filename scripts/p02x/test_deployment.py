"""Acceptance cases from the P02 launch protocol. Temporary data only."""
import hashlib,json,subprocess,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import resident as r, publish as p, soil
from .field import clocks

class Deployment(unittest.TestCase):
    def test_compute_only(self):
        graph=r.graph()
        self.assertFalse(any(x['mod']=='develop' for x in graph.values()))
        for x in graph.values():
            self.assertTrue((r.ROOT/'scripts/p02x'/(x['mod']+'.py')).is_file())
        self.assertEqual(len([k for k in graph if k.startswith('L5_soil_')]),24)
        self.assertEqual(len([k for k in graph if 'sensitivity' in k]),12)
        for k in ('delay_bias_A','delay_bias_B','combined_A'):
            self.assertEqual(graph['L7_'+k+'_E600']['gate'],['L7_'+k+'_E300'])
        self.assertEqual(len({v['lane'] for v in graph.values()}),8)

    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'DATA',Path(d)):
            row=dict(state='submitted',attempt=1,pid=os.getpid())
            r.result_path('k',1).write_text('{"success":')
            r.recover({'k':dict(kind='science')},{'k':row},1.)
            self.assertEqual(row['state'],'issue')

    def test_grant(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'POOL',Path(d)):
            (Path(d)/'jobs').mkdir()
            graph={'hash':'ab'*32}
            name=r.jobname(graph,'foo',1);state={'foo':dict(state='submitted',attempt=1)}
            lease=dict(job=name,runtime=str(r.ROOT),state='waiting')
            dest=Path(d)/'jobs'/(name+'.json')
            r.put(dest,lease);r.observe(graph,state)
            self.assertEqual(state['foo']['state'],'waiting')
            r.put(dest,dict(lease,state='running',started='now',pid=1,slots=[4]))
            r.observe(graph,state)
            self.assertEqual(state['foo']['slots'],[4])
            self.assertEqual(state['foo']['state'],'running')

    def test_unseen_response(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'a.tar';path.write_bytes(b'abc')
            src='5'*40
            a=dict(state='uploaded',name='a.tar',size=3,id=4,digest='sha256:'+hashlib.sha256(b'abc').hexdigest(),browser_download_url='test')
            def api(k):
                if k.startswith('commits'):return dict(sha=src)
                if 'assets' in k:return a
                return dict(tag_name='p02x-'+src[:12],assets=[a])
            with patch.object(p,'api',side_effect=api),patch.object(p,'gh') as gh:
                v=p.upload(path,src)
                self.assertEqual(v['id'],4);gh.assert_not_called()
                a['size']=8
                with self.assertRaises(ValueError):p.upload(path,src)

    def test_publisher_stops(self):
        with tempfile.TemporaryDirectory() as d,patch.object(p,'ACK',Path(d)):
            r1=dict(state='issue',attempt=1); rows={'t':r1}
            self.assertTrue(p.ready(rows,0))
            key=p.key_for('t',r1);r.put(Path(d)/(key+'.error'),dict(attempt=6,after=1))
            self.assertFalse(p.ready(rows,100))
            self.assertTrue(p.ready(dict(rows,fresh=r1),100))

    def test_three_clocks(self):
        n=3000;t=7+np.arange(n)*.0002
        v=np.zeros((n,3));f=v.copy();f[10:99,2]=12.;f[170:600,2]=21.
        result=clocks(t,v[:,:2],t*0,f,v,t*0,np.array([[-.02,-.02,.02,.02]]),7.)
        self.assertEqual(result['first_force_s'],t[10])
        self.assertEqual(result['sustained_s'],t[170])
        self.assertEqual(result['confirm_s'],t[370])
        self.assertEqual(result['common']['samples'],2000)

    def test_left_censoring(self):
        t=7+np.arange(3000)*.0002;v=np.zeros((len(t),3));f=v.copy();f[:,2]=10
        x=clocks(t,v[:,:2],t*0,f,v,t*0,np.array([[-.02,-.02,.02,.02]]),7.10)
        self.assertIsNone(x['first_force_s'])
        self.assertFalse(x['sustained'])

    def test_adoption(self):
        from .follow import selected,HELD
        q=selected(r.graph())
        self.assertEqual(q['L6_rigid_baseline']['gate'],['L6_rigid_admission'])
        self.assertIn('L7_closed_brake40',q)
        self.assertNotIn('L7_brake40_E30',q)
        self.assertNotIn('L4_rigid_loaded',q)
        self.assertTrue(all(name in q for name in HELD))

    def test_unloaded_second_press(self):
        from .follow import depth_ratios
        x=dict(raw_peak_N=[1.,2.],peak_N=[1.,2.],impulse_Ns=[.04,.06],curve_N=[[1.,1.],[2.,2.]],loaded=True)
        y=dict(raw_peak_N=[1.,0.],peak_N=[1.,0.],impulse_Ns=[.04,0.],curve_N=[[1.,1.],[0.,0.]],loaded=False)
        d=depth_ratios(x,y)
        self.assertFalse(d['passed'])
        self.assertIsNone(d['relative']['impulse_Ns'][1])
        self.assertEqual(d['reference_unloaded'],[2])
        json.dumps(d,allow_nan=False)

    def test_material(self):
        self.assertTrue(soil.cycles()['passed'])
        self.assertFalse(soil.cycles()['m2'])
        b,z=np.meshgrid([.01,.016,.022],[.002,.004,.008])
        b,z=b.ravel(),z.ravel()
        f=(500/b+1e6)*z**1.1*np.pi*b*b
        self.assertLess(soil.gauge(b,z,f)['rmse_N'],1.e-4)

    def test_one_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); repo=root/'work';remote=root/'remote.git'
            def run(*args):
                return subprocess.check_output(['git',*map(str,args)],cwd=root,stderr=subprocess.PIPE).decode().strip()
            run('init','--bare',remote); run('init',repo);run('-C',repo,'checkout','-b','main')
            (repo/'docs').mkdir();(repo/p.BOOK).write_text('start\n')
            run('-C',repo,'add','docs');run('-C',repo,'-c','user.name=P02','-c','user.email=test@example.org','commit','-m','start')
            run('-C',repo,'push',remote,'main')
            src=run('-C',repo,'rev-parse','HEAD')
            with patch.object(p,'ROOT',repo),patch.object(p,'ACK',root),patch.object(p.journal,'origin',return_value=(str(remote),str(remote))):
                a=p.push({'results/item.json':b'{}'},'one','mark',src)
                b=p.push({'results/item.json':b'{}'},'one','mark',src)
                self.assertEqual(a,b)
                self.assertEqual(run('-C',repo,'rev-parse','HEAD'),src)
                self.assertEqual(run('-C',remote,'rev-parse','main'),a)
