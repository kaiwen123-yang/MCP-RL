"""P02 storage tests. Only disposable local test data. No API calls and no GPU modifications."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from p02x import storage as s


class Retirement(unittest.TestCase):
    def start(self, cm):
        value = cm.start()
        self.addCleanup(cm.stop)
        return value

    def put(self, path, value):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(s.encode(value))
        return s.sha(path.read_bytes())

    def archive(self, group, files):
        name = f'{group}-{s.SOURCE[:12]}-p0001.tar'
        blob = io.BytesIO()
        members = []
        with tarfile.open(fileobj=blob,mode='w') as tar:
            def send(arc, data):
                h = tarfile.TarInfo(arc)
                h.size = len(data)
                tar.addfile(h,io.BytesIO(data))
            for fn, data in sorted(files.items()):
                arc = 'job/'+fn
                members.append(dict(member=arc,source=arc,offset=0,bytes=len(data),original_bytes=len(data)))
                send(arc,data)
            send('W63-members.json',json.dumps(dict(job=group,source_commit=s.SOURCE,members=members)).encode())
        result = dict(name=name,id=len(self.live)+1,size=len(blob.getvalue()),digest='sha256:'+s.sha(blob.getvalue()),
                      browser_download_url=s.URL+'download/'+s.TAG+'/'+name)
        self.live[name] = dict(result,state='uploaded')
        return result

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        base = Path(scratch.name).resolve()
        work = base/'p02/work/p02x'
        self.root = base/'p01'
        self.j = s.JOBS[0]
        self.v = 'video-'+self.j
        job = self.j
        pool = base/'pool'
        self.start(patch.multiple(s,BASE=base,ROOT=base/'p02',RUNTIME=self.root,WORK=work,LEDGER=work/'storage',
                                  PROOFS=base/'receipts',JOBS=(job,),PINS={},POOL=pool))
        self.start(patch.dict(os.environ,W61_POOL=str(pool),W62_EFFECTIVE_EGRESS='autodl-academic'))
        self.start(patch.object(s,'project'))
        self.run = self.start(patch.object(s,'run',return_value=s.SOURCE))
        self.live = {}
        self.start(patch.object(s,'remote',side_effect=lambda:dict(self.live)))
        self.start(patch.object(s.os,'geteuid',return_value=0))
        s.LEDGER.mkdir(parents=True)
        self.policy = work/'consumers.json'
        self.rules = dict(registry_complete=True,keep=[],movies=[],signals=['L3_extraction'])
        self.put(self.policy,self.rules)
        self.put(pool/'capacity.json',{})
        self.lease = pool/'jobs'/(job+'.json')
        self.put(self.lease,dict(state='ended'))
        self.put(self.root/'work/p01/d57/state.json',dict(source=s.SOURCE,tasks={
            k:dict(state='done') for k in (job,'ship-'+job,'aggregate')}))
        self.signal = 'fresh-0/w55-f/control-0042.npz'
        self.movie = 'fresh-0.mp4'
        self.raw = self.root/'work/w63/jobs'
        self.mp4 = self.raw/self.v/self.movie
        receipt = s.encode(dict(job=job,source_commit=s.SOURCE,status='observed',finished='closed'))
        files = {job:{'receipt.json':receipt,'split.json':b'{}','common/material-0000.npz':b'split',
                      self.signal:b'control','fresh-0/trajectory.npz':b'keep'},
                 self.v:{'receipt.json':b'{}',self.movie:b'movie','fresh-0.pts.npz':b'keep'}}
        assets, tree = [], {}
        for group, rows in files.items():
            h = hashlib.sha256()
            for name in sorted(rows,key=Path):
                p = self.raw/group/name
                p.parent.mkdir(exist_ok=True,parents=True)
                p.write_bytes(rows[name])
                h.update(name.encode()+b'\0'+hashlib.sha256(rows[name]).digest())
            assets.append(self.archive(group,rows))
            tree[group] = dict(sha256=h.hexdigest(),excluded=0)
        common = dict(job=job,ok=True,release=s.URL+'tag/'+s.TAG,source_commit=s.SOURCE,assets=assets,
                      bytes=sum(a['size'] for a in assets),receipt_sha256=s.sha(receipt),
                      reconstruction=dict(files=8,volumes=2))
        self.delivery = self.root/'work/p01/delivery'/(job+'.remote.json')
        digest = self.put(self.delivery,dict(common,inputs=tree))
        s.PINS[job] = self.put(s.PROOFS/('ship-'+job+'-v.json'),dict(
            kind='release',source=s.SOURCE,task='ship-'+job,input_sha256=digest,result=dict(common,delivery_sha256=digest)))

    def command(self, name):
        return s.execute(name,self.root,self.policy)

    def extraction(self,state='done'):
        (s.WORK/'rr5k.npz').write_bytes(b'compact')
        h = self.put(s.WORK/'L3_extraction.json',dict(ok=True,sha256=s.sha(b'compact'),source_files=88,samples=220000))
        self.put(s.WORK/'graph.json',dict(sha=s.SOURCE,hash='frozen',tasks={'L3_extraction':{}}))
        self.put(s.WORK/'state.json',dict(hash='frozen',tasks={'L3_extraction':dict(state=state,sha256=h)}))

    def test_local_index_only(self):
        data = s.ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/sub/index.json'
        self.put(data,dict(records=[dict(assets=list(self.live.values()))]))
        docs = s.release_indexes()
        self.assertTrue(docs['w61']['missing'])
        self.assertEqual(len(docs['w63']['assets']),2)
        self.assertTrue(self.mp4.exists())

    def test_missing_or_changed_consumer_receipt(self):
        self.extraction()
        p = s.WORK/'L3_extraction.json'
        p.unlink()
        with self.assertRaises(OSError):
            self.command('plan')
        self.put(p,dict(ok=False))
        with self.assertRaises(ValueError):
            self.command('plan')

    def test_compact_trace_changed(self):
        self.extraction()
        self.command('plan')
        (s.WORK/'rr5k.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.command('apply')
        self.assertTrue((self.raw/self.j/self.signal).is_file())

    def test_newly_ready_consumer_does_not_expand_apply(self):
        self.assertEqual(self.command('plan')['candidates'],1)
        self.extraction()
        with patch.object(s,'unoccupied'):
            self.assertEqual(self.command('apply')['logical_bytes'],5)
        self.assertTrue((self.raw/self.j/self.signal).is_file())
        self.assertEqual(self.command('plan')['bytes'],7)

    def test_live_reconciliation_and_only_missing_upload(self):
        self.assertEqual(self.command('upload')['restored'],[])
        self.assertFalse(any('upload' in c.args[0] for c in self.run.call_args_list))
        name = next(iter(self.live))
        lost = self.live.pop(name)
        def post(cmd,*args):
            if cmd[0]=='git':
                return s.SOURCE
            self.assertEqual(cmd[:4],[s.GH,'release','upload',s.TAG])
            self.assertEqual('sha256:'+s.sha(Path(cmd[4]).read_bytes()),lost['digest'])
            self.live[name] = dict(lost,id=77)
            raise RuntimeError('response lost')
        self.run.side_effect = post
        self.assertEqual(self.command('upload')['restored'],[name])
        self.assertEqual(self.command('upload')['restored'],[])
        self.assertEqual(self.command('plan')['verified'],2)
        self.assertTrue(self.mp4.exists())

    def test_publication_drift_or_absent_asset(self):
        a = next(iter(self.live.values()))
        for key,value in [('id',9),('size',9),('digest','sha256:'+'0'*64),('state','starter')]:
            with self.subTest(key=key), patch.dict(a,{key:value}),self.assertRaises((ValueError,OSError)):
                self.command('plan')
        self.live.clear()
        with self.assertRaises(ValueError):
            self.command('plan')

    def test_receipt_proof_and_source_drift(self):
        old = self.delivery.read_bytes()
        self.delivery.write_bytes(old+b' ')
        with self.assertRaises(ValueError):
            self.command('plan')
        self.delivery.write_bytes(old)
        self.mp4.write_bytes(b'change')
        with self.assertRaises(ValueError):
            self.command('plan')

    def test_no_registry_and_unsettled_lease(self):
        self.policy.unlink()
        with self.assertRaises(OSError):
            self.command('plan')
        self.put(self.policy,dict(self.rules,registry_complete=False))
        with self.assertRaises(ValueError):
            self.command('plan')
        self.put(self.policy,self.rules)
        self.put(self.lease,dict(state='waiting'))
        with self.assertRaises(ValueError):
            self.command('plan')

    def test_gate_and_keep(self):
        self.assertEqual(self.command('plan')['candidates'],1)
        for state in ('issue','done'):
            self.extraction(state)
            self.assertEqual(self.command('plan')['candidates'],2 if state=='done' else 1)
        self.put(self.policy,dict(self.rules,keep=[self.j,self.v+'/'+self.movie]))
        self.assertEqual(self.command('plan')['candidates'],0)

    def test_link_rejection(self):
        self.command('plan')
        alias = self.root/'other'
        alias.hardlink_to(self.mp4)
        with self.assertRaises(ValueError):
            self.command('apply')
        self.mp4.unlink()
        self.mp4.symlink_to(alias)
        with self.assertRaises(ValueError):
            self.command('plan')
        self.assertTrue(alias.exists())

    def test_no_apply_without_plan_or_after_consumer_change(self):
        with self.assertRaises(OSError):
            self.command('apply')
        self.command('plan')
        self.put(self.policy,dict(self.rules,movies=['review']))
        with self.assertRaises(ValueError):
            self.command('apply')
        self.assertTrue(self.mp4.exists())

    def test_lsof_failure(self):
        self.command('plan')
        with patch.object(s.sp,'run',return_value=subprocess.CompletedProcess([],1,b'',b'')),self.assertRaises(ValueError):
            self.command('apply')
        self.assertTrue(self.mp4.exists())

    @unittest.skipUnless(shutil.which('lsof'),'requires lsof')
    def test_actual_busy_file_then_retire_once(self):
        self.command('plan')
        code = "import sys; f=open(sys.argv[1],'rb'); print('ready',flush=True); sys.stdin.read()"
        with subprocess.Popen([sys.executable,'-B','-c',code,str(self.mp4)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
            self.assertEqual(p.stdout.readline(),b'ready\n')
            with self.assertRaises(ValueError):
                self.command('apply')
            p.communicate()
        self.assertTrue(self.mp4.exists())
        result = self.command('apply')
        self.assertEqual(result['logical_bytes'],5)
        self.assertFalse(self.mp4.exists())
        self.assertTrue((self.raw/self.j/self.signal).is_file())
        self.assertEqual(self.command('plan')['candidates'],0)
        self.assertEqual(self.command('apply')['unlinked'],0)
        self.extraction()
        self.assertEqual(self.command('plan')['candidates'],1)
        self.assertEqual(self.command('apply')['logical_bytes'],7)
        self.assertTrue((self.raw/self.j/'common/material-0000.npz').is_file())
        self.assertTrue((self.raw/self.j/'fresh-0/trajectory.npz').is_file())
        log = [json.loads(x) for x in (s.LEDGER/'retirement.jsonl').read_text().splitlines()]
        self.assertEqual([x['event'] for x in log],['intent','unlinked']*2)

    def test_split_offsets(self):
        with patch.object(s,'LIMIT',4):
            name = self.j+'-'+s.SOURCE[:12]
            rows = s.volume_map(self.j,{'a':dict(bytes=9)},{name+f'-p{i:04d}.tar':1 for i in (1,2,3)})
            self.assertEqual([p['offset'] for p in rows['a']],[0,4,8])
            self.assertEqual([p['bytes'] for p in rows['a']],[4,4,1])
            self.assertEqual(rows['a'][-1]['member'],'job/a.offset-8')


if __name__=='__main__':
    unittest.main()
