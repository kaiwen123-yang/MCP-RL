from . import study_audit as a,verify_published as v
from .common import ROOT
import io,unittest,tarfile,tempfile,json,hashlib
from pathlib import Path


class RecordedJobs(unittest.TestCase):
    def test_conservative_overlap(self):
        q=a.simultaneous([(0,5),(2,4),(4,8),(8,10),(90,90)])
        self.assertEqual(q['peak_lower_bound'],2)
        self.assertEqual(q['seconds_by_workers'],{'1':7,'2':1})
        self.assertEqual(a.simultaneous([])['peak_lower_bound'],0)
        self.assertEqual(a.simultaneous([(0,6)]*7)['at_least_six_s'],5)

    def test_flags(self):
        row=dict(kill_on_conversation_end=False,deadline=None,wall_deadline_enabled=False)
        a.unbounded(row)
        for key,value in [('deadline',7),('wall_deadline_enabled',True),('kill_on_conversation_end',True)]:
            with self.assertRaises(ValueError):a.unbounded(dict(row,**{key:value}))
        with self.assertRaises(ValueError):a.unbounded({})

    def test_stream(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'work')as d:
            p=Path(d)
            files=[p/'a.json',p/'b.npz',p/'c.txt']
            for f,value in zip(files,[b'{}',bytes(range(256))*64,b'']):f.write_bytes(value)
            base=io.BytesIO()
            # Hand-build a tar in memory as an independent reference for the digest-only stream.
            members=[]
            with tarfile.open(fileobj=base,mode='w')as archive:
                for f in files:
                    name=f.relative_to(v.BASE).as_posix()
                    data=f.read_bytes();entry=tarfile.TarInfo(name);entry.mode=0o600;entry.size=len(data)
                    archive.addfile(entry,io.BytesIO(data))
                    members.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
                payload=json.dumps(members,sort_keys=True).encode()
                entry=tarfile.TarInfo('members.json');entry.size=len(payload);archive.addfile(entry,io.BytesIO(payload))
            data=base.getvalue()
            self.assertEqual(v.pack(files),(len(data),hashlib.sha256(data).hexdigest(),3))
            s=v.signature(files)
            files[-1].write_bytes(b'x')
            self.assertNotEqual(s,v.signature(files))
            self.assertNotEqual(v.pack(files)[1],hashlib.sha256(data).hexdigest())
            fp=p/'soft';fp.symlink_to(files[0])
            with self.assertRaises(ValueError):v.signature([fp])
