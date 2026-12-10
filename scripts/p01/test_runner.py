"""Only P01 failure isolation, identity, digest and schedule tests. No site or network."""
import unittest, sys, json, tempfile, contextlib, io, fcntl
from pathlib import Path
from p01.runner import Task, plan, sequence, read
from p01.protocol import check, DATA, sha
from p01 import journal


class Run(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        self.cmd = [sys.executable,'-c','print(\'{"ok":true}\')']

    def runjobs(self,tasks,src='0'*40):
        with contextlib.redirect_stdout(io.StringIO()):
            return sequence(tasks,self.path,src)

    def test_bad_payload_and_independent_sibling(self):
        tasks = {'bad':Task([sys.executable,'-c','print(\'{"ok":false}\')']),
                 'child':Task(self.cmd,('bad',)),'independent':Task(self.cmd),
                 'summary':Task(self.cmd,('bad','independent'),barrier=True)}
        self.assertFalse(self.runjobs(tasks)['ok'])
        self.assertEqual({k:v['state'] for k,v in read(self.path/'state.json')['tasks'].items()},
                         dict(bad='error',child='blocked',independent='done',summary='done'))

    def test_retry_only_missing_output(self):
        flag = self.path/'ok'
        tasks = {'work':Task(self.cmd),
                 'retry':Task([sys.executable,'-c',f"import os;assert os.path.exists('{flag}');"+self.cmd[-1]],('work',))}
        self.assertFalse(self.runjobs(tasks)['ok'])
        flag.touch()
        self.assertEqual(self.runjobs(tasks)['peak_new_processes'],1)
        self.assertEqual(self.runjobs(tasks)['peak_new_processes'],0)

    def test_ambiguous_no_reissue(self):
        flag = self.path/'calls'
        k = 'p01-v1-ambiguous-sandbox'
        tasks = {k:Task([sys.executable,'-c',f"open('{flag}','a').write('x');exit(1)"],kind='physical')}
        self.assertFalse(self.runjobs(tasks)['ok'])
        self.assertFalse(self.runjobs(tasks)['ok'])
        self.assertEqual(flag.read_text(),'x')

    def test_lock_and_digest(self):
        tasks = {'one':Task(self.cmd)}
        with (self.path/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            with self.assertRaises(RuntimeError):
                self.runjobs(tasks)
        self.runjobs(tasks)
        with self.assertRaises(ValueError):
            self.runjobs(tasks,src='1'*40)
        (self.path/'out/one.json').write_text('{}')
        with self.assertRaises(ValueError):
            self.runjobs(tasks)

    def test_cycle(self):
        with self.assertRaises(ValueError):
            self.runjobs({'a':Task(self.cmd,('a',))})

    def test_d57_budget(self):
        tasks = plan('d57',self.path)
        self.assertEqual(set(tasks),journal.TASKS-{f'bed-{n}' for n in range(3201,3209)})
        self.assertEqual({k:tuple(v['arms']) for k,v in check()['cases'].items()},journal.CASES)
        self.assertEqual(sum(len(v)*2 for v in journal.CASES.values()),22)
        self.assertEqual(sum(t.kind=='physical' for t in tasks.values()),4)
        self.assertEqual(sum(t.kind=='publish' for t in tasks.values()),4)
        self.assertEqual(tasks['gpu'].deps,('model',))

    def test_public_results(self):
        for name in ('value','views','boundary','model','gpu','panel'):
            row = check() if name=='panel' else read(DATA/(('shuffle' if name=='gpu' else name)+'.json'))
            row['note'] = 'secret-not-for-journal'
            row = journal.public(row)
            self.assertNotIn('secret',json.dumps(row))
            self.assertTrue(journal.metrics(name,row))

    def test_beds(self):
        here = Path(__file__).parent
        for x,y in [('pilot','grains'),('wall','wall'),('release','release')]:
            self.assertEqual(read(DATA/(x+'.json'))['source_sha256'],sha(here/(y+'.py')))
        for p in (DATA/'beds').glob('*.json'):
            self.assertEqual(read(p)['script_sha256'],sha(here/'bed.py'))
        self.assertEqual(sum(x['actual_steps'] for x in map(read,(DATA/'beds').glob('*.json'))),162240)


if __name__=='__main__':
    unittest.main()
