"""Regression at the P14 runner -> p10.worker seam. No leases or output files."""
from unittest import TestCase,main
from unittest.mock import patch
from . import a,b
from .common import read,BASE
from . import motion,branches

class Contract(TestCase):
    def verify(self,out,row,actual):
        self.assertTrue(out['status'] and out.get('positions',0)==row['positions'],'registered denominator')
        self.assertEqual(out['physical'],actual)

    def test_completed_01(self):
        row=a.build()[a.PREFIX+'control-00-0']
        with patch.object(motion,'continuous',return_value=dict(status='compared',physical=3)):
            self.verify(a.run(None,row,None),row,3)

    def test_denied_entry(self):
        row=a.build()[a.PREFIX+'control-00-0']
        with patch.object(motion,'continuous',return_value=dict(status='no_entry',physical=0)):
            self.verify(a.run(None,row,None),row,0)

    def test_incomplete(self):
        row=a.build()[a.PREFIX+'control-00-0']
        with patch.object(motion,'continuous',return_value=dict(status='compared',physical=2)):
            with self.assertRaises(ValueError):a.run(None,row,None)

    def test_all_pilots(self):
        for row in b.build().values():
            if row['kind']!='control':continue
            for count in (0,row['positions']):
                result=dict(status='compared' if count else 'no_entry',physical=count)
                with patch.object(branches,'execute',return_value=result):
                    self.verify(b.run_pilot(None,row),row,count)

    def test_replay_if_present(self):
        if not (b.AR/'P14A/status.json').exists():self.skipTest('A not mounted')
        for key,row in a.build().items():
            path=b.AR/key/'control.json'
            if not path.exists():continue
            old=read(path)
            with patch.object(motion,'continuous',return_value=old):
                self.verify(a.run(None,row,None),row,old['physical'])

if __name__=='__main__':main()
