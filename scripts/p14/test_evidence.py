from pathlib import Path
from tempfile import TemporaryDirectory
from p10.reclaim import control_evidence
from .common import sha,W
import unittest
class Evidence(unittest.TestCase):
    def test_compact_and_legacy(self):
        with TemporaryDirectory(dir=W)as tmp:
            root=Path(tmp);f=root/'data.json';f.write_text('{}')
            r=dict(group='control',digest=sha(f))
            self.assertFalse(control_evidence(root,r,'P04-dev-PX13D-'))
            self.assertTrue(control_evidence(root,r,'P04-dev-PX14N-'))
            f.write_text('[]')
            self.assertFalse(control_evidence(root,r,'P04-dev-PX14N-'))
            (root/'control.json').write_text('{}')
            self.assertTrue(control_evidence(root,r,'P04-dev-PX13D-'))
            self.assertFalse(control_evidence(root,dict(r,group='fit'),'P04-dev-PX14N-'))
