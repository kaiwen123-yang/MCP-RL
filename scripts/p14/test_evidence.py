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
    def test_controller_identity_without_worker_environment(self):
        from unittest.mock import patch
        import os,json
        from . import q,z
        with TemporaryDirectory(dir=W)as tmp:
            d=Path(tmp);rev='a'*40
            (d/'boundary.json').write_text(json.dumps(dict(source=rev)))
            with patch.object(q,'D',d),patch.object(z,'D',d),patch.object(q,'verified',return_value={'ok':True})as readback,patch.dict(os.environ,{},clear=True):
                for module in (q,z):
                    self.assertTrue(module.local('existing')['ok'])
                    self.assertEqual(readback.call_args.args[-1],rev)
