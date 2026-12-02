"""Send newly claimed W62 originals via the D57-local proxy, keeping normal per-name verification."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import quote

from w62 import release_volumes as base
from w62.learning.parallel_final_delivery import closed_cases
from w62.learning.publish import Publisher, delivery, read


class D57AssetRoute:
    def __getattr__(self, name):
        return getattr(base,name)

    def publish_file(self, path, name=None):
        path=Path(path)
        name=name or path.name
        if Path(name).name!=name or not name.startswith('w62-E-'):
            raise ValueError('Expected a registered W62 E asset name')
        size=path.stat().st_size
        if size>=2**31:
            raise ValueError('GitHub single-asset size exceeded')
        digest=base.digest(path)
        claim=base.WORK/'claims'/(base.name_key(name)+'.json')
        with base.lock('names',name) as owner:
            if not claim.exists() and not base.other_native_upload(name):
                known,volume=base.reserve(name,size,digest)
                if known is None:
                    endpoint=f"https://uploads.github.com/{base.API}/releases/{volume['id']}/assets?name={quote(name,safe='')}"
                    start=time.monotonic()
                    result=base.network('clash',['api','--method','POST',endpoint,'-H','Content-Type: application/octet-stream',
                                         '--input',path,'--jq',base.ASSET_FIELDS],(owner.fileno(),))
                    if not result.returncode:
                        posted=json.loads(result.stdout)
                        actual=base.get(f"{base.API}/releases/assets/{posted['id']}",'--jq',base.ASSET_FIELDS)
                        verified=base.uploaded(actual,volume,name,size,digest)
                        base.remember(actual,volume)
                        claim.unlink(missing_ok=True)
                        verified.update(transfer_route='clash',clash_post_and_readback_s=time.monotonic()-start)
                        print('verified proxy upload',verified['asset_id'],size,verified['clash_post_and_readback_s'],flush=True)
                        return verified
                    print('proxy transport did not acknowledge',name,result.stderr[-180:],flush=True)
        # The established recovery path queries the exact remote identity, including
        # an upload that was accepted while its HTTP response was interrupted.
        return base.publish_file(path,name)


class Sender(Publisher):
    def publish(self,label,items,video=None):
        identity=f'w62-E-{self.revision}-{label}'
        receipt=self.dest/'delivery'/(identity+'.json')
        lock=base.WORK/'labels'/(base.name_key(identity)+'.lock')
        with lock.open('a+b') as owner:
            try:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return False
            if receipt.is_file() and read(receipt)['status']=='verified':
                return False
            print('claimed',identity,flush=True)
            delivery.publish_parts(identity,items,video,D57AssetRoute())
        self.commit(label+' verified on D57')
        return True


def main(revision):
    worker=Sender(revision)
    if (worker.raw/'proxy-first-withdrawn.json').exists():
        return
    with (worker.raw/'d57-proxy-final-sender.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('D57-local sender',os.getpid(),datetime.now().astimezone().isoformat(),flush=True)
        while True:
            try:
                if closed_cases(worker,4):continue
            except base.TransportFailure as exc:
                print('network interrupted',str(exc),flush=True)
            outcome=worker.dest/'outcome.json'
            if outcome.exists() and read(outcome)['status'] in ('settled','settled_with_training_blockers'):
                return
            time.sleep(15)


if __name__=='__main__':
    main(sys.argv[1])

