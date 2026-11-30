"""Start the H source policy from a fixed Git revision after the preceding live batch closes."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve()
CONTROL=HERE.parents[3]
CTL=Path('/root/autodl-tmp/.mcp-rl-w62-closed-20261130')
FILES=('closed.py','raw_policy.py','owner_members.py','disturbance_closure.py')


def main(revision,previous):
    commit=subprocess.check_output(['git','rev-parse',revision+'^{commit}'],cwd=CONTROL,text=True).strip()
    snapshot=CTL/'runtimes'/commit
    snapshot.mkdir(parents=True,exist_ok=True)
    sources={name:'scripts/w62/storage/'+name for name in FILES}
    sources['release_volume_identity.py']='scripts/w62/release_volumes.py'
    for name,source in sources.items():
        data=subprocess.check_output(['git','show',commit+':'+source],cwd=CONTROL)
        file=snapshot/name
        if file.exists():
            if file.read_bytes()!=data:raise ValueError('Archive policy snapshot differs from its registered Git revision')
        else:file.write_bytes(data)
    if previous:
        old=Path('/proc')/str(previous)
        # The transfer/retirement worker owns its existing immutable batch through both acknowledgements.
        while any(not (p/'H-client-final.json').is_file() for p in CTL.glob('batch-*')):time.sleep(1)
        def active():
            try:state=(old/'stat').read_text().rsplit(')',1)[1].split()[0]
            except FileNotFoundError:return False
            return state not in ('Z','X')
        if active():
            args=(old/'cmdline').read_bytes().split(b'\0')
            scripts=[Path(os.fsdecode(x)) for x in args if x.endswith(b'/closed.py')]
            if len(scripts)!=1 or (old/'cwd').resolve()!=CONTROL:raise ValueError('Archive selector identity changed')
            source=scripts[0] if scripts[0].is_absolute() else CONTROL/scripts[0]
            if source!=HERE.parent/'closed.py' and not source.is_relative_to(CTL/'runtimes'):raise ValueError('Different worker owns this PID')
            os.kill(previous,signal.SIGTERM)
            while active():time.sleep(.2)
    os.chdir(CONTROL)
    os.execv(sys.executable,[sys.executable,'-u',str(snapshot/'closed.py')])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('revision')
    p.add_argument('--previous-selector',type=int)
    a=p.parse_args();main(a.revision,a.previous_selector)
