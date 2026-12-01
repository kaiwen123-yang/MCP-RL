"""Roll only W62 E administrative senders at a completed release-label boundary."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from w62.learning.publisher_readiness import BASE, COMMON, DIRECTORY, ROLES, live_role, read, save, start_ticks


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def tmux_session(role, revision):
    name = ROLES[role][2]
    return name+revision if role == 'primary' else name


def pane(session):
    command = ['tmux', 'list-panes', '-t', '='+session, '-F', '#{pane_pid}']
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        return None
    [pid] = result.stdout.splitlines()
    return int(pid)


def owner(pid, role, revision):
    proc = Path('/proc')/str(pid)
    args = [os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
    module = ROLES[role][0]
    if (proc/'cwd').resolve() != BASE or '-m' not in args or args[args.index('-m')+1:] != [module, revision]:
        raise RuntimeError('Unexpected administrative pane owner: '+str(pid))
    return proc


def children(proc):
    for thread in (proc/'task').iterdir():
        try:
            pids = (thread/'children').read_text().split()
        except FileNotFoundError:
            continue
        for pid in pids:
            child = Path('/proc')/pid
            if pstate(child) not in (None,'Z','X'):
                yield child


def committing(child):
    try:
        args = (child/'cmdline').read_bytes().split(b'\0')
        return ((child/'cwd').resolve()==BASE and len(args)>1 and
                args[0].split(b'/')[-1]==b'git' and args[1] in (b'add',b'diff',b'commit'))
    except FileNotFoundError:
        return False


def boundaries(proc, allow_commit=False):
    """Measure any open release label, staging object, child or unsaved data descriptor."""
    labels = set()
    busy = False
    for fd in (proc/'fd').iterdir():
        try:
            dest = os.readlink(fd)
            if '/release-volumes/labels/' in dest:
                labels.add(dest)
            elif ('/release-volumes/names/' in dest or '/release-volumes/capacity/' in dest or
                  '/w59-parts-' in dest or dest.endswith(('.zip','.npz','.mp4','.pending','.writing','.tmp','.new'))):
                busy = True
            elif dest.endswith('.json'):
                flags = next(v for v in (proc/'fdinfo'/fd.name).read_text().splitlines() if v.startswith('flags:'))
                busy = busy or (int(flags.split()[1],8) & os.O_ACCMODE) != os.O_RDONLY
        except FileNotFoundError:
            continue
    if not labels and not busy:
        busy = any(not (allow_commit and committing(child)) for child in children(proc))
    return labels, busy


def pstate(proc):
    try:
        return (proc/'stat').read_text().rsplit(')',1)[1].split()[0]
    except FileNotFoundError:
        return None


def launch(role, revision, session):
    logs = dict(primary=f'e-delivery-{revision}', native='e-native-original-delivery', academic='e-academic-original-delivery')
    nice = '' if role == 'primary' else 'nice -n 4 '
    command = (f'source scripts/w62/learning/env.sh && exec {nice}python -u -m {ROLES[role][0]} '
               f'{shlex.quote(revision)} >> work/w62/{logs[role]}.log 2>&1')
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(BASE),command],check=True)


def handover(raw, role, revision, target):
    session = tmux_session(role, revision)
    event = raw/DIRECTORY/(role+'-handover.json')
    last_label = None
    launched_pid = None
    original_pid = pane(session)
    while True:
        actual = live_role(raw, role, target)
        if actual:
            save(event,dict(role=role,previous_pid=original_pid,current_pid=actual['pid'],at=stamp(),last_label=last_label,
                            active_payloads_at_handoff=0,status='loaded'))
            return actual
        pid = pane(session)
        if pid is None:
            if launched_pid is not None:
                raise RuntimeError(f'{role} exited before attesting; inspect its real delivery log')
            launch(role, revision, session)
            launched_pid = pane(session)
            time.sleep(.5)
            continue
        if pid == launched_pid:
            time.sleep(.5)
            continue
        proc = owner(pid, role, revision)
        tick = start_ticks(pid)
        labels, busy = boundaries(proc, allow_commit=True)
        if labels:
            last_label = sorted(labels)[0]
        slept = (proc/'wchan').read_text().strip() in ('hrtimer_nanosleep','do_nanosleep')
        if labels or busy or not (slept or last_label):
            time.sleep(.12)
            continue
        os.kill(pid,signal.SIGSTOP)
        retired = False
        try:
            while pstate(proc) not in ('T','t','Z',None):
                time.sleep(.02)
            if pstate(proc) in (None,'Z'):
                continue
            owner(pid,role,revision)
            if live_role(raw, role, target):
                continue
            labels,busy = boundaries(proc, allow_commit=True)
            if not (labels or busy):
                # The administrative parent is suspended after releasing its label.
                # Let a Git child already committing that receipt finish naturally.
                while any(committing(child) for child in children(proc)):
                    time.sleep(.05)
                labels,busy = boundaries(proc)
            if labels or busy or start_ticks(pid) != tick:
                continue
            save(event,dict(role=role,previous_pid=pid,start_ticks=tick,at=stamp(),last_label=last_label,
                            active_payloads_at_handoff=0,status='restarting_released_administrator'))
            os.kill(pid,signal.SIGTERM)
            retired = True
        finally:
            if pstate(proc) not in (None,'Z'):
                os.kill(pid,signal.SIGCONT)
        if retired:
            while pane(session) == pid:
                time.sleep(.1)


def main(revision, extra):
    raw=BASE/'work/w62/snapshots'/revision/'work/w62/learning/w62-e-b0-execution-v1'
    folder=raw/DIRECTORY
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'cutover.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=BASE,text=True).strip()
        def committed_hash(path):
            data=subprocess.check_output(['git','show',commit+':'+path],cwd=BASE)
            if data!=(BASE/path).read_bytes():
                raise ValueError('Layout source not committed: '+path)
            return hashlib.sha256(data).hexdigest()
        common = sorted(set(COMMON) | set(extra) | {'scripts/w62/learning/publisher_readiness.py'})
        target=dict(commit=commit,revision=revision,source_sha256={s:committed_hash(s) for s in common},role_files={})
        for role,(module,_,_) in ROLES.items():
            source='scripts/'+module.replace('.','/')+'.py'
            target['role_files'][role]={source:committed_hash(source)}
        target_file=folder/'target.json'
        if target_file.is_file():
            old=read(target_file)
            if all(old.get(k)==target[k] for k in ('revision','source_sha256','role_files')):
                target=old
        save(target_file,target)
        with ThreadPoolExecutor(len(ROLES)) as pool:
            jobs={role:pool.submit(handover,raw,role,revision,target) for role in ROLES}
            verified={role:future.result() for role,future in jobs.items()}
        final=dict(at=stamp(),target_sha256=hashlib.sha256(target_file.read_bytes()).hexdigest(),
                   source_commit=commit,roles=verified)
        save(folder/'complete.json',final)
        print(final['at'],commit,{role:v['pid'] for role,v in verified.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('revision')
    parser.add_argument('--source',action='append',default=[])
    args=parser.parse_args()
    main(args.revision,args.source)
