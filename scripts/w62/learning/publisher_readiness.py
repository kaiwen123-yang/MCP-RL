"""Attest the source and ownership of the three live W62 E delivery processes."""
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


ROLES = {
    'primary': ('w62.learning.publish', 'publisher.lock', 'w62-e-delivery-'),
    'native': ('w62.learning.native_delivery', 'native-original-sender.lock', 'w62-e-native-original-delivery'),
    'academic': ('w62.learning.academic_delivery', 'academic-original-sender.lock', 'w62-e-academic-original-delivery'),
}
BASE = Path(__file__).resolve().parents[3]
COMMON = ('scripts/publish_s1_w59.py', 'scripts/s1_w57_release_parts.py',
          'scripts/w62/release_volumes.py', 'scripts/w62/learning/publish.py')
DIRECTORY = 'publisher-layout-runtime'


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.writing-'+str(os.getpid()))
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)


def start_ticks(pid):
    return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[19])


def attest(role, job):
    where = job.raw/DIRECTORY
    target_file = where/'target.json'
    target = read(target_file) if target_file.is_file() else {}
    paths = set(target.get('source_sha256', COMMON))
    paths.add('scripts/'+ROLES[role][0].replace('.', '/')+'.py')
    modules = {}
    for module in list(sys.modules.values()):
        origin = getattr(module, '__file__', None)
        if origin:
            modules[os.path.realpath(origin)] = module
    sources = {}
    for relative in sorted(paths):
        path = BASE/relative
        if relative.startswith('scripts/') and str(path) not in modules:
            name = Path(relative).relative_to('scripts').with_suffix('').as_posix().replace('/', '.')
            module = importlib.import_module(name)
            if Path(module.__file__).resolve() != path:
                raise RuntimeError('W62 sender loaded a different module for '+relative)
        sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(at=datetime.now().astimezone().isoformat(), role=role, revision=job.revision,
                  pid=os.getpid(), start_ticks=start_ticks(os.getpid()), working_tree=str(BASE),
                  process_lock=str(job.raw/ROLES[role][1]), source_sha256=sources)
    save(where/(role+'.json'), result)
    return result


def live_role(raw, role, target):
    path = raw/DIRECTORY/(role+'.json')
    if not path.is_file():
        return None
    record = read(path)
    expected = dict(target['source_sha256'])
    expected.update(target['role_files'][role])
    if any(record['source_sha256'].get(f) != v for f,v in expected.items()):
        return None
    pid = record['pid']
    try:
        if record['start_ticks'] != start_ticks(pid):
            return None
        for fd in (Path('/proc')/str(pid)/'fd').iterdir():
            try:
                if Path(os.readlink(fd)) == raw/ROLES[role][1]:
                    if 'FLOCK' in (fd.parent.parent/'fdinfo'/fd.name).read_text():
                        return record
            except FileNotFoundError:
                continue
    except (ProcessLookupError, FileNotFoundError):
        pass
    return None


def current_layout(raw):
    """Return a live three-sender attestation for the installed target, or None."""
    raw = Path(raw).resolve()
    folder = raw/DIRECTORY
    target_path = folder/'target.json'
    complete = folder/'complete.json'
    if not complete.is_file() or not target_path.is_file():
        return None
    target_data = target_path.read_bytes()
    if read(complete)['target_sha256'] != hashlib.sha256(target_data).hexdigest():
        return None
    target = json.loads(target_data)
    roles = {role: live_role(raw, role, target) for role in ROLES}
    if not all(roles.values()):
        return None
    return dict(target=target, roles=roles)
