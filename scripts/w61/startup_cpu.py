"""Count startup CPU already included in the same cgroup admission sample."""
import json
import os
from pathlib import Path


def process_ticks(pid):
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return int(fields[1]), int(fields[19]), int(fields[11]) + int(fields[12])


def startup_ticks(pool, reservations):
    result = {}
    for name in reservations:
        record = json.loads((pool/'jobs'/(name+'.json')).read_bytes())
        if record['state'] != 'running':
            continue
        todo = [(record['pid'], record['owner_pid'])]
        tree = {}
        while todo:
            pid, parent = todo.pop()
            stat = process_ticks(pid)
            if stat is None or stat[0] != parent or pid in tree:
                continue
            tree[pid] = stat
            for children in (Path('/proc')/str(pid)/'task').glob('*/children'):
                try:
                    ids = children.read_text().split()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                todo.extend((int(child), pid) for child in ids)
        if tree:
            result[name] = tree
    return result


def consumed_ticks(before):
    hz = os.sysconf('SC_CLK_TCK')
    result = {}
    for name, processes in before.items():
        ticks = 0
        for pid, snapshot in processes.items():
            current = process_ticks(pid)
            if current is not None and current[:2] == snapshot[:2]:
                # A one-tick deduction for every process gives a lower bound in
                # the outer cgroup window. Newly born/exited processes earn no credit.
                ticks += max(0, current[2] - snapshot[2] - 1)
        if ticks:
            result[name] = ticks / hz
    return result

