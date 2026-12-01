"""Shortlist exact historical H catalog lookups using fingerprints of immutable SHA tables."""
from array import array
from bisect import bisect_left
from pathlib import Path
import sqlite3
import sys


MASTER = 'migration-20261130-w62-closed'
LEGACY = ['migration-20261128-w61-cold', 'migration-20261128-w61-legacy-solves',
          'migration-20261128-w59-process', 'migration-20261127-process', 'migration-20261127-sealed-process',
          'migration-20261126-process', 'migration-20261125-w58-process', 'migration-20261124-process',
          'migration-20261123', 'migration-20261122']


def possible_hashes(source, path, needed):
    """Matches still require a full SHA, byte length and H readback in the receiver."""
    stat = path.stat()
    name = path.parent.name
    store = path.parents[1]/MASTER/'historical-sha-prefixes.sqlite'
    with sqlite3.connect(store, timeout=60) as index:
        index.execute('CREATE TABLE IF NOT EXISTS catalogs(name TEXT PRIMARY KEY, bytes INTEGER, mtime INTEGER, prefixes BLOB)')
        row = index.execute('SELECT prefixes FROM catalogs WHERE name=? AND bytes=? AND mtime=?',
                            (name, stat.st_size, stat.st_mtime_ns)).fetchone()
        values = array('Q')
        if row is None:
            # Only read the signature column, leaving existing archive payloads untouched.
            query = ('SELECT sha256 FROM contents' if name == 'migration-20261122'
                     else 'SELECT h FROM objects ORDER BY h')
            values.extend(sorted(int(h[:16], 16) for h, in source.execute(query)
                                 if isinstance(h, str) and len(h) == 64))
            if sys.byteorder != 'little':
                values.byteswap()
            index.execute('INSERT OR REPLACE INTO catalogs VALUES(?,?,?,?)',
                          (name, stat.st_size, stat.st_mtime_ns, values.tobytes()))
            if sys.byteorder != 'little':
                values.byteswap()
        else:
            values.frombytes(row[0])
            if sys.byteorder != 'little':
                values.byteswap()
    shortlist = []
    for h in needed:
        prefix = int(h[:16], 16)
        position = bisect_left(values, prefix)
        if position < len(values) and values[position] == prefix:
            shortlist.append(h)
    return shortlist


def warm(catalog):
    recent = sorted(p.name for p in catalog.glob('migration-20261130-*') if (p/'final.json').is_file())
    for name in recent + LEGACY:
        path = catalog/name/'archive-index.sqlite'
        if path.is_file():
            with sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True) as source:
                possible_hashes(source, path, ())
    print('Indexed catalogs', len(recent) + len(LEGACY), flush=True)


if __name__ == '__main__':
    warm(Path(sys.argv[1]))
