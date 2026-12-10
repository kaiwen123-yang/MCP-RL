"""Read-only local metadata inventory for ONE explicit S1 root (Python 3.10+).

Examples
  python -B inventory_s1.py --site H --root "H:\\MPC+RL"
  python -B inventory_s1.py --site D57 --root /root/autodl-tmp/MCP-RL-w63
Use --jsonl only for onsite analysis. Paths may contain private names.
No content reads, hashes, archives, process control, uploads, or deletions.
Use a stable tree. This is not an atomic snapshot, recovery proof or deletion list.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import stat
import sys

REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
POSIX_FD = os.name == "posix" and hasattr(os, "O_NOFOLLOW") and os.scandir in os.supports_fd


def linked(s):
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s, "st_file_attributes", 0) & REPARSE)


def emit(record):
    print(json.dumps(record, ensure_ascii=True, separators=(",", ":")))


def windows_size():
    """Ask the filesystem for allocation metadata without reading file contents."""
    import ctypes as ct
    from ctypes import wintypes as w

    class Info(ct.Structure):
        _fields_ = [("allocation", ct.c_longlong), ("end", ct.c_longlong),
                    ("links", w.DWORD), ("pending", ct.c_ubyte), ("directory", ct.c_ubyte)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [w.HANDLE, ct.c_int, w.LPVOID, w.DWORD]
    query.restype = w.BOOL
    close = kernel.CloseHandle
    close.argtypes = [w.HANDLE]
    close.restype = w.BOOL

    def allocation(path, s):
        # Zero requested data access, share read/write/delete, OPEN_EXISTING, OPEN_REPARSE_POINT.
        handle = create(str(path), 0, 7, None, 3, 0x00200000, None)
        if handle == w.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            info = Info()
            if not query(handle, 1, ct.byref(info), ct.sizeof(info)):
                raise ct.WinError(ct.get_last_error())
            if info.end != s.st_size or info.directory or info.pending or info.allocation < 0:
                raise OSError("unstable allocation metadata")
            return info.allocation
        finally:
            close(handle)
    return allocation


def validate(raw, site):
    p = Path(raw)
    if not p.is_absolute() or ".." in p.parts:
        raise ValueError("Use one absolute project path without '..'.")
    if site == "H":
        if os.name != "nt" or p != Path("H:/MPC+RL"):
            raise ValueError("H requires Windows and exactly H:\\MPC+RL.")
    elif os.name != "posix" or not (p.name == "MCP-RL" or p.name.startswith("MCP-RL-")):
        raise ValueError("D57 requires an explicit Linux MCP-RL or MCP-RL-* project root.")
    for part in [*reversed(p.parents), p]:
        s = part.lstat()
        if linked(s) or not stat.S_ISDIR(s.st_mode):
            raise ValueError("Root or ancestor is linked, reparse or not a directory.")
    return p, s


def scan(root, initial, site, detailed=False):
    count = Counter()
    catalogs, errors = [], []
    multi = {}
    alloc = windows_size() if os.name == "nt" else lambda p, s: s.st_blocks * 512

    def problem(rel, exc):
        count["errors"] += 1
        item = dict(kind="error", path=rel, error=type(exc).__name__, errno=getattr(exc, "errno", None))
        if len(errors) < 20:
            errors.append(item)
        if detailed:
            emit(item)

    def walk(folder, expected, parent=None):
        fd = None
        try:
            if POSIX_FD:
                fd = os.open(folder if parent is None else folder.name,
                             os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                actual = os.fstat(fd)
            else:
                actual = folder.lstat()
            if linked(actual) or not os.path.samestat(actual, expected) or actual.st_dev != initial.st_dev:
                raise OSError("directory changed")
            count["directories"] += 1
            with os.scandir(fd if fd is not None else folder) as children:
                for e in children:
                    path = folder / e.name
                    rel = path.relative_to(root).as_posix()
                    try:
                        s = os.stat(e.name, dir_fd=fd, follow_symlinks=False) if fd is not None else path.lstat()
                        if linked(s):
                            kind = "skipped_link_or_reparse"
                        elif s.st_dev != initial.st_dev or (stat.S_ISDIR(s.st_mode) and os.path.ismount(path)):
                            kind = "skipped_mount_or_device"
                        elif stat.S_ISDIR(s.st_mode):
                            walk(path, s, fd)
                            continue
                        elif not stat.S_ISREG(s.st_mode):
                            kind = "skipped_special"
                        else:
                            count["regular_paths"] += 1
                            count["logical_path_bytes"] += s.st_size
                            ident = (s.st_dev, s.st_ino)
                            is_multi = s.st_nlink > 1
                            duplicate = False
                            if is_multi:
                                count["hardlinked_paths"] += 1
                                if s.st_ino:
                                    duplicate = ident in multi
                                    multi.setdefault(ident, [0, s.st_nlink])[0] += 1
                                else:
                                    count["unknown_hardlink_identity_paths"] += 1
                            if e.name.casefold() == "archive-index.sqlite":
                                catalogs.append(rel)
                            size = None
                            if duplicate:
                                count["duplicate_hardlink_paths"] += 1
                            else:
                                count["counted_file_objects"] += 1
                                count["logical_object_bytes"] += s.st_size
                                try:
                                    size = alloc(path, s)
                                    count["known_allocated_object_bytes"] += size
                                except (OSError, AttributeError) as exc:
                                    count["allocation_unknown_objects"] += 1
                                    problem(rel, exc)
                            if detailed:
                                emit(dict(kind="regular", path=rel, bytes=s.st_size, mtime_ns=s.st_mtime_ns,
                                          dev=s.st_dev, ino=s.st_ino, nlink=s.st_nlink,
                                          already_counted=duplicate, allocated_first_only=size))
                            continue
                        count[kind] += 1
                        if detailed:
                            emit(dict(kind=kind, path=rel))
                    except OSError as exc:
                        problem(rel, exc)
        except OSError as exc:
            problem(folder.relative_to(root).as_posix(), exc)
        finally:
            if fd is not None:
                os.close(fd)

    walk(root, initial)
    count["hardlink_groups"] = len(multi)
    count["groups_with_unseen_links"] = sum(n < total for n, total in multi.values())
    for k in ("errors", "regular_paths", "logical_path_bytes", "logical_object_bytes",
              "known_allocated_object_bytes", "allocation_unknown_objects", "duplicate_hardlink_paths",
              "hardlinked_paths", "skipped_link_or_reparse", "skipped_mount_or_device", "skipped_special"):
        count.setdefault(k, 0)
    return dict(kind="summary", site=site, root=str(root), counts=dict(count), catalog_paths=sorted(catalogs),
                first_errors=errors, checks_not_performed=["references", "locks", "active jobs", "remote recovery",
                "hashes", "volume identity", "catalog contents", "GPU memory"], deletion_authorized_by_report=False,
                scope="Local metadata only. Regular-file allocation excludes directories, may share extents and is not reclaimable space. Hardlinks deduplicated within this root if identifiable. Not an atomic snapshot.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=["H", "D57"], required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--jsonl", action="store_true", help="Print local-only relative paths before summary.")
    args = parser.parse_args()
    try:
        root, s = validate(args.root, args.site)
        report = scan(root, s, args.site, args.jsonl)
    except (ValueError, OSError) as exc:
        emit(dict(kind="error", error=str(exc), deletion_authorized_by_report=False))
        return 2
    emit(report)
    return 1 if report["counts"]["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
