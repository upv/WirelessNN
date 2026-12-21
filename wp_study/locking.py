"""Exclusive writer markers compatible with legacy O_EXCL writers.

Acquisition is strict by default. Explicit opt-in local recovery is serialized
separately and requires a complete identity plus evidence of death.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import logging
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import socket
import stat
import threading
import uuid
import warnings

PROTOCOL = 'wp-study-writer-v2'
LOCAL_FILESYSTEMS = {'ext4', 'xfs', 'btrfs', 'tmpfs'}
_CRITICAL_DEPTH = 0
_PENDING_SIGNAL = None
_RECOVER_DEAD_LOCAL = ContextVar("recover_dead_local", default=False)
_LOG = logging.getLogger(__name__)


def _text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _start_ticks(pid):
    # comm can contain spaces and parentheses; field 22 follows the last ')'.
    text = Path(f'/proc/{pid}/stat').read_text()
    return text[text.rindex(')') + 2:].split()[19]


def _host_identity():
    machine = _text('/etc/machine-id')
    try:
        namespace = os.readlink('/proc/self/ns/pid')
        if os.readlink('/proc/self') != str(os.getpid()):
            namespace = None  # procfs must represent this process namespace.
    except OSError:
        namespace = None
    return dict(hostname=socket.gethostname(), boot_id=_text('/proc/sys/kernel/random/boot_id'),
                machine_id_sha256=hashlib.sha256(machine.encode()).hexdigest() if machine else None,
                pid_namespace=namespace)


def owner_metadata():
    try:
        ticks = _start_ticks(os.getpid())
    except (OSError, ValueError, IndexError):
        ticks = None
    return dict(protocol=PROTOCOL, owner_id=str(uuid.uuid4()), pid=os.getpid(),
                acquired_at=datetime.now(timezone.utc).isoformat(),
                process_start_ticks=ticks, **_host_identity())


@contextmanager
def _blocked_signals():
    global _CRITICAL_DEPTH, _PENDING_SIGNAL
    if not hasattr(signal, 'pthread_sigmask'):
        raise RuntimeError('Safe writer locking requires POSIX signal masking')
    # Python may dispatch a pending handler delivered through another native
    # thread even while the main thread blocks the OS signal. Defer that too.
    _CRITICAL_DEPTH += 1
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    try:
        yield
    finally:
        _CRITICAL_DEPTH -= 1
        try:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        finally:
            if _CRITICAL_DEPTH == 0 and _PENDING_SIGNAL is not None:
                pending, _PENDING_SIGNAL = _PENDING_SIGNAL, None
                _interrupted(pending, None)


def _interrupted(signum, frame):
    global _PENDING_SIGNAL
    if _CRITICAL_DEPTH:
        if _PENDING_SIGNAL != signal.SIGTERM:
            _PENDING_SIGNAL = signum
        return
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


def _same_inode(path, fd):
    try:
        current, held = path.lstat(), os.fstat(fd)
        return (current.st_dev, current.st_ino) == (held.st_dev, held.st_ino)
    except FileNotFoundError:
        return False


@contextmanager
def _marker(path):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Writer locks must be acquired on the main Python thread')
    fd = None
    previous = {}
    complete = False
    data = b''
    try:
        with _blocked_signals():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, _interrupted)
            # Keep the legacy rendezvous path and atomic create semantics.
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        metadata = owner_metadata()
        data = (json.dumps(metadata, sort_keys=True) + '\n').encode()
        offset = 0
        while offset < len(data):
            count = os.write(fd, data[offset:])
            if not count:
                raise OSError('Incomplete owner metadata write')
            offset += count
        os.fsync(fd)
        complete = True
        yield metadata
    finally:
        with _blocked_signals():
            try:
                if fd is not None:
                    # No other cooperating writer can replace our inode while it exists.
                    # Refuse cleanup if an external actor violated that invariant.
                    if _same_inode(path, fd) and (not complete or os.pread(fd, len(data)+1, 0) == data):
                        path.unlink()
                    else:
                        warnings.warn(f'Writer marker changed externally; left untouched: {path}', RuntimeWarning)
            finally:
                if fd is not None:
                    os.close(fd)
                for sig, handler in previous.items():
                    signal.signal(sig, handler)


@contextmanager
def recovery_policy(enabled=False):
    """Explicit, scoped IDE opt-in; CLI and library callers remain strict by default."""
    if type(enabled) is not bool:
        raise ValueError('Recovery policy must be a boolean')
    token = _RECOVER_DEAD_LOCAL.set(enabled)
    try:
        yield
    finally:
        _RECOVER_DEAD_LOCAL.reset(token)


@contextmanager
def lock(root, *, recover_dead_local=None):
    """Acquire normally; opt-in permits one verified local recovery and one retry."""
    enabled = _RECOVER_DEAD_LOCAL.get() if recover_dead_local is None else recover_dead_local
    if type(enabled) is not bool:
        raise ValueError('recover_dead_local must be a boolean')
    path = Path(root) / '.writer.lock'
    # Catch acquisition failures only, never exceptions from the protected work.
    with ExitStack() as stack:
        try:
            owner = stack.enter_context(_marker(path))
        except FileExistsError:
            detail = inspect_lock(root)
            observed = detail.get('owner')
            owner_id = observed.get('owner_id') if isinstance(observed, dict) else None
            diagnostic = (f'Writer lock exists: {path}. State: {detail["state"]}. '
                          f'Owner ID: {owner_id}. Recoverable: {detail["recoverable"]}.')
            if not enabled or detail['recoverable'] is not True or not owner_id:
                _LOG.warning('%s Recovery refused (opt-in=%s).', diagnostic, enabled)
                raise RuntimeError(diagnostic + ' No automatic removal. '
                    'See docs/WRITER_LOCKS.md for recovery.') from None
            _LOG.warning('%s Attempting one verified local recovery.', diagnostic)
            try:
                # Existing atomic recovery rechecks owner identity, death and filesystem.
                recover_local(root, owner_id)
            except (OSError, ValueError, RuntimeError) as exc:
                _LOG.warning('Local recovery refused for %s owner %s: %s', path, owner_id, exc)
                raise RuntimeError(f'Local recovery refused for {path}: {exc}; no retry.') from exc
            try:
                owner = stack.enter_context(_marker(path))
            except FileExistsError as exc:
                _LOG.warning('Recovery completed for %s; another writer won acquisition. No further recovery.', path)
                raise RuntimeError(f'Writer acquired {path} after recovery; stopping without further recovery.') from exc
            _LOG.warning('Recovered dead local owner %s at %s; acquired owner %s.', owner_id, path, owner['owner_id'])
        yield owner


def filesystem(root):
    """Report Linux mountinfo without inferring local safety from a path prefix."""
    root = Path(root).resolve()
    device = root.stat().st_dev
    device_id = f'{os.major(device)}:{os.minor(device)}'
    matches = []
    text = _text('/proc/self/mountinfo')
    for line in (text or '').splitlines():
        left, right = line.split(' - ', 1)
        fields, extra = left.split(), right.split()
        mount = fields[4]
        for encoded, decoded in ((r'\040',' '), (r'\011','\t'), (r'\012','\n'), (r'\134','\\')):
            mount = mount.replace(encoded, decoded)
        point = Path(mount)
        if fields[2] == device_id and (root == point or point in root.parents):
            matches.append((len(point.parts), dict(mountpoint=mount, type=extra[0],
                           mount_options=fields[5], super_options=extra[2])))
    return max(matches, key=lambda x: x[0])[1] if matches else {'type': 'unknown'}


def _snapshot(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('Expected a regular marker with one link')
        data = os.read(fd, 8193)
        if len(data) > 8192:
            raise ValueError('Oversized owner metadata')
        return info, data
    finally:
        os.close(fd)


def _death_evidence(owner, fs):
    required = ('owner_id', 'pid', 'hostname', 'acquired_at', 'boot_id',
                'machine_id_sha256', 'pid_namespace', 'process_start_ticks')
    if not isinstance(owner, dict) or owner.get('protocol') != PROTOCOL:
        return 'legacy_or_unknown', False
    if any(not owner.get(k) for k in required) or type(owner['pid']) is not int or owner['pid'] <= 0:
        return 'incomplete_identity', False
    try:
        uuid.UUID(owner['owner_id'])
        uuid.UUID(owner['boot_id'])
        datetime.fromisoformat(owner['acquired_at'])
        if (not isinstance(owner['process_start_ticks'], str) or not owner['process_start_ticks'].isdigit() or
                not re.fullmatch(r'[0-9a-f]{64}', owner['machine_id_sha256']) or
                not re.fullmatch(r'pid:\[\d+\]', owner['pid_namespace']) or
                not isinstance(owner['hostname'], str)):
            return 'invalid_identity', False
    except (ValueError, TypeError, AttributeError):
        return 'invalid_identity', False
    host = _host_identity()
    # Host/PID evidence is insufficient for network/shared or unknown filesystems.
    if fs['type'] not in LOCAL_FILESYSTEMS:
        return 'filesystem_requires_operator_fencing', False
    if any(not host.get(k) or owner[k] != host[k] for k in ('hostname', 'machine_id_sha256')):
        return 'foreign_host', False
    if not host['boot_id'] or owner['boot_id'] != host['boot_id']:
        # Even boot changes are left to offline recovery: cloned machines and
        # copied markers cannot be distinguished reliably by host IDs alone.
        return 'different_or_unknown_boot', False
    if not host['pid_namespace'] or owner['pid_namespace'] != host['pid_namespace']:
        return 'foreign_pid_namespace', False
    try:
        ticks = _start_ticks(owner['pid'])
    except FileNotFoundError:
        try:
            os.kill(owner['pid'], 0)
        except ProcessLookupError:
            return 'dead_local_process', True
        except (PermissionError, OSError):
            pass
        return 'process_identity_unavailable', False
    except (OSError, ValueError, IndexError):
        return 'process_identity_unavailable', False
    if ticks != owner['process_start_ticks']:
        return 'pid_reused', True
    return 'owner_alive', False


def inspect_lock(root):
    path = Path(root) / '.writer.lock'
    fs = filesystem(root)
    try:
        _, data = _snapshot(path)
    except FileNotFoundError:
        return dict(state='absent', recoverable=False, filesystem=fs)
    except (OSError, ValueError) as exc:
        return dict(state='unreadable_or_unsafe', recoverable=False, filesystem=fs, error=str(exc))
    try:
        owner = json.loads(data)
    except (ValueError, UnicodeError):
        return dict(state='partial_or_unknown', recoverable=False, filesystem=fs)
    state, recoverable = _death_evidence(owner, fs)
    return dict(state=state, recoverable=recoverable, filesystem=fs, owner=owner)


def recover_local(root, expected_owner):
    """Explicit, serialized recovery of a provably dead same-boot local owner.

A reclaimer never removes a marker belonging to a live/legacy/unknown owner.
The recovery guard itself is never stolen. Legacy writers need not honor that
extra guard: they still cannot acquire .writer.lock until its dead owner is removed.
"""
    root = Path(root)
    with _marker(root / '.writer.recovery'):
        path = root / '.writer.lock'
        before, data = _snapshot(path)
        owner = json.loads(data)
        if not isinstance(owner, dict) or owner.get('owner_id') != expected_owner:
            raise RuntimeError('Owner changed or is unknown; no recovery performed')
        state, permitted = _death_evidence(owner, filesystem(root))
        if not permitted:
            raise RuntimeError(f'Recovery refused: {state}')
        # Every new-protocol reclaimer holds .writer.recovery. Ordinary old/new
        # writers cannot acquire this still-existing dead marker. Thus no
        # cooperating client can replace it between this verification and unlink.
        after, current = _snapshot(path)
        if (before.st_dev, before.st_ino, data) != (after.st_dev, after.st_ino, current):
            raise RuntimeError('Marker changed; no recovery performed')
        path.unlink()
        return dict(recovered_owner_id=expected_owner, evidence=state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['inspect', 'recover-local'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', help='Exact owner_id from inspection; required for recovery')
    args = parser.parse_args(argv)
    if args.action == 'recover-local' and not args.owner:
        parser.error('recover-local requires --owner')
    result = inspect_lock(args.out) if args.action == 'inspect' else recover_local(args.out, args.owner)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
