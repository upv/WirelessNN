"""Exclusive writer markers compatible with legacy O_EXCL writers.

Acquisition is strict by default. Explicit opt-in local recovery is serialized
separately and requires a complete identity plus evidence of death.
"""
# The docstring above is the argparse description of ``python -m
# wp_study.locking``; the protocol is documented here.
#
# Ownership. A directory has at most one writer. The writer owns the
# directory while the marker file <root>/.writer.lock exists and was created
# by it. Mutual exclusion comes from the atomic O_CREAT | O_EXCL create alone
# (the same path and semantics as the legacy writers, which therefore still
# exclude each other with new ones). After creating the marker, the owner
# writes its identity as one JSON line and fsyncs it (owner_metadata):
#   protocol            "wp-study-writer-v2"
#   owner_id            random UUID of this acquisition
#   pid, process_start_ticks   PID and its start time (field 22 of /proc/<pid>/stat),
#                       which together identify a process even after PID reuse
#   hostname, machine_id_sha256, boot_id, pid_namespace   where the PID is valid
#   acquired_at         UTC timestamp, informational
#
# Release. On exit the owner unlinks the marker only if the path still names
# the inode it created and (once written) still holds its own bytes; anything
# else means an external actor intervened, so the marker is left alone with a
# warning.
#
# Signals. Creation and release run with SIGINT/SIGTERM blocked and with
# Python-level delivery deferred (_blocked_signals, _interrupted), so an
# interrupt cannot fall between "marker created" and "owner tracks it", or in
# the middle of the cleanup. A deferred signal is re-raised afterwards
# (KeyboardInterrupt, or SystemExit(128 + signum) for SIGTERM, which wins over
# a pending SIGINT). Because handlers are process-wide, locks are taken on the
# main thread only.
#
# Inspection (inspect_lock) classifies an existing marker without touching it:
# absent, unreadable_or_unsafe (not a single-link regular file, oversized),
# partial_or_unknown (not JSON), legacy_or_unknown, incomplete_identity,
# invalid_identity, filesystem_requires_operator_fencing (not on a local
# ext4/xfs/btrfs/tmpfs mount, where PID evidence means nothing),
# foreign_host, different_or_unknown_boot, foreign_pid_namespace,
# process_identity_unavailable, owner_alive, and the only two recoverable
# states: dead_local_process (the PID does not exist) and pid_reused (the PID
# exists but started at a different time).
#
# Recovery (recover_local) is never automatic for CLI and library callers.
# It is enabled per call (lock(..., recover_dead_local=True)) or for a scope
# (recovery_policy(True), used by the IDE launchers). Steps:
#   1. take the separate guard marker <root>/.writer.recovery with the same
#      O_EXCL protocol, so reclaimers are serialised; the guard itself is never
#      recovered automatically;
#   2. snapshot the lock marker, require the owner_id the caller inspected, and
#      re-check the death evidence;
#   3. snapshot again and unlink only if inode and bytes are unchanged.
# While the dead marker exists, no writer (legacy or new) can create it, and
# every new reclaimer must hold the guard, so nothing can replace the marker
# between the check and the unlink. lock() then retries the acquisition exactly
# once; if another writer wins that race, it stops with an error.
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
    """Stripped file text, or None if it cannot be read."""
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _start_ticks(pid):
    """Process start time in clock ticks since boot (field 22 of /proc/<pid>/stat), as text."""
    # comm can contain spaces and parentheses; field 22 follows the last ')'.
    # The split starts at field 3, so field 22 is index 19.
    text = Path(f'/proc/{pid}/stat').read_text()
    return text[text.rindex(')') + 2:].split()[19]


def _host_identity():
    """Identity of this host, boot and PID namespace; the scope in which a PID is meaningful."""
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
    """Identity record written into a new marker (see the protocol notes above)."""
    try:
        ticks = _start_ticks(os.getpid())
    except (OSError, ValueError, IndexError):
        ticks = None
    return dict(protocol=PROTOCOL, owner_id=str(uuid.uuid4()), pid=os.getpid(),
                acquired_at=datetime.now(timezone.utc).isoformat(),
                process_start_ticks=ticks, **_host_identity())


@contextmanager
def _blocked_signals():
    """Critical section: block SIGINT/SIGTERM and defer their Python handlers; nestable."""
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
    """Signal handler: inside a critical section remember the signal (SIGTERM wins), else raise."""
    global _PENDING_SIGNAL
    if _CRITICAL_DEPTH:
        if _PENDING_SIGNAL != signal.SIGTERM:
            _PENDING_SIGNAL = signum
        return
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


def _same_inode(path, fd):
    """True if ``path`` (not followed if a symlink) is the file open as ``fd``."""
    try:
        current, held = path.lstat(), os.fstat(fd)
        return (current.st_dev, current.st_ino) == (held.st_dev, held.st_ino)
    except FileNotFoundError:
        return False


@contextmanager
def _marker(path):
    """Own the exclusive marker file ``path`` for the duration of the block.

    Raises FileExistsError if it already exists. Yields the owner metadata
    written into it. Used for both .writer.lock and the .writer.recovery guard.
    """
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
        # The marker exists from here on. Write and fsync the identity; until
        # this completes an inspector sees a partial marker, never a recoverable one.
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
    """Acquire normally; opt-in permits one verified local recovery and one retry.

    Args:
        root: directory to own; the marker is ``root/.writer.lock``.
        recover_dead_local: True/False overrides the scoped policy set by
            :func:`recovery_policy`; None uses it (default strict).

    Yields:
        the owner metadata written into the marker.

    Raises:
        RuntimeError if the directory is owned and recovery is disabled,
        not proven safe, refused, or lost to another writer after recovery.
    """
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
    """Report Linux mountinfo without inferring local safety from a path prefix.

    /proc/self/mountinfo line: "id parent major:minor root mountpoint options
    [optional...] - fstype source super_options", with octal escapes in the
    mount point. The mount is the one on the directory's device whose mount
    point is the directory or its deepest ancestor.

    Returns:
        dict with mountpoint, type, mount_options, super_options, or
        ``{'type': 'unknown'}``.
    """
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
    """(fstat, bytes) of a marker, refusing symlinks, non-regular files, hard links and > 8 KiB."""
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
    """Classify a marker owner; returns (state, recoverable).

    Checks run from cheapest to strongest, and the first failing one decides:
    protocol and complete, well-formed identity; local filesystem; same host,
    boot and PID namespace (only then is the recorded PID meaningful here);
    finally the PID itself: absent -> dead_local_process, alive with another
    start time -> pid_reused (both recoverable), same start time -> owner_alive.
    """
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
        # No /proc entry: confirm with signal 0; EPERM means the PID exists.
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
    """Read-only state of <root>/.writer.lock: state, recoverable, filesystem and owner."""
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
    """Operator CLI: ``inspect --out DIR`` or ``recover-local --out DIR --owner ID``; prints JSON."""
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
