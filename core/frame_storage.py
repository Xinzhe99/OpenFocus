"""Independent snapshots and bounded RAM scratch whose lifetime follows views."""
import atexit
import contextlib
import contextvars
import errno
import math
import operator
import os
import sys
import threading
import time
import weakref

from utils.logging_setup import get_logger


class _Deferred:  # module stand-in importing its module on first attribute use
    def __init__(self, name): self._name, self._module = name, None
    def __getattr__(self, item):
        self._module = self._module or __import__(self._name, fromlist=[item])
        return getattr(self._module, item)


np = _Deferred("numpy")
queue = _Deferred("queue")
shutil = _Deferred("shutil")
subprocess = _Deferred("subprocess")
tempfile = _Deferred("tempfile")

_storage_directory = _storage_notice_path = _storage_fallback_notifier = None
_storage_notice_lock = threading.Lock()
_scratch = contextvars.ContextVar('openfocus_scratch', default=None)
_WRITE_CHUNK_BYTES = 8 << 20
_ram_lock, _ram_live_bytes = threading.Lock(), 0
_volume_facts_lock, _volume_facts = threading.Lock(), {}
_INHERIT_STORAGE = object()
SCRATCH_FOLDER_NAME = 'OpenFocus-scratch'
_owner_lock = threading.RLock()
_frame_owners, _observed_files, _disowned_files, _cleanup_directories, _temp_observers = {}, set(), set(), {}, []
_owned_mappings = weakref.WeakValueDictionary()
_READ_ONLY_UPLOADS = os.name != 'nt'
_READ_AHEAD_PIECE = 256 << 10
_read_ahead_queue = None
_read_ahead_lock = threading.Lock()
_PAGE_RELEASE_BYTES = 32 * 1024 * 1024
_TRIM_BYTES = 64 * 1024 * 1024
_trim_lock, _last_trim_at, _released_pages = threading.Lock(), 0.0, 0

def _release_ram(size):
    global _ram_live_bytes
    with _ram_lock:
        _ram_live_bytes -= size

def _try_ram_frame(shape, dtype):
    from core import resource_policy as policy
    global _ram_live_bytes
    dtype = np.dtype(dtype)
    if (size := math.prod(shape) * dtype.itemsize) < 0 or dtype.hasobject:
        raise ValueError('Transient frames require nonnegative numeric storage')
    snapshot = policy.probe_memory()
    cap = policy.frame_ram_budget(snapshot)
    with _ram_lock:
        if size > cap - _ram_live_bytes:
            return None
        _ram_live_bytes += size
    try:
        policy.require_memory(size, snapshot)
        image = np.empty(shape, dtype=dtype)
        weakref.finalize(image, _release_ram, size)
    except BaseException:
        _release_ram(size)
        raise
    return image

def create_transient_frame(shape, dtype):
    """Allocate independent scratch pixels within a shared RAM cap, spilling to disk when full."""
    image = _try_ram_frame(shape, dtype)
    return create_frame(shape, dtype) if image is None else image

def _mount_table_signature():
    import ctypes

    class StatFs(ctypes.Structure):
        _fields_ = [
            ('f_bsize', ctypes.c_uint32), ('f_iosize', ctypes.c_int32), ('f_blocks', ctypes.c_uint64),
            ('f_bfree', ctypes.c_uint64), ('f_bavail', ctypes.c_uint64), ('f_files', ctypes.c_uint64),
            ('f_ffree', ctypes.c_uint64), ('f_fsid', ctypes.c_int32 * 2), ('f_owner', ctypes.c_uint32),
            ('f_type', ctypes.c_uint32), ('f_flags', ctypes.c_uint32), ('f_fssubtype', ctypes.c_uint32),
            ('f_fstypename', ctypes.c_char * 16), ('f_mntonname', ctypes.c_char * 1024),
            ('f_mntfromname', ctypes.c_char * 1024), ('f_flags_ext', ctypes.c_uint32), ('f_reserved', ctypes.c_uint32 * 7),
        ]

    libc = ctypes.CDLL(None, use_errno=True)
    getfsstat = getattr(libc, 'getfsstat$INODE64', None) or libc.getfsstat
    getfsstat.argtypes, getfsstat.restype = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int), ctypes.c_int
    for _ in range(3):
        if (count := getfsstat(None, 0, 2)) < 0:
            raise OSError(ctypes.get_errno(), 'getfsstat failed')
        entries = (StatFs * (count + 4))()
        if (filled := getfsstat(entries, ctypes.sizeof(entries), 2)) < 0:
            raise OSError(ctypes.get_errno(), 'getfsstat failed')
        if filled < len(entries):
            return tuple(sorted((e.f_mntonname, e.f_mntfromname, tuple(e.f_fsid)) for e in entries[:filled]))
    raise OSError(errno.EAGAIN, 'the mount table kept changing')

def _forget_volume_facts():
    with _volume_facts_lock:
        _volume_facts.clear()

def _mounted_volume_fact(key, query):
    try:
        signature = _mount_table_signature()
    except (OSError, AttributeError, TypeError, ValueError):
        return query()[0]
    with _volume_facts_lock:
        if _volume_facts.get('signature') != signature:
            _volume_facts.clear()
            _volume_facts['signature'] = signature
        if key in _volume_facts:
            return _volume_facts[key]
    value, complete = query()
    if complete:
        with _volume_facts_lock:
            if _volume_facts.get('signature') == signature:
                _volume_facts[key] = value
    return value

def _iter_mountinfo():
    def decoded(text):
        for encoded, char in (('\\040', ' '), ('\\011', '\t'), ('\\012', '\n'), ('\\134', '\\')):
            text = text.replace(encoded, char)
        return text

    # Only spaces separate fields, and names can hold any other byte. Decode them as Python decodes paths.
    with open('/proc/self/mountinfo', encoding=sys.getfilesystemencoding(), errors='surrogateescape',
              newline='\n') as stream:
        for line in stream:
            before, after = line.rstrip('\n').split(' - ', 1)
            fields, fs = before.split(' '), after.split(' ')
            yield fields, (fs[0], decoded(fs[1])), decoded(fields[4])

def _visible_mount(path, table):
    """The mount table entry a resolved path is on, following parent IDs so that covered mounts are not used."""
    found, ids = None, {fields[0] for fields, _, _ in table}
    inside = [entry for entry in table if entry[0][1] not in ids or entry[0][1] == entry[0][0]]
    while inside := [entry for entry in inside
                     if path == entry[2] or path.startswith(entry[2].rstrip('/') + '/')]:
        # A mount whose parent is not listed is still nearer than /.
        found = min(inside, key=lambda entry: (entry[2] == '/', len(entry[2])))
        # Each entry is used once, as a table that changes while it is read can repeat an ID. Paths start at
        # the process's own root, so a mount over / is not entered.
        table = [entry for entry in table if entry is not found and entry[2] != '/']
        inside = [entry for entry in table if entry[0][1] == found[0][0]]
    return found

def _diskutil_plist(*args, timeout=10):
    import plistlib
    return plistlib.loads(subprocess.check_output(['/usr/sbin/diskutil', *args], timeout=timeout))

def _mount_disk(fields, fs):
    """sysfs folder of the disk behind a Linux mount, or None."""
    number = fields[2]
    if fs[0] == 'btrfs':  # its mounts have a number (0:N) that sysfs does not list
        try:
            device = os.stat(fs[1]).st_rdev
        except OSError:
            return None
        number = f'{os.major(device)}:{os.minor(device)}'
    block = os.path.realpath('/sys/dev/block/' + number)
    return block if os.path.exists(block) else None

def _local_mounts():
    if sys.platform == 'win32':
        import ctypes
        kernel = ctypes.windll.kernel32
        mask = kernel.GetLogicalDrives()
        return [f'{chr(65 + i)}:\\' for i in range(26)
                if mask & (1 << i) and kernel.GetDriveTypeW(f'{chr(65 + i)}:\\') == 3]
    if sys.platform.startswith('linux'):
        mounts = []
        try:
            table = list(_iter_mountinfo())
            for entry in table:
                fields, fs, mount = entry
                if (fs[0] in ('tmpfs', 'overlay', 'ramfs') or not fs[1].startswith('/dev/')
                        or (block := _mount_disk(fields, fs)) is None or _visible_mount(mount, table) is not entry):
                    continue
                while block.startswith('/sys/') and not os.path.exists(os.path.join(block, 'removable')):
                    if (parent := os.path.dirname(block)) == block:
                        break
                    block = parent
                with contextlib.suppress(OSError), open(os.path.join(block, 'removable'), encoding='ascii') as flag:
                    if flag.read().strip() == '0':
                        mounts.append(mount)
        except (OSError, ValueError, IndexError):
            pass
        return mounts
    if sys.platform == 'darwin':
        def query():
            mounts, complete = [], True
            for disk in _diskutil_plist('list', '-plist', timeout=10).get('AllDisks', []):
                try:
                    info = _diskutil_plist('info', '-plist', disk, timeout=3)
                    if info.get('Internal') is True and not info.get('RemovableMedia', True) and info.get('MountPoint'):
                        mounts.append(info['MountPoint'])
                except (OSError, subprocess.SubprocessError, ValueError):
                    complete = False
            return mounts, complete
        try:
            return list(_mounted_volume_fact('local mounts', query))
        except (OSError, subprocess.SubprocessError, ValueError):
            return []
    return []

def _mount_of(path):
    entry = _visible_mount(os.path.realpath(path), list(_iter_mountinfo()))
    return entry and (entry[2], entry[1][0], entry[0][2])

def _filesystem_number(path):
    """st_dev, or on btrfs the mount table's number, because each subvolume has its own st_dev."""
    device = os.stat(path).st_dev
    if sys.platform.startswith('linux') and os.major(device) == 0:
        with contextlib.suppress(OSError, ValueError, IndexError):
            if (mount := _mount_of(path)) is not None and mount[1] == 'btrfs':
                return mount[2]
    return device

def _default_is_local(path):
    if sys.platform == 'win32':
        import ctypes
        kernel, volume = ctypes.windll.kernel32, ctypes.create_unicode_buffer(32768)
        return bool(kernel.GetVolumePathNameW(os.path.abspath(path), volume, len(volume))
                    and kernel.GetDriveTypeW(volume.value) == 3)
    if sys.platform.startswith('linux'):
        try:
            if (best := _mount_of(path)) is None:
                return False
            return best[1] in ('tmpfs', 'ramfs', 'overlay') or any(
                os.path.realpath(m) == os.path.realpath(best[0]) for m in _local_mounts())
        except (OSError, ValueError, IndexError):
            return False
    if sys.platform == 'darwin':
        def query():
            device = subprocess.check_output(['/bin/df', '-P', path], timeout=3, text=True).splitlines()[-1].split()[0]
            info = _diskutil_plist('info', '-plist', device, timeout=10)
            return info.get('Internal') is True and info.get('RemovableMedia') is False, True
        try:
            try:
                resolved = os.path.realpath(path)
                key = ('local', resolved, os.stat(resolved).st_dev)
            except OSError:
                return query()[0]
            return _mounted_volume_fact(key, query)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return False
    return False

def _space(directory):
    usage = shutil.disk_usage(directory)
    reserve = max(1024 ** 3, min(usage.total // 20, 4 * 1024 ** 3))
    return usage, reserve, max(0, usage.free - reserve)

class ScratchSpaceError(OSError):
    """A localized, actionable scratch-space admission failure."""

    def __init__(self, directory, required, available, detail=''):
        self.directory, self.required, self.available, self.detail = directory, required, available, detail
        super().__init__(directory)

    def __str__(self):
        try:
            from locales import trans
            template = trans.t('scratch_space_error')
        except ImportError:
            template = ('Temporary storage cannot be used or lacks space: {path}\n'
                        'Estimated additional space needed: {required}; available after reserve: {available}. '
                        'Later processing may need more. Free space or choose a writable Temporary directory '
                        'in Advanced settings.')
        avail = '—' if self.available is None else readable_bytes(self.available)
        return template.format(path=self.directory, required=readable_bytes(self.required), available=avail)

def readable_bytes(value):
    """Binary-unit size as shown in scratch-space messages."""
    if value < 1024:
        return f'{value} B'
    for unit, factor in (('GiB', 1024 ** 3), ('MiB', 1024 ** 2), ('KiB', 1024)):
        if value >= factor:
            return f'{value / factor:.2f} {unit}'

def estimate_registration_space(images, steps):
    if len(images) < 2 or not steps:
        return 0
    h, w = max(im.shape[0] for im in images), max(im.shape[1] for im in images)
    px = max(im.dtype.itemsize * (im.shape[2] if im.ndim == 3 else 1) for im in images)
    return h * w * px * len(images) * min(2, steps)

def estimate_fusion_space(images, exposure_match=False):
    """Upper estimate for optional staging; tiling or unity gains may use less."""
    if any(im.dtype == np.uint16 for im in images):
        return sum(im.size * 4 for im in images if im.dtype != np.float32)
    return sum(im.nbytes for im in images) if exposure_match else 0

def set_storage_fallback_notifier(notifier):
    """Register a thread-safe callback for a configured directory fallback."""
    global _storage_fallback_notifier, _storage_notice_path
    with _storage_notice_lock:
        _storage_fallback_notifier, _storage_notice_path = notifier, None

def _probe_dir_write(directory):
    fd, probe = tempfile.mkstemp(prefix='openfocus-probe-', dir=directory)
    try:
        os.close(fd)
    finally:
        os.unlink(probe)

def _usable_storage_directory():
    global _storage_notice_path
    if (directory := _storage_directory) is None:
        return None
    try:
        _probe_dir_write(directory)
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1)):
            return directory
        fallback = tempfile.gettempdir()
        with _storage_notice_lock:
            first_notice = _storage_notice_path != directory
            notify = _storage_fallback_notifier if first_notice else None
            _storage_notice_path = directory
        if first_notice:
            get_logger(__name__).warning('Temporary directory %s is unavailable; using %s: %s', directory, fallback, exc)
        if notify is not None:
            try:
                notify(directory, str(exc), fallback)
            except RuntimeError:
                get_logger(__name__).exception('Could not display temporary-directory warning')
        return fallback
    with _storage_notice_lock:
        _storage_notice_path = None
    return directory

class _Scratch:
    def __init__(self, explicit_directory=_INHERIT_STORAGE):
        self.explicit_directory = (_usable_storage_directory() if explicit_directory is _INHERIT_STORAGE
                                   else explicit_directory)
        self.directory, self.owned, self.closed, self.live, self.lock = None, False, False, 0, threading.Lock()

    def retain(self):
        with self.lock:
            self.live += 1

    def release(self):
        with self.lock:
            self.live -= 1
            self._cleanup()

    def close(self):
        with self.lock:
            self.closed = True
            self._cleanup()

    def _cleanup(self):
        if self.closed and not self.live and self.owned:
            _remove_dir(self.directory)

@contextlib.contextmanager
def scratch_directory(*, separate=False, explicit_directory=_INHERIT_STORAGE):
    """Keep one scratch decision local to this job and its copied contexts."""
    if (existing := _scratch.get()) is not None and not separate:
        yield existing
        return
    if explicit_directory is _INHERIT_STORAGE and existing is not None:
        explicit_directory = existing.explicit_directory
    state = _Scratch(explicit_directory)
    token = _scratch.set(state)
    try:
        yield state
    finally:
        _scratch.reset(token)
        state.close()
        trim_working_set()

def capture_scratch():
    return _scratch.get()

def run_with_scratch(state, function, *args, **kwargs):
    token = _scratch.set(state)
    try:
        return function(*args, **kwargs)
    finally:
        _scratch.reset(token)

def _scratch_candidates(explicit, source_paths):
    default = explicit or tempfile.gettempdir()
    if explicit is not None or _default_is_local(default):
        yield default
    if explicit is not None:
        return
    mounts, seen = _local_mounts(), set()
    for source in source_paths:
        source = os.path.normcase(os.path.abspath(source))
        try:
            place = os.path.dirname(source), os.stat(source).st_dev  # a photo can be a link to another disk
        except (OSError, ValueError):
            continue
        if place in seen:
            continue
        seen.add(place)
        for mount in sorted(mounts, key=len, reverse=True):
            root = os.path.normcase(os.path.abspath(mount))
            try:
                if os.path.commonpath((source, root)) == root and _filesystem_number(source) == _filesystem_number(mount):
                    yield mount
                    break
            except (OSError, ValueError):
                pass
    yield from mounts

def _user_scratch_folder():
    try:
        from utils.app_paths import user_cache_dir
        return os.fspath(user_cache_dir() / 'scratch')
    except (OSError, RuntimeError, KeyError):
        return None

def _existing_ancestor(path):
    path = os.path.abspath(path)
    while not os.path.exists(path):
        if (parent := os.path.dirname(path)) == path:
            return None
        path = parent
    return path

def _volume_scratch_parents(candidate):
    root, volume = os.path.join(candidate, SCRATCH_FOLDER_NAME), _scratch_volume(candidate)
    if not os.path.exists(root) or (volume is not None and _scratch_volume(root) == volume):
        yield root
    user = _user_scratch_folder()
    ancestor = _existing_ancestor(user) if user is not None else None
    if ancestor is not None and volume is not None and _scratch_volume(ancestor) == volume:
        yield user

def _job_directory_attempt(candidate, *, probe=False):
    error = None
    for parent in _volume_scratch_parents(candidate):
        missing = []
        if probe:
            folder = os.path.abspath(parent)
            while not os.path.exists(folder) and os.path.dirname(folder) != folder:
                missing.append(folder)
                folder = os.path.dirname(folder)
        try:
            os.makedirs(parent, exist_ok=True)
            job_dir = tempfile.mkdtemp(prefix='openfocus-', dir=parent)
            if not probe:
                return job_dir
            os.rmdir(job_dir)
            return None
        except OSError as exc:
            error = exc
        finally:
            for folder in missing:
                try:
                    os.rmdir(folder)
                except OSError:
                    break
    raise error or OSError(f'No scratch folder on the volume at {candidate}')

def _create_job_directory(candidate):
    return _job_directory_attempt(candidate, probe=False)

def _probe_job_directory(candidate):
    _job_directory_attempt(candidate, probe=True)

def _ram_backed(path):
    if not sys.platform.startswith('linux'):
        return False
    try:
        best = _mount_of(path)
    except (OSError, ValueError, IndexError):
        return False
    return best is not None and best[1] in ('tmpfs', 'ramfs')

def _ram_backed_limit():
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') // 4
    except (AttributeError, OSError, ValueError):
        return 0

def _ordered_candidates(explicit, source_paths, goal):
    hold_ram, held = explicit is None and goal is not None and goal > _ram_backed_limit(), []
    for candidate in _unique_candidates(_scratch_candidates(explicit, source_paths)):
        if hold_ram and _ram_backed(candidate):
            held.append(candidate)
        else:
            yield candidate
    yield from held

def _scratch_volume(directory):
    try:
        if sys.platform == 'win32':
            import ctypes
            kernel = ctypes.windll.kernel32
            mount, volume = ctypes.create_unicode_buffer(32768), ctypes.create_unicode_buffer(32768)
            if (kernel.GetVolumePathNameW(os.path.realpath(directory), mount, len(mount))
                    and kernel.GetVolumeNameForVolumeMountPointW(mount.value, volume, len(volume))):
                return volume.value.lower()
            return None
        return _filesystem_number(directory)
    except (OSError, ValueError):
        return None

def automatic_preflight_may_block():
    """Whether automatic volume discovery may invoke slow platform tools."""
    return sys.platform == 'darwin' and _storage_directory is None

def _unique_candidates(candidates):
    seen = set()
    for candidate in candidates:
        if (identity := os.path.normcase(os.path.abspath(candidate))) not in seen:
            seen.add(identity)
            yield candidate

def _probe_candidate(candidate, default):
    if candidate == default:
        validate_storage_directory(candidate)
    else:
        _probe_job_directory(candidate)

def _find_scratch_candidate(goals, explicit, source_paths, default, on_fit):
    best = (default, None)
    for target in goals:
        for candidate in _ordered_candidates(explicit, source_paths, goals[0]):
            try:
                available = _space(candidate)[2]
                if best[1] is None or available > best[1]:
                    best = (candidate, available)
                if available < target:
                    continue
                return on_fit(candidate, target, available), best
            except OSError:
                continue
    return None, best

def _assessment_base(directory, explicit, minimum, expected, optional):
    return {'directory': directory, 'explicit': explicit, 'minimum_bytes': minimum,
            'expected_bytes': expected, 'optional_bytes': optional, 'required_bytes': expected + optional}

def assess_scratch(minimum, expected, optional=0, source_paths=(), *, directory=None, placement_goal=None):
    """Classify the prospective scratch directory before a job starts."""
    minimum, expected, optional = (max(0, int(v)) for v in (minimum, expected, optional))
    expected, state = max(expected, minimum), _scratch.get()
    explicit = (directory if directory is not None else
                (state.directory or state.explicit_directory) if state is not None
                else _usable_storage_directory())
    chosen, unavailable = explicit, False
    if explicit is None:
        default = tempfile.gettempdir()
        if placement_goal is None:
            candidates = []
            for candidate in _unique_candidates(_scratch_candidates(None, source_paths)):
                try:
                    usage, reserve, available = _space(candidate)
                    _probe_candidate(candidate, default)
                    candidates.append((candidate, usage, reserve, available, _scratch_volume(candidate)))
                except OSError:
                    continue
            if candidates:
                short, volumes = [i[3] < expected + optional for i in candidates], [i[4] for i in candidates]
                result = _assessment_base(
                    os.path.abspath(candidates[0][0]) if len(candidates) == 1 else None,
                    False, minimum, expected, optional)
                result['volume_count'] = len(set(volumes)) if all(v is not None for v in volumes) else None
                if all(short) or not any(short):
                    best = max(candidates, key=lambda item: item[3])
                    result.update(status='advisory' if all(short) else 'ok', free_bytes=int(best[1].free),
                                  reserve_bytes=int(best[2]), available_bytes=int(best[3]))
                else:
                    result.update(status='unknown', reason='Automatic scratch placement depends on runtime needs')
                return result
            placement_goal = minimum
        goal = max(minimum, int(placement_goal))
        chosen, best = _find_scratch_candidate(
            sorted({goal, minimum}, reverse=True), None, source_paths, default,
            lambda c, _t, _a: (_probe_candidate(c, default), c)[1])
        if chosen is None:
            chosen, unavailable = best[0], True
    result = _assessment_base(os.path.abspath(chosen), explicit is not None, minimum, expected, optional)
    if unavailable:
        return {**result, 'status': 'unknown', 'reason': 'No writable scratch candidate meets the minimum'}
    try:
        usage, reserve, available = _space(chosen)
    except OSError as exc:
        return {**result, 'status': 'unknown', 'reason': str(exc)}
    result.update(free_bytes=int(usage.free), reserve_bytes=int(reserve), available_bytes=int(available))
    result['status'] = (('critical' if explicit is not None else 'advisory') if minimum > available
                        else 'advisory' if expected + optional > available else 'ok')
    return result

def validate_storage_directory(path):
    """Raise OSError unless ``path`` is an existing writable directory."""
    directory = os.path.abspath(os.fsdecode(path))
    _probe_dir_write(directory)
    return directory

def select_scratch(size, source_paths=(), *, preferred_size=None, working_size=None):
    """Admit an estimate and bind a writable directory to the current job."""
    if (state := _scratch.get()) is None:
        raise RuntimeError('Scratch selection requires a job scope')
    if state.directory is not None:
        require_disk_space(size, state.directory)
        return state.directory
    default = state.explicit_directory or tempfile.gettempdir()
    goals = ([size] if state.explicit_directory is not None else
             sorted({size, *(max(size, h) for h in (preferred_size, working_size) if h is not None)}, reverse=True))

    def _bind(candidate, goal, available):
        if candidate == default:
            _probe_dir_write(candidate)
            state.directory = candidate
        else:
            state.directory = _create_job_directory(candidate)
            from core.scratch_registry import register
            register(state.directory)
            state.owned = True
        from utils.logging_setup import log_debug
        log_debug('scratch_selected', directory=state.directory, required_bytes=size, goal_bytes=goal,
                  available_bytes=available, explicit=state.explicit_directory is not None)
        return state.directory

    selected, best = _find_scratch_candidate(goals, state.explicit_directory, source_paths, default, _bind)
    if selected is None:
        raise ScratchSpaceError(best[0], size, best[1])
    return selected

def storage_directory():
    """Return the directory currently used for new temporary data."""
    if (state := _scratch.get()) is not None:
        return state.directory or state.explicit_directory or tempfile.gettempdir()
    return _usable_storage_directory() or tempfile.gettempdir()

def configure_storage_directory(path):
    """Select a writable temporary directory, or reset to the system default."""
    global _storage_directory
    _storage_directory = None if path is None or os.fspath(path) in ('', b'') else validate_storage_directory(path)

def restore_storage_directory(path):
    """Restore a saved choice without replacing it if it is unavailable."""
    global _storage_directory
    _storage_directory = (None if path is None or os.fspath(path) in ('', b'')
                          else os.path.abspath(os.fsdecode(path)))

def _file_key(path):
    return os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(path))))

_deferred_removals: set = set()

def _retry_deferred_removals():
    for path in tuple(_deferred_removals):
        try:
            os.unlink(path)
            _deferred_removals.discard(path)
        except FileNotFoundError:
            _deferred_removals.discard(path)
        except OSError:
            pass

def _remove(path):
    _retry_deferred_removals()
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except PermissionError:
        _deferred_removals.add(path)

atexit.register(_retry_deferred_removals)

def _remove_dir(path):
    with contextlib.suppress(OSError):
        os.rmdir(path)

def _observe_file(path):
    key = _file_key(path)
    with _owner_lock:
        _observed_files.add(key)
        callbacks = tuple(_temp_observers)
    try:
        for callback in callbacks:
            callback(path)
    except BaseException:
        with _owner_lock:
            _observed_files.discard(key)
        raise

def _own_file(path, cleanup_directory=None):
    key = _file_key(path)
    directory = None if cleanup_directory is None else _file_key(cleanup_directory)
    with _owner_lock:
        _observed_files.add(key)
        _frame_owners[key] = _frame_owners.get(key, 0) + 1
        if directory is not None:
            _cleanup_directories[key] = directory
    return key

def _release_file_owner(key):
    with _owner_lock:
        if (count := _frame_owners.get(key)) is not None:
            if (count := count - 1) > 0:
                _frame_owners[key] = count
                return
            _frame_owners.pop(key, None)
        elif key not in _observed_files:
            return
        _observed_files.discard(key)
        directory = _cleanup_directories.pop(key, None)
        if suppress := key in _disowned_files:
            _disowned_files.discard(key)
    if not suppress:
        _remove(key)
        if directory is not None:
            _remove_dir(directory)

def _release_file(key, state):
    try:
        _release_file_owner(key)
    finally:
        if state is not None:
            state.release()

def track_temp_file(owner, path, *, cleanup_directory=None):
    """Keep a temporary file and its scratch directory until ``owner`` dies."""
    state = _scratch.get()
    state = state if state is not None and state.directory == os.path.dirname(path) else None
    cleanup_directory = _check_cleanup_directory(cleanup_directory, path)
    if state is not None:
        state.retain()
    weakref.finalize(owner, _release_file, _own_file(path, cleanup_directory), state)

def owns_temp_file(path):
    """Whether this process created or explicitly adopted the temporary file."""
    try:
        key = _file_key(path)
    except (TypeError, ValueError):
        return False
    with _owner_lock:
        return key in _frame_owners or key in _observed_files

def disown_temp_files(paths):
    """Never delete these temporary files; closing maps still releases scratch."""
    if isinstance(paths, (str, bytes, os.PathLike)):
        paths = (paths,)
    keys = {_file_key(path) for path in paths}
    with _owner_lock:
        for key in keys:
            if key in _frame_owners or key in _observed_files:
                _disowned_files.add(key)

@contextlib.contextmanager
def observe_temp_files(callback):
    """Observe every temporary frame file created during this context."""
    if not callable(callback):
        raise TypeError('Temporary file observer must be callable')
    with _owner_lock:
        _temp_observers.append(callback)
    try:
        yield callback
    finally:
        with _owner_lock, contextlib.suppress(ValueError):
            _temp_observers.remove(callback)

def ram_snapshot_bytes():
    """Bytes currently reserved by transient in-RAM frames in this process."""
    with _ram_lock:
        return _ram_live_bytes

def _backing_mmap(frame):
    """The mmap object behind ``frame``: an ndarray view/memmap or a raw mmap."""
    if isinstance(frame, np.ndarray):
        mapped = _mapped_base(frame)
        return None if mapped is None else getattr(mapped, '_mmap', None)
    try:
        import mmap
    except ImportError:
        return None
    return frame if isinstance(frame, mmap.mmap) else None

def _mapped_frame_bytes(frame):
    """Mapped byte count of ``frame`` (an ndarray view/memmap or an mmap), else 0."""
    if isinstance(frame, np.ndarray):
        root = _mapped_base(frame)
        return 0 if root is None else root.nbytes
    try:
        return frame.size()
    except (AttributeError, ValueError):
        return 0

def _releasable_mapping(mapped, frame):
    """Flush writable mappings first; private copy-on-write pages cannot be reclaimed safely."""
    mode = getattr(_mapped_base(frame), 'mode', None) if isinstance(frame, np.ndarray) else None
    if mode == 'c':
        return False
    if mode == 'r':
        return True
    try:
        mapped.flush()
    except (AttributeError, OSError, ValueError):
        return mode is None
    return True

def _madvise_dontneed(mapped, frame):
    """Drop clean POSIX mapped pages with MADV_DONTNEED; the backing file keeps every byte."""
    try:
        import mmap
    except ImportError:
        return False
    hint = getattr(mmap, 'MADV_DONTNEED', None)
    if hint is None:
        return False
    advise = getattr(mapped, 'madvise', None)
    if advise is not None:
        advise(hint)
        return True
    if not isinstance(frame, np.ndarray):
        return False
    root = _mapped_base(frame)
    if root is None:
        return False
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
        pointer = int(root.__array_interface__['data'][0])
        page = getattr(mmap, 'ALLOCATIONGRANULARITY', 0) or os.sysconf('SC_PAGE_SIZE')
        low = pointer - pointer % page
        high = pointer + root.nbytes + page - 1
        high -= high % page
        return madvise(ctypes.c_void_p(low), ctypes.c_size_t(high - low), hint) == 0
    except (AttributeError, OSError, ValueError):
        return False

def _hint_windows_pages(mapped, frame):
    """Best-effort VirtualUnlock hint; pages never locked simply keep their residency."""
    if not isinstance(frame, np.ndarray):
        return
    root = _mapped_base(frame)
    if root is None:
        return
    try:
        import ctypes
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        unlock = kernel32.VirtualUnlock
        unlock.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        unlock.restype = ctypes.c_int
        pointer = int(root.__array_interface__['data'][0])
        unlock(kernel32.GetCurrentProcess(), ctypes.c_void_p(pointer), ctypes.c_size_t(root.nbytes))
    except (AttributeError, OSError, ValueError):
        pass

def _track_released_bytes(size):
    """Count reclaimed frame bytes and request a throttled working-set trim."""
    global _released_pages
    with _trim_lock:
        _released_pages += size
        if _released_pages < _TRIM_BYTES:
            return
        _released_pages = 0
    if not trim_working_set():
        # Rate-limited or unsupported: keep the chunk as debt so the next
        # tracked release re-attempts the trim once the interval has passed.
        with _trim_lock:
            _released_pages += size

def release_frame_pages(frame) -> bool:
    """Advise the OS that a disk-backed frame's mapped pages can be reclaimed now.

    The backing file keeps every byte and later accesses fault pages back in,
    so pixel data stays intact. Writable mappings are flushed first; frames
    without an open disk mapping (plain RAM arrays, closed mmaps) return False.
    Returns whether the release hint reached the OS.
    """
    mapped = _backing_mmap(frame)
    if mapped is None or mapped.closed:
        return False
    try:
        if not _releasable_mapping(mapped, frame):
            return False
        if sys.platform == 'win32':
            _hint_windows_pages(mapped, frame)
            _track_released_bytes(_mapped_frame_bytes(frame))
            return True
        return _madvise_dontneed(mapped, frame)
    except (AttributeError, OSError, ValueError, TypeError):
        return False

def _trim_windows() -> bool:
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    limitless = ctypes.c_size_t(-1)
    set_size = getattr(kernel32, 'SetProcessWorkingSetSizeEx', None)
    if set_size is not None:
        set_size.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
        set_size.restype = wintypes.BOOL
        return bool(set_size(kernel32.GetCurrentProcess(), limitless, limitless, 0))
    set_size = kernel32.SetProcessWorkingSetSize
    set_size.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
    set_size.restype = wintypes.BOOL
    return bool(set_size(kernel32.GetCurrentProcess(), limitless, limitless))

def _trim_linux() -> bool:
    import ctypes
    libc = ctypes.CDLL(None)  # the process-global symbol namespace
    trim = libc.malloc_trim
    trim.argtypes = [ctypes.c_void_p]
    trim.restype = ctypes.c_int
    return bool(trim(0))

def trim_working_set(*, min_interval_s: float = 2.0) -> bool:
    """Rate-limited request that the OS reclaim this process's idle working-set pages.

    Returns True when a trim ran, False when rate-limited, unsupported, or failed.
    """
    global _last_trim_at
    now = time.monotonic()
    with _trim_lock:
        if now - _last_trim_at < min_interval_s:
            return False
        _last_trim_at = now
    try:
        if sys.platform == 'win32':
            return _trim_windows()
        if sys.platform.startswith('linux'):
            return _trim_linux()
    except (AttributeError, OSError, ValueError):
        return False
    return False

def _release(mapping, key, state):
    size = _mapped_frame_bytes(mapping)
    try:
        mapping.close()
    finally:
        _release_file(key, state)
        if size >= _TRIM_BYTES:
            trim_working_set()

def require_disk_space(size, directory=None):
    """Check a point-in-time estimate, retaining space for the system."""
    directory = storage_directory() if directory is None else directory
    try:
        _, _, available = _space(directory)
    except OSError as exc:
        raise ScratchSpaceError(directory, size, None, str(exc)) from exc
    if size > available:
        raise ScratchSpaceError(directory, size, available)

def _storage_error(directory, size, exc):
    try:
        available = _space(directory)[2]
    except OSError:
        available = None
    return ScratchSpaceError(directory, size, available, str(exc))

def _frame_file(directory, size, *, prefix='openfocus-frame-'):
    try:
        fd, path = tempfile.mkstemp(prefix=prefix, suffix='.bin', dir=directory)
    except OSError as exc:
        raise _storage_error(directory, size, exc) from exc
    try:
        from core.scratch_registry import register
        register(path)
        _observe_file(path)
    except BaseException:
        os.close(fd)
        _remove(path)
        raise
    return fd, path

def _allocate_mapped_frame(directory, size, prepare):
    require_disk_space(size, directory)
    fd, path = _frame_file(directory, size)
    key, fd_box = _own_file(path), [fd]
    try:
        mapped = prepare(fd, path, fd_box)
        state = _scratch.get()
        state = state if state is not None and state.directory == directory else None
        if state is not None:
            state.retain()
        weakref.finalize(mapped, _release, mapped._mmap, key, state)
        _owned_mappings[id(mapped)] = mapped
        return mapped
    except BaseException as exc:
        if fd_box[0] is not None:
            os.close(fd_box[0])
        _release_file_owner(key)
        if isinstance(exc, OSError):
            raise _storage_error(directory, size, exc) from exc
        raise

def create_frame(shape, dtype, *, directory=None):
    """Create an empty temporary mapping owned by its NumPy views."""
    directory = storage_directory() if directory is None else directory
    size = math.prod(shape) * np.dtype(dtype).itemsize

    def _prepare(fd, path, fd_box):
        allocated = False
        if size and hasattr(os, 'posix_fallocate'):
            try:
                os.posix_fallocate(fd, 0, size)
                allocated = True
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                    raise
        os.close(fd)
        fd_box[0] = None
        return np.memmap(path, dtype=dtype, mode='r+' if allocated else 'w+', shape=shape)

    return _allocate_mapped_frame(directory, size, _prepare)

def write_frame(fd, image):
    """Write ``image`` to an open binary descriptor in C order."""
    array = np.asarray(image)
    if array.dtype.hasobject:
        raise OSError('cannot write object arrays to a file in binary mode')
    if not array.nbytes:
        return
    with np.nditer(array.view(np.void), flags=['external_loop', 'buffered'],
                   op_flags=['readonly', 'contig'], order='C',
                   buffersize=max(1, _WRITE_CHUNK_BYTES // array.itemsize)) as blocks:
        for block in blocks:
            view = memoryview(block).cast('B')
            while view:
                if (written := os.write(fd, view[:_WRITE_CHUNK_BYTES])) <= 0:
                    raise OSError(errno.EIO, 'Frame write made no progress')
                view = view[written:]

def store_frame(image, *, prefer_ram=True):
    """Copy a frame independently, preserving dtype and shape."""
    if prefer_ram and (owned := _try_ram_frame(image.shape, image.dtype)) is not None:
        np.copyto(owned, image)
        return owned
    directory = storage_directory()

    def _prepare(fd, path, fd_box):
        with os.fdopen(fd, 'wb', buffering=0) as stream:
            fd_box[0] = None
            write_frame(stream.fileno(), image)
        return np.memmap(path, dtype=image.dtype, mode='r+', shape=image.shape)

    return _allocate_mapped_frame(directory, image.nbytes, _prepare)

@contextlib.contextmanager
def frame_region(image, key=Ellipsis, *, write=False, writeback=False):
    """Borrow one region without retaining its mapped pages after the context."""
    if image is None:
        yield None
        return
    region = image[key]
    if not isinstance(region, np.ndarray) or not region.size or (root := _mapped_base(region)) is None:
        yield region
        return
    borrowed, mapping = _reopen_mapped(region, root, write=write)
    try:
        if _owned_mappings.get(id(root)) is root:
            _owned_mappings[id(mapping)] = mapping
        yield borrowed
    finally:
        _owned_mappings.pop(id(mapping), None)
        if write and writeback and os.name == 'nt':
            with contextlib.suppress(AttributeError, OSError, ValueError):
                mapping._mmap.flush()
        if not write and mapping.nbytes >= _PAGE_RELEASE_BYTES:
            release_frame_pages(mapping)
        mapping._mmap.close()

def flush_mapped_frame(image) -> bool:
    """Request writeback of a writable mapped frame's dirty pages."""
    root = _mapped_base(image)
    if root is None or getattr(root, 'mode', None) in ('r', 'c') or (mmap_obj := getattr(root, '_mmap', None)) is None:
        return False
    try:
        mmap_obj.flush()
        return True
    except (AttributeError, OSError, ValueError):
        return False

def _byte_span(offset, itemsize, shape, strides):
    first = end = offset
    for length, stride in zip(shape, strides):
        extent = (length - 1) * stride
        if extent < 0:
            first += extent
        else:
            end += extent
    return first, end + itemsize

def _reopen_mapped(region, root, *, write):
    offset = root.offset + region.ctypes.data - root.ctypes.data
    start, stop = _byte_span(offset, region.dtype.itemsize, region.shape, region.strides)
    mapping = np.memmap(root.filename, dtype=np.uint8, mode='r+' if write else 'r', offset=start, shape=(stop - start,))
    view = np.ndarray(region.shape, dtype=region.dtype, buffer=mapping, offset=offset - start, strides=region.strides)
    if not write:
        view.flags.writeable = False
    return view, mapping

def async_upload_view(image):
    """``image`` as the host source of a non-blocking host-to-device copy."""
    if not _READ_ONLY_UPLOADS or not isinstance(image, np.ndarray) or not image.size:
        return image
    root = _mapped_base(image)
    if root is None or getattr(root, 'mode', None) in ('r', 'c') or _owned_mappings.get(id(root)) is not root:
        return image
    return _reopen_mapped(image, root, write=False)[0]

def read_ahead(image):
    """Start reading a mapped frame from disk without waiting for it."""
    if (extent := _mapped_extent(image)) is None:
        return False
    from core.resource_policy import probe_memory, ram_budget
    if ram_budget(probe_memory()) < 2 * extent[2]:
        return False
    if hasattr(os, 'posix_fadvise'):
        try:
            _read_ahead_worker().put_nowait(extent)
            return True
        except queue.Full:
            return False
    if sys.platform == 'darwin':
        return _prefetch_macos(extent)
    return _prefetch_windows(image, extent)

def _prefetch_macos(extent):
    """Best-effort F_RDADVISE read hint for a mapped frame on macOS."""
    path, offset, length = extent
    try:
        import fcntl
        import struct
        if not hasattr(fcntl, 'F_RDADVISE'):
            return False
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.fcntl(fd, fcntl.F_RDADVISE, struct.pack('qi', offset, min(length, 0x7FFFFFFF)))
            return True
        finally:
            os.close(fd)
    except (OSError, ValueError, struct.error):
        return False

def _prefetch_windows(image, extent):
    """Best-effort PrefetchVirtualMemory hint for a mapped frame (Windows 8+)."""
    try:
        import ctypes

        class _Win32MemoryRangeEntry(ctypes.Structure):
            _fields_ = [("VirtualAddress", ctypes.c_void_p), ("NumberOfBytes", ctypes.c_size_t)]

        low, high = _byte_span(int(image.__array_interface__['data'][0]), image.dtype.itemsize,
                               image.shape, image.strides)
        if high <= low:
            return False
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        prefetch = kernel32.PrefetchVirtualMemory
        try:
            prefetch.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.POINTER(_Win32MemoryRangeEntry), ctypes.c_uint32]
            prefetch.restype = ctypes.c_int
        except (AttributeError, TypeError):
            pass
        entry = _Win32MemoryRangeEntry(ctypes.c_void_p(low), ctypes.c_size_t(high - low))
        return bool(prefetch(ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.c_size_t(1),
                             ctypes.byref(entry), ctypes.c_uint32(0)))
    except (AttributeError, OSError, ValueError, KeyError):
        return False

def _mapped_offset(image, mapped):
    try:
        path = os.fsdecode(os.fspath(mapped.filename))
        pointer, base_pointer = int(image.__array_interface__['data'][0]), int(mapped.__array_interface__['data'][0])
        base_offset = int(getattr(mapped, 'offset', 0) or 0)
    except (TypeError, ValueError, KeyError):
        return None
    return path, pointer, base_offset + pointer - base_pointer

def _mapped_extent(image):
    if (not isinstance(image, np.ndarray) or not image.size or (mapped := _mapped_base(image)) is None
            or (info := _mapped_offset(image, mapped)) is None):
        return None
    path, pointer, delta = info
    low, high = _byte_span(pointer, image.dtype.itemsize, image.shape, image.strides)
    offset = delta - pointer + low
    return None if offset < 0 or high <= low else (path, offset, high - low)

def _read_ahead_worker():
    global _read_ahead_queue
    with _read_ahead_lock:
        if _read_ahead_queue is None:
            hints = queue.Queue(maxsize=2)
            threading.Thread(target=_read_ahead_loop, args=(hints,), name='frame-read-ahead', daemon=True).start()
            _read_ahead_queue = hints
        return _read_ahead_queue

def _read_ahead_loop(hints):
    while True:
        path, offset, length = hints.get()
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            end = offset + length
            for start in range(offset, end, _READ_AHEAD_PIECE):
                os.posix_fadvise(fd, start, min(_READ_AHEAD_PIECE, end - start), os.POSIX_FADV_WILLNEED)
        except OSError:
            pass
        finally:
            os.close(fd)

def _mapped_base(image):
    mapped, current, seen = None, image, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (isinstance(current, np.ndarray) and getattr(current, '_mmap', None) is not None
                and getattr(current, 'filename', None) is not None):
            mapped = current
        current = getattr(current, 'base', None)
    return mapped

def is_mapped_frame(image):
    """Whether an array borrows mapped pixels, including reopened strided views."""
    return isinstance(image, np.ndarray) and _mapped_base(image) is not None

def describe_frame(image):
    """Describe a mapped ndarray for transfer without copying its pixels."""
    if (not isinstance(image, np.ndarray) or image.dtype.hasobject or image.dtype.itemsize <= 0
            or (mapped := _mapped_base(image)) is None or (info := _mapped_offset(image, mapped)) is None):
        return None
    raw_path, _, offset = info
    try:
        path = os.path.abspath(raw_path)
    except (TypeError, ValueError):
        return None
    if offset < 0 or not os.path.isfile(path):
        return None
    dtype = image.dtype.str if image.dtype.fields is None else image.dtype.descr
    return {'path': path, 'shape': tuple(int(v) for v in image.shape), 'dtype': dtype,
            'offset': offset, 'strides': tuple(int(v) for v in image.strides)}

def _close_mapping(mapping):
    size = _mapped_frame_bytes(mapping)
    try:
        mapping.close()
    finally:
        if size >= _TRIM_BYTES:
            trim_working_set()

def _release_mapping(mapping, key):
    _release(mapping, key, None)

def _cleanup_directory(description):
    if (directory := description.get('cleanup_directory')) is None:
        return None
    try:
        value = os.fspath(directory)
    except TypeError as exc:
        raise ValueError('Frame cleanup_directory is not a path') from exc
    return None if value in ('', b'') else os.fsdecode(value)

def _check_cleanup_directory(directory, path):
    if directory is not None and _file_key(directory) != _file_key(os.path.dirname(path)):
        raise ValueError('Frame cleanup_directory must contain the frame file')
    return directory

def open_frame(description, *, owned=False):
    """Reopen a mapped frame read without copying pixels."""
    path, dtype = os.fsdecode(os.fspath(description['path'])), np.dtype(description['dtype'])
    if dtype.hasobject or dtype.itemsize <= 0:
        raise ValueError('Frame description requires nonobjective numeric storage')
    try:
        shape = tuple(operator.index(v) for v in description['shape'])
        strides = tuple(operator.index(v) for v in description['strides'])
        offset = operator.index(description['offset'])
    except (TypeError, ValueError) as exc:
        raise ValueError('Frame description has nonnumeric layout') from exc
    if len(shape) != len(strides):
        raise ValueError('Frame description shape and strides disagree')
    if any(v < 0 for v in shape) or offset < 0:
        raise ValueError('Frame description has a negative extent')
    cleanup, adopt, file_size = _check_cleanup_directory(_cleanup_directory(description), path), bool(owned), os.path.getsize(path)
    if math.prod(shape) == 0:
        if offset > file_size:
            raise ValueError('Frame description exceeds its file')
        image = np.empty(shape, dtype=dtype)
        image.flags.writeable = False
        if adopt:
            weakref.finalize(image, _release_file, _own_file(path, cleanup), None)
        return image
    first, end = _byte_span(offset, dtype.itemsize, shape, strides)
    if first < 0 or end > file_size:
        raise ValueError('Frame description exceeds its file')
    mapping = np.memmap(path, dtype=np.uint8, mode='r', offset=first, shape=(end - first,))
    anchor = np.ndarray(shape=(1,), dtype=dtype, buffer=mapping, offset=offset - first)
    image = np.lib.stride_tricks.as_strided(anchor, shape=shape, strides=strides, writeable=False)
    if adopt:
        weakref.finalize(mapping, _release_mapping, mapping._mmap, _own_file(path, cleanup))
        _owned_mappings[id(mapping)] = mapping
    else:
        weakref.finalize(mapping, _close_mapping, mapping._mmap)
    return image
