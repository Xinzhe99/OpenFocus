"""Release publication is gated on immutable identity and verified draft assets."""
from types import SimpleNamespace

import pytest

from tools import publish_release as publisher


class FakeGitHub:
    def __init__(self, tmp_path):
        self.root, self.release, self.content = tmp_path, None, {}
        self.calls, self.commands, self.sha, self.fail_upload = [], [], 'a' * 40, None

    def command(self, *args, **kwargs):
        op = args[2]
        self.calls.append(op)
        self.commands.append(args)
        if op == 'create':
            self.release = {'draft': True, 'prerelease': '--prerelease' in args, 'tag_name': args[3], 'assets': []}
        elif op == 'upload':
            path = publisher.Path(args[4])
            if path.name == self.fail_upload:
                raise RuntimeError('upload failed')
            self.content[path.name] = path.read_bytes()
            self.refresh()
        elif op == 'delete-asset':
            del self.content[args[4]]
            self.refresh()
        elif op == 'download':
            name, dest = args[args.index('--pattern') + 1], args[args.index('--dir') + 1]
            (publisher.Path(dest) / name).write_bytes(self.content[name])
        elif op == 'edit':
            self.release['prerelease'] = '--prerelease=true' in args
            if '--draft=false' in args:
                self.release['draft'] = False
            else:
                self.release['name'] = args[args.index('--title') + 1]
                self.release['body'] = publisher.Path(args[args.index('--notes-file') + 1]).read_text(encoding='utf-8')
        return SimpleNamespace(stdout='', stderr='', returncode=0)

    def refresh(self):
        self.release['assets'] = [{'name': n, 'size': len(d), 'digest': None} for n, d in self.content.items()]


def _setup(monkeypatch, tmp_path):
    directory = tmp_path / 'release'
    directory.mkdir(parents=True)
    (directory / 'notes').write_text('Release notes\n', encoding='utf-8')
    names = ('OpenFocus-v1.0.0-one', 'OpenFocus-v1.0.0-two')
    for name in names:
        (directory / name).write_bytes(name.encode())
    records = [publisher.record(directory / name) for name in names]
    gh = FakeGitHub(tmp_path)
    monkeypatch.setattr(publisher, 'local_assets', lambda *_: records)
    monkeypatch.setattr(publisher, 'command', gh.command)
    monkeypatch.setattr(publisher, 'get_release', lambda *_: gh.release)
    monkeypatch.setattr(publisher, 'tag_commit', lambda *_: gh.sha)
    return directory, gh


def _run(directory, tag='v1.0.0'):
    publisher.publish(directory, directory / 'notes', 'owner/repo', tag, '1.0.0', 'a' * 40, 7, 1)


def test_draft_verified_retry_and_failure_guards(monkeypatch, tmp_path):
    directory, gh = _setup(monkeypatch, tmp_path)
    gh.fail_upload = 'OpenFocus-v1.0.0-two'
    with pytest.raises(RuntimeError, match='upload failed'):
        _run(directory)
    assert gh.release['draft'] is True and 'edit' not in gh.calls
    gh.fail_upload = None
    _run(directory)
    assert gh.release['draft'] is False and gh.calls[-1] == 'edit' and len(gh.release['assets']) == 3
    gh.calls.clear()
    _run(directory)
    assert set(gh.calls) == {'download'}

    gh.content['OpenFocus-v1.0.0-one'] = b'bad'
    gh.refresh()
    gh.calls.clear()
    with pytest.raises(ValueError, match='remote asset mismatch'):
        _run(directory)
    assert set(gh.calls) == {'download'}


def test_new_draft_appears_after_creation_and_prerelease_rules(monkeypatch, tmp_path):
    directory, gh = _setup(monkeypatch, tmp_path)
    invisible = [True, True]

    def get_release(*_):
        return None if (gh.release is not None and invisible and invisible.pop()) else gh.release

    monkeypatch.setattr(publisher, 'get_release', get_release)
    monkeypatch.setattr(publisher.time, 'sleep', lambda _: None)
    _run(directory)
    assert not invisible and gh.release['draft'] is False

    directory2, gh2 = _setup(monkeypatch, tmp_path / 'beta')
    tag = 'v1.0.0-beta.1'
    _run(directory2, tag)
    assert gh2.release['draft'] is False and gh2.release['prerelease'] is True
    pub_cmds = [a for a in gh2.commands if a[2] in ('create', 'edit')]
    assert all('--latest=false' in a for a in pub_cmds)
    assert '--prerelease' in pub_cmds[0] and all('--prerelease=true' in a for a in pub_cmds[1:])
    gh2.calls.clear()
    _run(directory2, tag)
    assert set(gh2.calls) == {'download'}
    gh2.release['prerelease'] = False
    with pytest.raises(ValueError, match='prerelease status'):
        _run(directory2, tag)


def test_tag_move_and_public_identity_guards(monkeypatch, tmp_path):
    directory, gh = _setup(monkeypatch, tmp_path)
    gh.sha = 'b' * 40
    with pytest.raises(ValueError, match='tag moved'):
        _run(directory)
    assert gh.calls == []

    gh.sha = 'a' * 40
    original_verify = publisher.verify_remote

    def verify_then_move(*args):
        original_verify(*args)
        gh.sha = 'b' * 40

    with monkeypatch.context() as remote:
        remote.setattr(publisher, 'verify_remote', verify_then_move)
        with pytest.raises(ValueError, match='tag moved'):
            _run(directory)
    assert gh.release['draft'] is True

    directory, gh = _setup(monkeypatch, tmp_path / 'public')
    gh.release = {'draft': False, 'prerelease': False, 'tag_name': 'v1.0.0', 'assets': []}
    with pytest.raises(KeyError):
        _run(directory)
    assert gh.calls == ['download']


@pytest.mark.parametrize(('tag', 'required'), [
    ('v1.76.0', False), ('v1.77.0-beta.7', False), ('v1.77.0', True), ('v2.1.7', True),
])
def test_release_inventory_includes_linux_and_preserves_legacy(tmp_path, tag, required):
    from tools.release_archives import stage_windows

    zip_file, setup_file, recovery = (tmp_path / n for n in (f'OpenFocus-{tag}-windows-x64.zip', f'OpenFocus-{tag}-setup.exe', 'join-openfocus-parts.ps1'))
    for path in (zip_file, setup_file, recovery):
        path.write_bytes(b'asset' * 4096 if tag == 'v2.1.7' else b'asset')
    directory = tmp_path / 'release'
    stage_windows(tag, zip_file, setup_file, directory, recovery)
    for suffix in ('macos.dmg', 'macos-arm64.zip'):
        (directory / f'OpenFocus-{tag}-{suffix}').write_bytes(b'macos' * 4096 if tag == 'v2.1.7' else b'macos')
    if tag == 'v2.1.7':
        with pytest.raises(ValueError, match='macOS Intel assets must be staged together'):
            publisher.local_assets(directory, tag)
    elif required:
        with pytest.raises(ValueError, match='missing staged assets'):
            publisher.local_assets(directory, tag)
    else:
        assert not any(item['name'].endswith('-linux-x86_64.tar.gz') for item in publisher.local_assets(directory, tag))
    linux = directory / f'OpenFocus-{tag}-linux-x86_64.tar.gz'
    intel_dmg, intel_zip = (directory / f'OpenFocus-{tag}-macos-x86_64.{suffix}' for suffix in ('dmg', 'zip'))
    intel_dmg.write_bytes(b'intel dmg')
    with pytest.raises(ValueError, match='macOS Intel assets must be staged together'):
        publisher.local_assets(directory, tag)
    intel_zip.write_bytes(b'intel zip')
    linux.write_bytes(b'linux desktop' * 4096 if tag == 'v2.1.7' else b'linux desktop')
    if tag == 'v2.1.7':
        from tools.build_update_delta import build_delta
        from utils.release_delta import EXECUTABLES, delta_name

        base_dir, target_dir = tmp_path / 'delta-base', tmp_path / 'delta-target'
        for executable in EXECUTABLES.values():
            for path, content in ((base_dir, b'base'), (target_dir, b'target')):
                entry = path / executable
                entry.parent.mkdir(parents=True, exist_ok=True)
                entry.write_bytes(content)
                entry.chmod(0o755)
        for platform in ('windows-x64', 'macos-arm64', 'linux-x86_64'):
            build_delta(base_dir, target_dir, directory / delta_name(tag, 'v2.1.6', platform),
                        base_tag='v2.1.6', target_tag=tag, platform=platform)
    assert publisher.record(linux) in publisher.local_assets(directory, tag)
    assert publisher.record(intel_zip) in publisher.local_assets(directory, tag)
    linux.write_bytes(b'')
    if tag == 'v2.1.7':
        with pytest.raises(ValueError, match='delta is not smaller than full asset'):
            publisher.local_assets(directory, tag)
    else:
        with pytest.raises(ValueError, match='missing or empty asset'):
            publisher.local_assets(directory, tag)


def test_direct_bases_exclude_same_newer_draft_and_unrelated_beta():
    def pub(tag, pre=False, draft=False):
        return dict(tag_name=tag, prerelease=pre, draft=draft)

    releases = [pub('v2.0.2'), pub('v2.0.0'), pub('v1.99.0'), pub('v2.0.1', draft=True),
                pub('v2.0.1-beta.2', True), pub('v2.0.1-beta.3', True), pub('v2.0.1-beta.10', True),
                pub('v2.0.0-beta.20', True), pub('v2.0.1-beta.11')]
    # Stables arrive newest first; the newest same-version beta rides along.
    assert publisher.select_delta_bases(releases, 'v2.0.1-beta.3', 'v2.0.0') == [
        'v2.0.0', 'v1.99.0', 'v2.0.1-beta.2']
    assert publisher.select_delta_bases(releases, 'v2.0.1', 'v2.0.0') == ['v2.0.0', 'v1.99.0', 'v2.0.1-beta.10']
    assert publisher.select_delta_bases(releases, 'v2.0.0-preview.45', 'v2.0.0') == ['v2.0.0']


def test_select_delta_bases_covers_five_recent_stables_newest_first():
    def pub(tag, pre=False, draft=False):
        return dict(tag_name=tag, prerelease=pre, draft=draft)

    releases = [pub(f'v2.1.{minor}') for minor in (8, 7, 6, 5, 4, 3, 2)]
    releases += [pub('v2.0.9'), pub('v2.1.9', draft=True), pub('v2.1.9-beta.4', True)]
    bases = publisher.select_delta_bases(releases, 'v2.1.9', 'v2.0.0')
    # The five most recent published stables, newest first, drop the older
    # versions, and the same-version beta is appended last.
    assert bases == ['v2.1.8', 'v2.1.7', 'v2.1.6', 'v2.1.5', 'v2.1.4', 'v2.1.9-beta.4']
    assert publisher.RECENT_DELTA_BASE_COUNT == 5
    assert publisher.REQUIRED_DELTA_BASES['v2.1.9'] == 'v2.1.8'
    assert publisher.select_delta_bases(releases, 'v2.1.9', 'v2.0.0', max_stable=2) == [
        'v2.1.8', 'v2.1.7', 'v2.1.9-beta.4']


def test_downloaded_split_base_uses_github_digests_and_skips_setup(tmp_path, monkeypatch):
    from tools import release_archives

    tag, remote = 'v2.0.0', tmp_path / 'remote'
    remote.mkdir()
    portable, setup, recovery = tmp_path / f'OpenFocus-{tag}-windows-x64.zip', tmp_path / f'OpenFocus-{tag}-setup.exe', tmp_path / 'join-openfocus-parts.ps1'
    portable.write_bytes(b'windows split portable asset')
    setup.write_bytes(b'setup')
    recovery.write_bytes(b'recover')
    release_archives.stage_windows(tag, portable, setup, remote, recovery, limit=20, part_size=15)
    real_reassemble = publisher.reassemble
    monkeypatch.setattr(publisher, 'load_manifest', lambda p: release_archives.load_manifest(p, limit=20))
    monkeypatch.setattr(publisher, 'reassemble', lambda *a, **kw: real_reassemble(*a, limit=20, **kw))
    meta = [{'name': p.name, 'size': p.stat().st_size, 'digest': 'sha256:' + publisher.sha256_file(p)}
            for p in sorted(remote.iterdir())]
    monkeypatch.setattr(publisher, 'api', lambda *_: {'id': 42, 'tag_name': tag, 'draft': False, 'prerelease': False})
    monkeypatch.setattr(publisher, 'release_assets', lambda *_: meta)
    downloads = []
    monkeypatch.setattr(publisher, 'command', lambda *a: (
        (publisher.Path(a[a.index('--dir') + 1]) / a[a.index('--pattern') + 1]).write_bytes((remote / a[a.index('--pattern') + 1]).read_bytes()),
        downloads.append(a[a.index('--pattern') + 1]),
    ))
    local = tmp_path / 'local'
    local.mkdir()
    assert publisher._base_archive('o/r', tag, 'windows-x64', local).read_bytes() == portable.read_bytes()
    assert set(downloads) == {f'{portable.name}.part001', f'{portable.name}.part002', f'OpenFocus-{tag}-windows-assets.json'}
    (remote / f'{portable.name}.part001').write_bytes(b'X' * 15)
    with pytest.raises(ValueError, match='differs from GitHub'):
        publisher._base_archive('o/r', tag, 'windows-x64', local)


def test_publish_patch_identity_and_matching_legacy_bytes(tmp_path):
    import zipfile
    from tools.build_update_delta import build_bridge, build_delta
    from utils.release_delta import delta_name, legacy_patch_name

    base_tag, tag, platform = 'v2.0.0', 'v2.0.1', 'windows-x64'
    base, target, directory = (tmp_path / n for n in ('base', 'target', 'staged'))
    for p in (base, target, directory):
        p.mkdir()
    (base / 'OpenFocus.exe').write_bytes(b'base')
    (target / 'OpenFocus.exe').write_bytes(b'target')
    patch, helper, full_sizes = directory / delta_name(tag, base_tag, platform), tmp_path / 'OpenFocus-Patch.exe', {platform: 4096}
    helper.write_bytes(b'helper')
    build_delta(base, target, patch, base_tag=base_tag, target_tag='v2.0.2', platform=platform)
    with pytest.raises(ValueError, match='manifest identity differs'):
        publisher._validate_delta_assets(directory, tag, full_sizes)
    patch.unlink()
    build_delta(base, target, patch, base_tag=base_tag, target_tag=tag, platform=platform)
    assert publisher._validate_delta_assets(directory, tag, full_sizes) == [patch.name]
    build_bridge(patch, helper, directory)
    legacy = directory / legacy_patch_name(tag, platform)
    assert publisher._validate_delta_assets(directory, tag, full_sizes) == [patch.name, legacy.name]
    with zipfile.ZipFile(legacy, 'w') as zf:
        zf.writestr(helper.name, helper.read_bytes())
        zf.writestr('README.txt', b'Instructions')
        zf.writestr(patch.name, b'x' * patch.stat().st_size)
    with pytest.raises(ValueError, match='differs from standalone patch'):
        publisher._validate_delta_assets(directory, tag, full_sizes)


def test_verify_release_update_installs_qt_bridges_before_update_manager(tmp_path):
    """Published baseline updaters expect desktop QSettings (via install_qt_bridges)."""
    import sys

    fake_src = tmp_path / 'baseline'
    (fake_src / 'ui').mkdir(parents=True)
    (fake_src / 'ui' / '__init__.py').write_text('', encoding='utf-8')
    (fake_src / 'ui' / 'qt_runtime.py').write_text(
        'def install_qt_bridges():\n    raise RuntimeError("bridges-installed")\n',
        encoding='utf-8',
    )
    from tools import verify_release_update
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules)
                     if k in {'ui', 'ui.qt_runtime'}}
    saved_path = list(sys.path)
    try:
        with pytest.raises(RuntimeError, match='bridges-installed'):
            verify_release_update.run(fake_src, tmp_path, tmp_path, tmp_path / 'patch.zip', tmp_path / 'out')
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k in {'ui', 'ui.qt_runtime'}:
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
