import re

import pytest

from test_publish_release import FakeGitHub
from tools import publish_release as publisher
from tools.build_update_delta import build_delta
from utils.release_delta import EXECUTABLES, delta_name


def test_verified_draft_can_be_held_for_release_acceptance(monkeypatch, tmp_path):
    directory = tmp_path / 'release'
    directory.mkdir()
    asset = directory / 'OpenFocus-v2.1.5-linux-x86_64.tar.gz'
    asset.write_bytes(b'package')
    notes = tmp_path / 'notes'
    notes.write_text('Release notes\n', encoding='utf-8')
    gh = FakeGitHub(tmp_path)
    monkeypatch.setattr(publisher, 'local_assets', lambda *_: [publisher.record(asset)])
    monkeypatch.setattr(publisher, 'command', gh.command)
    monkeypatch.setattr(publisher, 'get_release', lambda *_: gh.release)
    monkeypatch.setattr(publisher, 'tag_commit', lambda *_: gh.sha)

    publisher.publish(directory, notes, 'owner/repo', 'v2.1.5', '2.1.5', gh.sha, 7, 1, keep_draft=True)

    assert gh.release['draft'] is True
    downloaded = {call[call.index('--pattern') + 1] for call in gh.commands if call[2] == 'download'}
    assert downloaded == {'OpenFocus-v2.1.5-build.json', asset.name}
    assert not any('--draft=false' in call for call in gh.commands)


@pytest.mark.parametrize('missing_platform', EXECUTABLES)
@pytest.mark.parametrize('tag,required_base,older_base', [
    ('v2.1.5', 'v2.1.4', 'v2.1.3'),
    ('v2.1.6', 'v2.1.5', 'v2.1.4'),
    ('v2.1.7', 'v2.1.6', 'v2.1.5'),
    ('v2.1.8', 'v2.1.7', 'v2.1.6'),
    ('v2.1.9', 'v2.1.8', 'v2.1.7'),
    ('v2.2.0', 'v2.1.9', 'v2.1.8'),
    ('v2.2.1', 'v2.2.0', 'v2.1.9'),
    ('v2.2.2', 'v2.2.1', 'v2.2.0'),
    ('v2.2.3', 'v2.2.2', 'v2.2.1'),
    ('v2.2.4', 'v2.2.3', 'v2.2.2'),
])
def test_release_gate_requires_the_exact_delta_for_each_platform(
        tmp_path, missing_platform, tag, required_base, older_base):
    base, target, directory = (tmp_path / name for name in ('base', 'target', 'staged'))
    for path in (base, target, directory):
        path.mkdir()
    for executable in EXECUTABLES.values():
        for path, content in ((base, b'base'), (target, b'target')):
            entry = path / executable
            entry.parent.mkdir(parents=True, exist_ok=True)
            entry.write_bytes(content)
            entry.chmod(0o755)
    for platform in EXECUTABLES:
        base_tag = older_base if platform == missing_platform else required_base
        patch = directory / delta_name(tag, base_tag, platform)
        build_delta(base, target, patch, base_tag=base_tag, target_tag=tag, platform=platform)

    required = delta_name(tag, required_base, missing_platform)
    sizes = dict.fromkeys(EXECUTABLES, 4096)
    if missing_platform == 'macos-x86_64' and not publisher.macos_intel_required(required_base):
        # Bases that predate Intel macOS builds cannot provide an Intel delta.
        assert required not in publisher._validate_delta_assets(directory, tag, sizes)
        return
    with pytest.raises(ValueError, match=re.escape(required)):
        publisher._validate_delta_assets(directory, tag, sizes)
    build_delta(base, target, directory / required, base_tag=required_base, target_tag=tag, platform=missing_platform)
    assert required in publisher._validate_delta_assets(directory, tag, sizes)
