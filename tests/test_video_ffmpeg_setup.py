"""Focused tests for opt-in FFmpeg installation and configuration."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from subprocess import CompletedProcess
from zipfile import ZipFile
import hashlib
import os

import pytest

from utils import video_ffmpeg


_ENCODER_LIST = b' V....D libx264\n V....D libx265\n V....D libvpx-vp9\n VFS... prores_ks\n'


@pytest.fixture
def ffmpeg_download(tmp_path, monkeypatch):
    executable = 'ffmpeg-test.exe'
    payload = b'FFmpeg fixture'
    wheel_bytes = BytesIO()
    with ZipFile(wheel_bytes, 'w') as wheel_file:
        wheel_file.writestr(f'imageio_ffmpeg/binaries/{executable}', payload)
        wheel_file.writestr('imageio_ffmpeg/__init__.py', 'unexpected install')
    archive = wheel_bytes.getvalue()
    wheel = video_ffmpeg.FFmpegWheel(
        'fixture', 'test', hashlib.sha256(archive).hexdigest(), len(archive),
        executable, hashlib.sha256(payload).hexdigest(),
    )
    runs = []

    def run(args, **kwargs):
        runs.append(Path(args[0]).read_bytes())
        return CompletedProcess(args, 0, stdout=_ENCODER_LIST)

    monkeypatch.setenv('OPENFOCUS_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(video_ffmpeg, 'available_wheel', lambda: wheel)
    monkeypatch.setattr(video_ffmpeg, 'open_url', lambda *a, **kw: BytesIO(archive))
    monkeypatch.setattr(video_ffmpeg.subprocess, 'run', run)
    return wheel, payload, runs


def test_install_publishes_only_verified_executable_and_selects_it(tmp_path, ffmpeg_download):
    wheel, payload, runs = ffmpeg_download
    ffmpeg_dir = tmp_path / 'ffmpeg'
    ffmpeg_dir.mkdir()
    (ffmpeg_dir / 'executable.txt').write_text(str(tmp_path / 'older.exe'), encoding='utf-8')
    progress = []
    executable = video_ffmpeg.install_ffmpeg(progress=progress.append)
    assert list(ffmpeg_dir.iterdir()) == [executable]
    assert executable == ffmpeg_dir / wheel.executable
    assert os.access(executable, os.X_OK)
    assert executable.read_bytes() == payload
    assert video_ffmpeg.find_ffmpeg_exe() == str(executable)
    assert runs == [payload]
    assert progress[-1] == 100


@pytest.mark.parametrize('bad_hash', ['wheel_hash', 'executable_hash'])
def test_bad_hash_cannot_run_or_replace_existing_ffmpeg(tmp_path, monkeypatch, ffmpeg_download, bad_hash):
    wheel, _, runs = ffmpeg_download
    monkeypatch.setattr(video_ffmpeg, 'available_wheel', lambda: replace(wheel, **{bad_hash: '0' * 64}))
    ffmpeg_dir = tmp_path / 'ffmpeg'
    ffmpeg_dir.mkdir()
    existing = ffmpeg_dir / wheel.executable
    existing.write_bytes(b'previous executable')
    with pytest.raises(ValueError, match='checksum'):
        video_ffmpeg.install_ffmpeg()
    assert runs == []
    assert list(ffmpeg_dir.iterdir()) == [existing]
    assert existing.read_bytes() == b'previous executable'


def test_cancel_after_download_cleans_staging_and_keeps_config(tmp_path, ffmpeg_download):
    _, _, runs = ffmpeg_download
    ffmpeg_dir = tmp_path / 'ffmpeg'
    ffmpeg_dir.mkdir()
    config = ffmpeg_dir / 'executable.txt'
    config.write_text('previous executable', encoding='utf-8')
    progress = []
    with pytest.raises(video_ffmpeg.FFmpegInstallCancelled):
        video_ffmpeg.install_ffmpeg(progress=progress.append, cancelled=lambda: bool(progress))
    assert list(ffmpeg_dir.iterdir()) == [config]
    assert config.read_text(encoding='utf-8') == 'previous executable'
    assert runs == []


def test_missing_managed_encoder_preserves_previous_selection(tmp_path, monkeypatch, ffmpeg_download):
    def run(args, **kwargs):
        return CompletedProcess(args, 0, stdout=b' V....D libx264\n')

    monkeypatch.setattr(video_ffmpeg.subprocess, 'run', run)
    chosen = tmp_path / 'FFmpeg 日本語.exe'
    chosen.write_bytes(b'older custom executable')
    chosen.chmod(0o700)
    assert video_ffmpeg.configure_ffmpeg(str(chosen)) == chosen
    with pytest.raises(ValueError, match='prores_ks'):
        video_ffmpeg.install_ffmpeg()
    assert video_ffmpeg.find_ffmpeg_exe() == str(chosen)
    assert [path.name for path in (tmp_path / 'ffmpeg').iterdir()] == ['executable.txt']


@pytest.mark.parametrize(('system', 'machine', 'tag'), [
    ('darwin', 'arm64', 'macosx_12_0_arm64'),
    ('darwin', 'x86_64', 'macosx_10_13_x86_64'),
    ('linux', 'x86_64', 'manylinux_2_28_x86_64'),
])
def test_available_wheel_matches_the_host(monkeypatch, system, machine, tag):
    monkeypatch.setattr(video_ffmpeg.sys, 'platform', system)
    monkeypatch.setattr(video_ffmpeg.platform, 'machine', lambda: machine)
    wheel = video_ffmpeg.available_wheel()
    assert wheel is not None and wheel.platform_tag == tag
