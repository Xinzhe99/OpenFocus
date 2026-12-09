"""Release identity, archive splitting/mirroring, workflow gates, and delta staging tests."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import zipfile

import pytest
import yaml

from tools import release_archives as ra, release_metadata as rm
from tools.build_update_delta import build_delta
from utils import release_delta as delta
from utils.updater import DownloadCancelled

LABEL = "v1.2.3"
ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _write(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _stage(tmp_path: Path, zip_size: int = 21, setup_size: int = 19, limit: int = 20, part_size: int = 8):
    zip_path = _write(tmp_path / f"OpenFocus-{LABEL}-windows-x64.zip", b"z" * zip_size)
    setup_path = _write(tmp_path / f"OpenFocus-{LABEL}-setup.exe", b"s" * setup_size)
    recovery = _write(tmp_path / "join.ps1", b"# recovery")
    out = tmp_path / "out"
    manifest = ra.stage_windows(LABEL, zip_path, setup_path, out, recovery, limit=limit, part_size=part_size)
    return zip_path, setup_path, out, manifest


def _mirror_fixture(tmp_path: Path, tag: str = LABEL):
    directory = tmp_path / "assets"
    files = {ra.expected_name(tag, key): key.encode() for key in (*ra.WINDOWS_KEYS, *ra.MACOS_NAMES)}
    assets = []
    for name, content in files.items():
        _write(directory / name, content)
        assets.append({"name": name, "size": len(content), "digest": "sha256:" + _digest(content),
                       "browser_download_url": f"https://github.com/o/r/releases/download/{tag}/{name}"})
    release = {"tag_name": tag, "draft": False, "prerelease": False, "assets": assets}
    release_path = _write(tmp_path / "release.json", json.dumps(release).encode())
    releases_path = _write(tmp_path / "releases.json", b"[]")
    return directory, files, release, release_path, releases_path


class WorkflowLoader(yaml.SafeLoader):
    pass


# GitHub's `on` key is a string, not YAML 1.1's boolean True.
WorkflowLoader.yaml_implicit_resolvers = {
    k: [item for item in v if item[0] != "tag:yaml.org,2002:bool"]
    for k, v in deepcopy(yaml.SafeLoader.yaml_implicit_resolvers).items()
}
WorkflowLoader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$", re.I), list("tTfF"))


def workflow(name: str):
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=WorkflowLoader)


def expression(value, context):
    """Evaluate the small GitHub expression subset used by these gates."""
    if not isinstance(value, str):
        return value
    value = value.strip()
    if value.startswith("${{") and value.endswith("}}"):
        value = value[3:-2].strip()
    tokens = re.findall(r"\s*(\|\||&&|==|!=|!|\(|\)|'[^']*'|[A-Za-z_][\w.-]*)", value)
    assert "".join(tokens) == re.sub(r"\s+", "", value), f"unsupported expression: {value}"
    pos = 0

    def primary():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "!":
            return not bool(primary())
        if tok == "(":
            res = disjunction()
            assert tokens[pos] == ")"
            pos += 1
            return res
        if tok == "always":
            assert tokens[pos:pos + 2] == ["(", ")"]
            pos += 2
            return True
        if tok.startswith("'"):
            return tok[1:-1]
        if tok in ("true", "false"):
            return tok == "true"
        res = context
        for part in tok.split("."):
            res = res.get(part, "") if isinstance(res, dict) else ""
        return res

    def comparison():
        nonlocal pos
        left = primary()
        if pos < len(tokens) and tokens[pos] in ("==", "!="):
            op = tokens[pos]
            pos += 1
            right = primary()
            return left == right if op == "==" else left != right
        return left

    def binary(ops, sub):
        nonlocal pos
        res = sub()
        while pos < len(tokens) and tokens[pos] in ops:
            op = tokens[pos]
            pos += 1
            right = sub()
            res = (right if res else res) if op == "&&" else (res if res else right)
        return res

    def disjunction():
        return binary(("||",), lambda: binary(("&&",), comparison))

    res = disjunction()
    assert pos == len(tokens), value
    return res


def checkout(job):
    return next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))


@pytest.fixture(scope="module")
def bash():
    if sys.platform == "win32":
        git = shutil.which("git")
        assert git, "Git is required to locate Git for Windows Bash"
        git_dir = Path(git).resolve().parent
        executable = next((str(p / "bin" / "bash.exe") for p in (git_dir.parent, git_dir.parent.parent)
                           if (p / "bin" / "bash.exe").is_file()), None)
    else:
        executable = shutil.which("bash")
    assert executable, "Bash is required to exercise release workflow scripts"
    probe = subprocess.run([executable, "-c", "exit 0"], capture_output=True)
    assert probe.returncode == 0, (probe.stdout, probe.stderr)
    return executable


@pytest.fixture
def bundles(tmp_path):
    base, target = tmp_path / "installed", tmp_path / "target"
    for root, tag, exe in ((base, "v2.0.0", b"old"), (target, "v2.0.1", b"new")):
        runtime = root / f"_openfocus_runtime_{tag}"
        runtime.mkdir(parents=True)
        (root / "OpenFocus.exe").write_bytes(exe)
        (runtime / "shared.dll").write_bytes(hashlib.shake_256(b"identical runtime").digest(1024 * 1024))
    (base / "old.dll").write_bytes(b"obsolete runtime")
    (base / "OpenFocusData").mkdir()
    (base / "OpenFocusData" / "project.ofproj").write_bytes(b"local project")
    (target / "OpenFocus.portable").touch()
    (target / "docs.txt").write_bytes(b"new docs")
    patch = tmp_path / "update.zip"
    opts = dict(base_tag="v2.0.0", target_tag="v2.0.1", platform="windows-x64")
    build_delta(base, target, patch, **opts)
    return base, target, patch, opts


def test_release_identity_resolution_and_cli(tmp_path, monkeypatch):
    assert rm.resolve_identity("refs/tags/v1.75.3", "v1.75.3", "42", "1.75.3") == {
        "version": "1.75.3", "label": "v1.75.3", "channel": "release", "tag": "v1.75.3"}
    assert rm.resolve_identity("refs/tags/v1.77.0-beta.1", "v1.77.0-beta.1", "42", "1.77.0") == {
        "version": "1.77.0", "label": "v1.77.0-beta.1", "channel": "beta", "tag": "v1.77.0-beta.1"}

    for bad_tag in ("v1.77.1-beta.1", "v1.77.0-beta.0", "v1.77.0-beta.01", "v1.77.0-beta.x",
                    "v1.77.0-rc.1", "v1.77.0-beta.1-extra"):
        with pytest.raises(rm.ReleaseIdentityError):
            rm.resolve_identity("refs/tags/" + bad_tag, bad_tag, "42", "1.77.0")
    for reserved in ("1.77.0.999999999.4", "1.999999999.01", "1.0999999999.4",
                     "999999999.1", "1.77.0.999999999", "1.77.0.999999999.0"):
        with pytest.raises(rm.ReleaseIdentityError, match="reserved beta alias"):
            rm.resolve_identity("refs/tags/v" + reserved, "v" + reserved, "42", reserved)
    for valid in ("1.77.0", "1.77.0.4", "1.77.0.999999998.0"):
        assert rm.resolve_identity("refs/tags/v" + valid, "v" + valid, "42", valid)["tag"] == "v" + valid

    for kwargs, match in (
        (("refs/tags/v1.77.0", "v1.77.0-beta.1", "42", "1.77.0"), "ref and tag name"),
        (("refs/tags/v1.75.4", "v1.75.4", "42", "1.75.3"), "APP_VERSION"),
        (("refs/heads/main", "main", "", "1.75.3", ""), "RUN_NUMBER"),
        (("refs/heads/main", "main", "1", "1.75.3/evil"), "dotted numeric"),
    ):
        with pytest.raises(rm.ReleaseIdentityError, match=match):
            rm.resolve_identity(*kwargs)

    preview = rm.resolve_identity("refs/heads/feature/gpu-preview", "feature/gpu-preview", "421", "1.75.3")
    assert preview["channel"] == "preview" and preview["label"] == "v1.75.3-preview.421" and preview["tag"] == ""
    assert rm.SAFE_LABEL_RE.fullmatch(preview["label"])
    assert rm.resolve_identity("refs/heads/main", "main", "", "1.75.3", "a1b2c3d4e5f60718")["label"] == "v1.75.3-preview.a1b2c3d4"

    for idx, (ref, name, expected) in enumerate((
        ("refs/tags/v1.77.0-beta.1", "v1.77.0-beta.1", "-beta.1"),
        ("refs/tags/v1.77.0", "v1.77.0", ""),
        ("refs/heads/main", "main", ""),
    )):
        marker = tmp_path / f"build_identity_{idx}.py"
        assert rm.main(["--version", "1.77.0", "--ref", ref, "--ref-name", name,
                        "--run-number", "123", "--write-build-identity", str(marker)]) == 0
        ns = {}
        exec(marker.read_text(encoding="utf-8"), ns)
        assert ns["BETA_SUFFIX"] == expected

    output = tmp_path / "github-output"
    assert rm.main(["--version", "1.75.3", "--ref", "refs/heads/main", "--ref-name", "main",
                    "--run-number", "7", "--sha", "deadbeef", "--github-output", str(output)]) == 0
    assert dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines()) == {
        "version": "1.75.3", "label": "v1.75.3-preview.7", "channel": "preview", "tag": ""}
    assert rm.main(["--version", "1.75.3", "--ref", "refs/tags/v1.75.4", "--ref-name", "v1.75.4"]) == 1

    out_sha = tmp_path / "output-sha"
    sha_args = ["--version", "1.75.3", "--ref", "refs/tags/v1.75.3", "--ref-name", "v1.75.3", "--github-output", str(out_sha)]
    assert rm.main(sha_args + ["--checkout-sha", "deadbeef"]) == 1
    assert rm.main(sha_args + ["--checkout-sha", "a" * 40]) == 0
    assert "sha=" + "a" * 40 in out_sha.read_text()


@pytest.mark.parametrize("event,ref,tag,overrides,tag_sha,error", [
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", {}, "a" * 40, ""),
    ("workflow_dispatch", "refs/heads/feature", "v2.1.5", {}, "a" * 40, "on main"),
    ("workflow_dispatch", "refs/tags/v2.1.5", "v2.1.5", {}, "a" * 40, "on main"),
    ("push", "refs/heads/main", "v2.1.5", {}, "a" * 40, "workflow_dispatch"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5-beta.1", {}, "a" * 40, "stable version tag"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", None, "a" * 40, "published stable"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", {"draft": True}, "a" * 40, "published stable"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", {"prerelease": True}, "a" * 40, "published stable"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", {"published_at": None}, "a" * 40, "published stable"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", {"tag_name": "v2.1.4"}, "a" * 40, "published stable"),
    ("workflow_dispatch", "refs/heads/main", "v2.1.5", {}, None, "commit SHA"),
])
def test_pypi_recovery_resolves_only_public_stable_tags(
    tmp_path, monkeypatch, capsys, event, ref, tag, overrides, tag_sha, error
):
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_REF", ref)
    monkeypatch.setenv("GITHUB_API_URL", "https://example.test")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_TOKEN", "read-token")
    release = {"tag_name": "v2.1.5", "draft": False, "prerelease": False,
               "published_at": "2026-12-07T19:34:53Z"}

    def get_release(url, *, token, missing_ok):
        assert url == "https://example.test/repos/owner/repo/releases/tags/v2.1.5"
        assert token == "read-token" and missing_ok
        return None if overrides is None else {**release, **overrides}

    monkeypatch.setattr(rm, "json_request", get_release)
    monkeypatch.setattr(rm, "remote_tag_sha", {"v2.1.5": tag_sha}.__getitem__)
    output = tmp_path / "github-output"
    args = ["--pypi-recovery-tag", tag, "--github-output", str(output),
            "--ref", "refs/heads/main", "--version", "2.2.0", "--sha", "b" * 40]
    if error:
        assert rm.main(args) == 1 and not output.exists()
        assert error in capsys.readouterr().err
    else:
        assert rm.main(args) == 0
        assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == {
            "tag": "v2.1.5", "label": "v2.1.5", "version": "2.1.5", "sha": tag_sha, "channel": "release",
        }


def test_beta_runtime_identity_and_pypi_verification(tmp_path, monkeypatch):
    import build_identity
    import constants
    from utils.reporting import report_metadata

    monkeypatch.setattr(constants, "APP_VERSION", "1.77.0")
    monkeypatch.setattr(build_identity, "BETA_SUFFIX", "-beta.1")
    bundle = SimpleNamespace(fingerprint="abc", platform="windows", subject="error",
                             summary="error", log_excerpt="", occurred_at="2026-11-11")
    assert constants.app_display_version() == "1.77.0-beta.1"
    assert report_metadata(bundle, source="manual", locale="en")["app_version"] == "1.77.0-beta.1"
    assert constants.APP_VERSION == "1.77.0"

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "openfocus.whl").write_bytes(b"wheel")
    src = dist / "openfocus.tar.gz"
    src.write_bytes(b"source")
    recs = rm.dist_records(dist)
    src.write_bytes(b"tamper")
    assert recs != rm.dist_records(dist)
    src.write_bytes(b"source")

    identity = tmp_path / "identity.json"
    args = ["--identity", str(identity), "--dist", str(dist), "--sha", "a" * 40,
            "--version", "1.77.0", "--channel", "beta", "--tag", "v1.77.0-beta.1"]
    rm.pypi_main(["create", *args])
    for cmd in ("verify", "tag"):
        with pytest.raises(rm.ReleaseIdentityError, match="only an exact release tag"):
            rm.pypi_main([cmd, *args])

    dist_id = {"version": "1.2", "assets": rm.dist_records(dist)}
    item = dist_id["assets"][0]
    monkeypatch.setattr(rm, "json_request", lambda *_a, **_kw: {
        "urls": [{"filename": item["name"], "digests": {"sha256": "0" * 64}}]})
    with pytest.raises(rm.ReleaseIdentityError, match="different digest"):
        rm.prepare_missing_pypi(dist_id, dist, tmp_path / "upload-bad")

    monkeypatch.setattr(rm, "json_request", lambda *_a, **_kw: {
        "urls": [{"filename": item["name"], "digests": {"sha256": item["sha256"]}}]})
    upload = tmp_path / "upload-ok"
    assert rm.prepare_missing_pypi(dist_id, dist, upload) == 1
    assert {p.name for p in upload.iterdir()} == {dist_id["assets"][1]["name"]}


@pytest.mark.parametrize("final_job", ["Publish GitHub Release", "Verify GitHub release draft"])
def test_desktop_identity_jobs_assets_and_tags(monkeypatch, final_job):
    sha = "a" * 40
    identity = {"tag": "v1.2", "version": "1.2", "sha": sha}
    asset = {"name": "package.zip", "size": 1, "sha256": "b" * 64}
    desktop = {**identity, "schema_version": 1, "run_id": 123, "run_attempt": 1, "assets": [asset]}
    rm.validate_release_identity(identity, desktop)
    for bad in ({"run_attempt": 0}, {"sha": "c" * 40}, {"assets": [asset, asset]}):
        with pytest.raises(rm.ReleaseIdentityError):
            rm.validate_release_identity(identity, {**desktop, **bad})

    names = ([f"release-tests / pytest ({s})" for s in ("ubuntu-latest", "windows-latest", "macos-latest", "macos-15-intel")]
             + ["release-tests / Installed wheel without GUI", "release-tests / Release test summary",
                final_job])
    jobs = [{"name": n, "head_sha": sha, "status": "completed", "conclusion": "success"} for n in names]
    assert rm.required_jobs_success([jobs[:1], jobs[1:]], sha)
    for index in range(len(jobs)):
        assert not rm.required_jobs_success([jobs[:index] + jobs[index + 1:]], sha)
    assert not rm.required_jobs_success([[{**jobs[0], "conclusion": "failure"}], jobs], sha)
    assert not rm.required_jobs_success([jobs], "b" * 40)
    other_final_job = "Verify GitHub release draft" if final_job == "Publish GitHub Release" else "Publish GitHub Release"
    for error in ({"conclusion": "failure"}, {"status": "in_progress"}, {"head_sha": "b" * 40}):
        assert not rm.required_jobs_success([[{**jobs[-1], "name": other_final_job, **error}], jobs], sha)

    payload = b"verified asset"
    record = {"name": "asset.zip", "size": len(payload), "sha256": _digest(payload)}
    release = {"assets": [{"name": "identity.json"}, {"name": "asset.zip", "size": len(payload), "url": "asset"}]}
    monkeypatch.setattr(rm, "request", lambda *_a, **_kw: io.BytesIO(payload))
    rm.verify_remote_assets(release, {"assets": [record]}, "identity.json", "token")
    monkeypatch.setattr(rm, "request", lambda *_a, **_kw: io.BytesIO(b"x" * len(payload)))
    with pytest.raises(rm.ReleaseIdentityError, match="digest mismatch"):
        rm.verify_remote_assets(release, {"assets": [record]}, "identity.json", "token")

    monkeypatch.setattr(rm, "remote_tag_sha", lambda _tag: "b" * 40)
    with pytest.raises(rm.ReleaseIdentityError, match="remote tag"):
        rm.check_tag({"tag": "v1.2", "sha": sha})

    first = [{"name": f"asset-{i}"} for i in range(100)]
    last = [{"name": "identity.json"}]
    calls = []

    def paged_api(url, **_kwargs):
        calls.append(url)
        return {"1": first, "2": last}[parse_qs(urlsplit(url).query)["page"][0]]

    monkeypatch.setattr(rm, "json_request", paged_api)
    assert rm.api_release_assets("https://example.test", 7, "token") == first + last and len(calls) == 2


@pytest.mark.parametrize("final_job", ["Publish GitHub Release", "Verify GitHub release draft"])
@pytest.mark.parametrize("conclusion", ["success", "failure", "cancelled"])
def test_desktop_bound_attempt_verification(monkeypatch, conclusion, final_job):
    sha = "a" * 40
    identity = {"tag": "v1.2", "version": "1.2", "sha": sha}
    desktop = {**identity, "schema_version": 1, "run_id": 42, "run_attempt": 1,
               "assets": [{"name": "asset.zip", "size": 3, "sha256": "b" * 64}]}
    release = {"id": 7, "tag_name": "v1.2", "draft": False, "prerelease": False,
               "assets": [{"name": "OpenFocus-v1.2-build.json", "url": "identity"},
                          {"name": "asset.zip", "size": 3, "digest": "sha256:" + "b" * 64}]}
    names = ([f"release-tests / pytest ({s})" for s in ("ubuntu-latest", "windows-latest", "macos-latest", "macos-15-intel")]
             + ["release-tests / Installed wheel without GUI", "release-tests / Release test summary",
                final_job])
    jobs = [{"name": n, "head_sha": sha, "status": "completed", "conclusion": "success"} for n in names]
    calls = []

    def api(url, **_kwargs):
        calls.append(url)
        if "/releases/tags/" in url:
            return release
        if "/releases/7/assets?" in url:
            return release["assets"]
        if url.endswith("/actions/runs/42"):
            return {"run_attempt": 2}
        if url.endswith("/actions/runs/42/attempts/2"):
            return {"id": 42, "run_attempt": 2, "path": ".github/workflows/release.yml",
                    "head_sha": sha, "status": "completed", "conclusion": conclusion}
        raise AssertionError(url)

    monkeypatch.setattr(rm, "check_tag", lambda _identity: None)
    monkeypatch.setattr(rm, "json_request", api)
    monkeypatch.setattr(rm, "request", lambda *_a, **_kw: io.BytesIO(json.dumps(desktop).encode()))
    if conclusion == "success":
        monkeypatch.setattr(rm, "api_jobs", lambda _b, _r, attempt, _t: jobs[:1] if attempt == 2 else jobs[1:])
        rm.wait_for_desktop(identity, "https://example.test", "token", timeout=1, interval=0)
        assert calls[-1].endswith("/actions/runs/42/attempts/2")
    else:
        with pytest.raises(rm.ReleaseIdentityError, match="failed or was cancelled"):
            rm.wait_for_desktop(identity, "https://example.test", "token", timeout=1, interval=0)
        assert not any("attempts/1" in url for url in calls)


def test_split_stage_reassemble_and_archive_validation(tmp_path, monkeypatch):
    for size, split in ((19, False), (20, True), (21, True)):
        source = _write(tmp_path / f"asset-{size}.bin", b"x" * size)
        info = ra.split_asset(source, tmp_path / f"out-{size}", 20, 8)
        assert bool(info["parts"]) is split and info["size"] == size and info["sha256"] == _digest(b"x" * size)

    zip_path, setup_path, out, manifest = _stage(tmp_path)
    ra.verify_stage(manifest, out, limit=20)
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    assert [p["size"] for p in data["assets"]["windows-zip"]["parts"]] == [8, 8, 5]
    assert data["assets"]["windows-zip"]["sha256"] == _digest(b"z" * 21)
    assert data["assets"]["windows-setup"]["parts"] == [] and data["assets"]["windows-setup"]["sha256"] == _digest(b"s" * 19)
    assert (out / ra.RECOVERY_SCRIPT).is_file()

    joined = tmp_path / "joined"
    ra.reassemble(manifest, out, joined, limit=20)
    assert (joined / zip_path.name).read_bytes() == zip_path.read_bytes()
    assert (joined / setup_path.name).read_bytes() == setup_path.read_bytes()
    target_existing = _write(joined / zip_path.name, b"old release")
    assert target_existing in ra.reassemble(manifest, out, joined, limit=20)
    assert target_existing.read_bytes() == zip_path.read_bytes()
    assert not target_existing.with_name(target_existing.name + ".joining").exists()

    # Corrupt/missing parts & replace failure preserve target
    for existing in (False, True):
        sub = tmp_path / f"replace_{existing}"
        src, _, staged, man = _stage(sub)
        tgt = sub / "joined" / src.name
        if existing:
            _write(tgt, b"old release")
        orig_replace = Path.replace

        def fail_joining(path, dest, _orig=orig_replace, _tgt=tgt):
            if path == _tgt.with_name(_tgt.name + ".joining") and dest == _tgt:
                raise OSError("replace failed")
            return _orig(path, dest)

        with monkeypatch.context() as m:
            m.setattr(Path, "replace", fail_joining)
            with pytest.raises(OSError, match="replace failed"):
                ra.reassemble(man, staged, tgt.parent, limit=20)
        assert tgt.read_bytes() == b"old release" if existing else not tgt.exists()
        assert not tgt.with_name(tgt.name + ".joining").exists()

    for failure in ("corrupt", "missing", "interrupt"):
        sub = tmp_path / f"read_{failure}"
        src, _, staged, man = _stage(sub)
        tgt = _write(sub / "joined" / src.name, b"old release")
        part_name = json.loads(Path(man).read_text(encoding="utf-8"))["assets"]["windows-zip"]["parts"][0]["name"]
        part = staged / part_name
        with monkeypatch.context() as m:
            if failure == "corrupt":
                part.write_bytes(b"x" * part.stat().st_size)
            elif failure == "missing":
                part.unlink()
            else:
                orig_sha = ra.sha256_file
                m.setattr(ra, "sha256_file", lambda p, _o=orig_sha, _pt=part: (
                    (_ for _ in ()).throw(KeyboardInterrupt()) if p == _pt else _o(p)))
            with pytest.raises(KeyboardInterrupt if failure == "interrupt" else ra.ReleaseArchiveError):
                ra.reassemble(man, staged, tgt.parent, limit=20)
        assert tgt.read_bytes() == b"old release" and not tgt.with_name(tgt.name + ".joining").exists()

    # Manifest tampering, extra parts, full file in split stage, asset name checks
    bad_data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    bad_data["assets"]["windows-zip"]["parts"][0]["name"] += ".bad"
    bad_man = _write(tmp_path / "bad_manifest.json", json.dumps(bad_data).encode())
    with pytest.raises(ra.ReleaseArchiveError):
        ra.load_manifest(bad_man, limit=20)

    _, _, out_extra, man_extra = _stage(tmp_path / "extra")
    _write(out_extra / f"OpenFocus-{LABEL}-windows-x64.zip.part999", b"x")
    with pytest.raises(ra.ReleaseArchiveError):
        ra.verify_stage(man_extra, out_extra, limit=20)

    _, _, out_full, man_full = _stage(tmp_path / "full")
    _write(out_full / f"OpenFocus-{LABEL}-windows-x64.zip", b"z" * 21)
    with pytest.raises(ra.ReleaseArchiveError):
        ra.verify_stage(man_full, out_full, limit=20)

    part_names = [p["name"] for p in data["assets"]["windows-zip"]["parts"]]
    valid_names = part_names + [
        f"OpenFocus-{LABEL}-setup.exe", f"OpenFocus-{LABEL}-macos.dmg",
        f"OpenFocus-{LABEL}-macos-arm64.zip", f"OpenFocus-{LABEL}-windows-assets.json", ra.RECOVERY_SCRIPT,
    ]
    ra.check_release_assets(manifest, _write(tmp_path / "assets.txt", ("\n".join(valid_names) + "\n").encode()), LABEL, limit=20)
    for bad_list in (valid_names + [f"OpenFocus-{LABEL}-windows-x64.zip.part999"],
                     valid_names + [f"OpenFocus-{LABEL}-windows-x64.zip"], valid_names[1:]):
        with pytest.raises(ra.ReleaseArchiveError):
            ra.check_release_assets(manifest, _write(tmp_path / "bad_assets.txt", ("\n".join(bad_list) + "\n").encode()), LABEL, limit=20)

    # Zip tree & GPU preview stages
    bundle = tmp_path / "bundle"
    _write(bundle / "OpenFocus.exe", b"MZ")
    _write(bundle / "docs" / "README.txt", b"readme")
    out_zip = tmp_path / "out.zip"
    ra.zip_tree(bundle, out_zip)
    with zipfile.ZipFile(out_zip) as zf:
        assert set(zf.namelist()) == {"OpenFocus/OpenFocus.exe", "OpenFocus/docs/README.txt"}
        assert zf.read("OpenFocus/OpenFocus.exe") == b"MZ"

    rec = _write(tmp_path / "gpu_join.ps1", b"# recovery")
    rocm_src = _write(tmp_path / f"OpenFocus-{LABEL}-windows-x64-rocm.zip", b"r" * 21)
    gpu_man = ra.stage_gpu_preview(LABEL, rocm_src, tmp_path / "gpu", rec, "rocm", limit=20, part_size=8)
    ra.verify_stage(gpu_man, tmp_path / "gpu", limit=20, kind=ra.GPU_KIND)
    gdata = json.loads(Path(gpu_man).read_text(encoding="utf-8"))
    assert gdata["kind"] == ra.GPU_KIND and [p["size"] for p in gdata["assets"]["gpu-zip"]["parts"]] == [8, 8, 5]
    xpu_src = _write(tmp_path / f"OpenFocus-{LABEL}-windows-x64-xpu.zip", b"x" * 19)
    xpu_man = ra.stage_gpu_preview(LABEL, xpu_src, tmp_path / "gpu-whole", rec, "xpu", limit=20, part_size=8)
    assert json.loads(Path(xpu_man).read_text(encoding="utf-8"))["assets"]["gpu-zip"]["parts"] == []
    ra.verify_stage(xpu_man, tmp_path / "gpu-whole", limit=20, kind=ra.GPU_KIND)


def test_windows_recovery_preserves_existing_file_on_corruption(tmp_path):
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if powershell is None:
        pytest.skip("PowerShell is required to exercise Windows recovery")
    zip_path, _, out, manifest = _stage(tmp_path)
    part = next(out.glob("*windows-x64.zip.part*"))
    original = part.read_bytes()
    part.write_bytes(b"!" + original[1:])
    target_dir = tmp_path / "recovered"
    target_dir.mkdir()
    target = _write(target_dir / zip_path.name, b"previous valid file")
    script = ROOT / "tools" / "join_openfocus_parts.ps1"
    command = [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
               "-File", str(script), "-Manifest", str(manifest), "-OutputDirectory", str(target_dir)]
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PSModulePath"] = str(tmp_path / "missing-modules")
    assert subprocess.run(command, capture_output=True, timeout=30, env=env).returncode != 0
    assert target.read_bytes() == b"previous valid file"
    assert sorted(p.name for p in target_dir.iterdir()) == [zip_path.name]
    part.write_bytes(original)
    ok = subprocess.run(command, capture_output=True, timeout=30, env=env)
    assert ok.returncode == 0, ok.stderr.decode(errors="replace")
    assert target.read_bytes() == zip_path.read_bytes()


def test_mirror_manifests_split_legacy_beta_and_trusted_digests(tmp_path):
    # Split Windows R2-only
    zip_path, setup_path, out, manifest = _stage(tmp_path / "split")
    r2_dir = tmp_path / "split" / "r2"
    ra.reassemble(manifest, out, r2_dir, limit=20)
    setup_bytes, zip_bytes = setup_path.read_bytes(), zip_path.read_bytes()
    release = {"tag_name": LABEL, "published_at": "2026-01-01T00:00:00Z", "assets": [
        {"name": f"OpenFocus-{LABEL}-setup.exe", "size": len(setup_bytes), "digest": "sha256:" + _digest(setup_bytes),
         "browser_download_url": f"https://github.com/o/r/releases/download/{LABEL}/setup.exe"},
        {"name": f"OpenFocus-{LABEL}-macos.dmg", "size": 3, "digest": "sha256:" + _digest(b"dmg"),
         "browser_download_url": f"https://github.com/o/r/releases/download/{LABEL}/macos.dmg"},
        {"name": f"OpenFocus-{LABEL}-macos-arm64.zip", "size": 4, "digest": "sha256:" + _digest(b"zip!"),
         "browser_download_url": f"https://github.com/o/r/releases/download/{LABEL}/macos.zip"},
    ]}
    _write(r2_dir / f"OpenFocus-{LABEL}-macos.dmg", b"dmg")
    _write(r2_dir / f"OpenFocus-{LABEL}-macos-arm64.zip", b"zip!")
    out_split = tmp_path / "split" / "latest.json"
    ra.write_mirror_manifest(
        LABEL, _write(tmp_path / "split" / "release.json", json.dumps(release).encode()),
        r2_dir, _write(tmp_path / "split" / "releases.json", b"[]"), out_split, windows_manifest=manifest, limit=20)
    split_data = json.loads(out_split.read_text(encoding="utf-8"))
    assert split_data["tag"] == LABEL and split_data["assets"]["windows-zip"] == {
        "name": f"OpenFocus-{LABEL}-windows-x64.zip", "size": len(zip_bytes),
        "digest": "sha256:" + _digest(zip_bytes), "source": "r2", "url": None}
    assert split_data["assets"]["windows-setup"]["url"].startswith("https://github.com/")
    assert "source" not in split_data["assets"]["windows-setup"]

    # Corrupt reassembled split asset rejected
    _write(r2_dir / zip_path.name, b"x" * zip_path.stat().st_size)
    with pytest.raises(ra.ReleaseArchiveError, match="SHA-256"):
        ra.write_mirror_manifest(LABEL, tmp_path / "split" / "release.json", r2_dir,
                                 tmp_path / "split" / "releases.json", tmp_path / "split" / "bad.json",
                                 windows_manifest=manifest, limit=20)
    assert not (tmp_path / "split" / "bad.json").exists()

    # Legacy 4 complete assets & published metadata as independent digest
    d_leg, f_leg, rel_leg, rel_leg_p, rels_leg_p = _mirror_fixture(tmp_path / "legacy")
    out_leg = tmp_path / "legacy" / "latest.json"
    ra.write_mirror_manifest(LABEL, rel_leg_p, d_leg, rels_leg_p, out_leg)
    leg_data = json.loads(out_leg.read_text(encoding="utf-8"))
    assert set(leg_data["assets"]) == {"windows-setup", "windows-zip", "macos-dmg", "macos-zip"}
    assert all(e["url"].startswith("https://github.com/") and "source" not in e for e in leg_data["assets"].values())
    for a in rel_leg["assets"]:
        a["digest"] = None
    rel_leg_p.write_text(json.dumps(rel_leg), encoding="utf-8")
    out_trusted = tmp_path / "legacy" / "trusted.json"
    ra.write_mirror_manifest(LABEL, rel_leg_p, d_leg, rels_leg_p, out_trusted, trusted_metadata=out_leg)
    assert len(json.loads(out_trusted.read_text(encoding="utf-8"))["assets"]) == 4
    name, content = next(iter(f_leg.items()))
    _write(d_leg / name, b"x" * len(content))
    with pytest.raises(ra.ReleaseArchiveError, match="build identity"):
        ra.write_mirror_manifest(LABEL, rel_leg_p, d_leg, rels_leg_p, out_trusted, trusted_metadata=out_leg)

    # Identity supplies missing digests & binds SHA
    d_id, f_id, rel_id, rel_id_p, rels_id_p = _mirror_fixture(tmp_path / "ident")
    for a in rel_id["assets"]:
        a["digest"] = None
    id_obj = {"schema_version": 1, "tag": LABEL, "version": LABEL[1:], "sha": "a" * 40, "run_id": 123, "run_attempt": 1,
              "assets": [{"name": n, "size": len(c), "sha256": _digest(c)} for n, c in f_id.items()]}
    id_path = _write(tmp_path / "ident" / "identity.json", json.dumps(id_obj).encode())
    id_bytes = id_path.read_bytes()
    rel_id["assets"].append({"name": f"OpenFocus-{LABEL}-build.json", "size": len(id_bytes), "digest": "sha256:" + _digest(id_bytes)})
    rel_id_p.write_text(json.dumps(rel_id), encoding="utf-8")
    out_id = tmp_path / "ident" / "latest.json"
    ra.write_mirror_manifest(LABEL, rel_id_p, d_id, rels_id_p, out_id, build_identity=id_path, head_sha="a" * 40)
    assert len(json.loads(out_id.read_text(encoding="utf-8"))["assets"]) == 4
    out_id.unlink()
    with pytest.raises(ra.ReleaseArchiveError, match="workflow run SHA"):
        ra.write_mirror_manifest(LABEL, rel_id_p, d_id, rels_id_p, out_id, build_identity=id_path, head_sha="b" * 40)
    rel_id["assets"].append({"name": "unexpected.bin"})
    rel_id_p.write_text(json.dumps(rel_id), encoding="utf-8")
    with pytest.raises(ra.ReleaseArchiveError, match="assets differ from build identity"):
        ra.write_mirror_manifest(LABEL, rel_id_p, d_id, rels_id_p, out_id, build_identity=id_path)
    rel_id["assets"].pop()
    rel_id_p.write_text(json.dumps(rel_id), encoding="utf-8")
    nm, ct = next(iter(f_id.items()))
    _write(d_id / nm, b"x" * len(ct))
    with pytest.raises(ra.ReleaseArchiveError, match="build identity"):
        ra.write_mirror_manifest(LABEL, rel_id_p, d_id, rels_id_p, out_id, build_identity=id_path)
    assert not out_id.exists()


def test_macos_intel_required_and_names():
    assert not ra.macos_intel_required("v2.1.6")
    assert not ra.macos_intel_required("v2.1.7-beta.1")
    assert ra.macos_intel_required("v2.1.7")
    assert ra.macos_intel_required("v2.2.0")
    assert ra.expected_name("v2.1.7", "macos-intel-dmg") == "OpenFocus-v2.1.7-macos-x86_64.dmg"
    assert ra.expected_name("v2.1.7", "macos-intel-zip") == "OpenFocus-v2.1.7-macos-x86_64.zip"


def test_mirror_manifest_macos_intel_optional_until_required(tmp_path):
    tag = "v1.2.3"
    directory, _, _, release_path, releases_path = _mirror_fixture(tmp_path / "intel-old", tag)
    out = tmp_path / "intel-old" / "latest.json"
    ra.write_mirror_manifest(tag, release_path, directory, releases_path, out)
    assert set(json.loads(out.read_text(encoding="utf-8"))["assets"]) == {*ra.WINDOWS_KEYS, *ra.MACOS_NAMES}

    tag = "v2.1.7"
    directory, _, release, release_path, releases_path = _mirror_fixture(tmp_path / "intel-new", tag)
    out = tmp_path / "intel-new" / "latest.json"
    with pytest.raises(ra.ReleaseArchiveError, match="macOS Intel"):
        ra.write_mirror_manifest(tag, release_path, directory, releases_path, out)
    for key in ra.MACOS_INTEL_NAMES:
        content = key.encode()
        name = ra.expected_name(tag, key)
        _write(directory / name, content)
        release["assets"].append(
            {"name": name, "size": len(content), "digest": "sha256:" + _digest(content),
             "browser_download_url": f"https://github.com/o/r/releases/download/{tag}/{name}"})
    linux = ra.expected_name(tag, ra.LINUX_KEY)
    _write(directory / linux, b"linux")
    release["assets"].append(
        {"name": linux, "size": 5, "digest": "sha256:" + _digest(b"linux"),
         "browser_download_url": f"https://github.com/o/r/releases/download/{tag}/{linux}"})
    release_path.write_text(json.dumps(release), encoding="utf-8")
    ra.write_mirror_manifest(tag, release_path, directory, releases_path, out)
    expected = {*ra.WINDOWS_KEYS, *ra.MACOS_NAMES, *ra.MACOS_INTEL_NAMES, ra.LINUX_KEY}
    assert set(json.loads(out.read_text(encoding="utf-8"))["assets"]) == expected
    # Trusted metadata from a mirror written before Intel entries existed stays usable.
    old = json.loads(out.read_text(encoding="utf-8"))
    for key in ra.MACOS_INTEL_NAMES:
        del old["assets"][key]
    old_path = tmp_path / "intel-new" / "old.json"
    old_path.write_text(json.dumps(old), encoding="utf-8")
    trusted = tmp_path / "intel-new" / "trusted.json"
    ra.write_mirror_manifest(tag, release_path, directory, releases_path, trusted, trusted_metadata=old_path)
    assert set(json.loads(trusted.read_text(encoding="utf-8"))["assets"]) == expected


def test_beta_mirror_metadata_and_preflight_failures(tmp_path):
    tag = "v1.77.0-beta.3"
    d_b, f_b, rel_b, rel_bp, rels_bp = _mirror_fixture(tmp_path / "beta", tag)
    rel_b["prerelease"] = True
    rel_bp.write_text(json.dumps(rel_b), encoding="utf-8")
    out_b = tmp_path / "beta" / "beta.json"
    with pytest.raises(ra.ReleaseArchiveError):
        ra.write_mirror_manifest(tag, rel_bp, d_b, rels_bp, out_b)
    ra.write_mirror_manifest(tag, rel_bp, d_b, rels_bp, out_b, allow_beta=True)
    assert {v["name"] for v in json.loads(out_b.read_text())["assets"].values()} == set(f_b)
    out_b.unlink()

    id_obj = {"schema_version": 1, "tag": tag, "version": "1.77.0", "sha": "a" * 40, "run_id": 123, "run_attempt": 1,
              "assets": [{"name": n, "size": len(c), "sha256": _digest(c)} for n, c in f_b.items()]}
    id_p = _write(tmp_path / "beta" / "identity.json", json.dumps(id_obj).encode())
    id_bytes = id_p.read_bytes()
    rel_b["assets"].append({"name": f"OpenFocus-{tag}-build.json", "size": len(id_bytes), "digest": "sha256:" + _digest(id_bytes)})
    rel_bp.write_text(json.dumps(rel_b), encoding="utf-8")
    with pytest.raises(ra.ReleaseArchiveError, match="workflow run SHA"):
        ra.write_mirror_manifest(tag, rel_bp, d_b, rels_bp, out_b, build_identity=id_p, head_sha="b" * 40, allow_beta=True)
    assert not out_b.exists()
    ra.write_mirror_manifest(tag, rel_bp, d_b, rels_bp, out_b, build_identity=id_p, head_sha="a" * 40, allow_beta=True)
    assert json.loads(out_b.read_text())["tag"] == tag
    out_b.unlink()
    id_obj["version"] = tag[1:]
    id_p.write_text(json.dumps(id_obj), encoding="utf-8")
    id_bytes = id_p.read_bytes()
    rel_b["assets"][-1].update(size=len(id_bytes), digest="sha256:" + _digest(id_bytes))
    rel_bp.write_text(json.dumps(rel_b), encoding="utf-8")
    with pytest.raises(ra.ReleaseArchiveError, match="invalid build identity"):
        ra.write_mirror_manifest(tag, rel_bp, d_b, rels_bp, out_b, build_identity=id_p, head_sha="a" * 40, allow_beta=True)

    nm, ct = next(iter(f_b.items()))
    _write(d_b / nm, b"x" * len(ct))
    with pytest.raises(ra.ReleaseArchiveError, match="SHA-256"):
        ra.write_mirror_manifest(tag, rel_bp, d_b, rels_bp, out_b, allow_beta=True)
    assert not out_b.exists()

    for bad_tag, pre in (("v1.77.0", False), ("v1.77.0-beta.0", True), ("v1.77.0-beta.03", True),
                         ("v1.77.0-rc.1", True), ("gpu-v1.77.0-beta.3", True), ("v1.77.0-beta.3", False)):
        d_x, _, r_x, rp_x, rsp_x = _mirror_fixture(tmp_path / f"bad_{bad_tag}_{pre}", bad_tag)
        r_x["prerelease"] = pre
        rp_x.write_text(json.dumps(r_x), encoding="utf-8")
        with pytest.raises(ra.ReleaseArchiveError):
            ra.write_mirror_manifest(bad_tag, rp_x, d_x, rsp_x, tmp_path / "out.json", allow_beta=True)

    for cand, prev, exp in (("v1.77.0-beta.3", "v1.77.0-beta.2", "publish"),
                            ("v1.77.0-beta.2", "v1.77.0-beta.10", "skip"),
                            ("v1.78-beta.1", "v1.77.99-beta.9", "publish"),
                            ("v1.77-beta.3", "v1.77.0-beta.3", "publish"),
                            ("v1.9-beta.99", "v1.10-beta.1", "skip")):
        assert ra.beta_metadata_action(cand, _write(tmp_path / "prev.json", json.dumps({"tag": prev}).encode())) == exp
    with pytest.raises(ra.ReleaseArchiveError):
        ra.beta_metadata_action(tag, _write(tmp_path / "prev_bad.json", b'{"tag":"v1.77.0"}'))

    for fail in ("corrupt", "missing", "no-digest", "draft", "prerelease"):
        d_f, f_f, r_f, rp_f, rsp_f = _mirror_fixture(tmp_path / f"fail_{fail}")
        first = next(iter(f_f))
        if fail == "corrupt":
            _write(d_f / first, b"x" * len(f_f[first]))
        elif fail == "missing":
            (d_f / first).unlink()
        elif fail == "no-digest":
            r_f["assets"][0]["digest"] = None
        else:
            r_f[fail] = True
        rp_f.write_text(json.dumps(r_f), encoding="utf-8")
        out_f = tmp_path / f"fail_{fail}" / "latest.json"
        with pytest.raises(ra.ReleaseArchiveError):
            ra.write_mirror_manifest(LABEL, rp_f, d_f, rsp_f, out_f)
        assert not out_f.exists()


@pytest.mark.parametrize("tag,required", [
    ("v1.76.0", False), ("v1.77.0-beta.7", False), ("v1.77.0", True), ("v1.78.0", True), ("v2.0.0", True),
])
def test_linux_mirror_release_contract(tmp_path, tag, required):
    r2_dir = tmp_path / "r2"
    files = {ra.expected_name(tag, key): key.encode() for key in (*ra.WINDOWS_KEYS, *ra.MACOS_NAMES)}
    assets = []
    for name, payload in files.items():
        _write(r2_dir / name, payload)
        assets.append({"name": name, "size": len(payload), "digest": "sha256:" + _digest(payload),
                       "browser_download_url": f"https://github.com/o/r/releases/download/{tag}/{name}"})
    beta = "-beta." in tag
    release = {"tag_name": tag, "assets": assets, "prerelease": beta}
    release_json, releases_json, output = tmp_path / "release.json", _write(tmp_path / "releases.json", b"[]"), tmp_path / "latest.json"

    def generate():
        _write(release_json, json.dumps(release).encode())
        ra.write_mirror_manifest(tag, release_json, r2_dir, releases_json, output, allow_beta=beta)

    if required:
        with pytest.raises(ra.ReleaseArchiveError, match="missing required Linux"):
            generate()
        assert not output.exists()
    else:
        generate()
        assert "linux-desktop" not in json.loads(output.read_text())["assets"]

    name, payload = ra.expected_name(tag, ra.LINUX_KEY), b"linux archive"
    _write(r2_dir / name, payload)
    linux = {"name": name, "size": len(payload), "digest": "sha256:" + _digest(payload),
             "browser_download_url": f"https://github.com/o/r/releases/download/{tag}/{name}"}
    assets.append(linux)
    generate()
    assert json.loads(output.read_text())["assets"]["linux-desktop"] == {
        "name": name, "size": len(payload), "digest": linux["digest"], "url": linux["browser_download_url"]}
    (r2_dir / name).unlink()
    with pytest.raises(ra.ReleaseArchiveError, match="missing or wrong size"):
        generate()
    _write(r2_dir / name, b"short")
    with pytest.raises(ra.ReleaseArchiveError, match="missing or wrong size"):
        generate()
    _write(r2_dir / name, b"X" * len(payload))
    with pytest.raises(ra.ReleaseArchiveError, match="SHA-256"):
        generate()
    _write(r2_dir / name, payload)
    linux["browser_download_url"] += "?redirect=evil"
    with pytest.raises(ra.ReleaseArchiveError, match="URL"):
        generate()
    linux["browser_download_url"] = f"https://github.com/o/r/releases/download/{tag}/{name}"
    linux["digest"] = None
    with pytest.raises(ra.ReleaseArchiveError, match="SHA-256"):
        generate()


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="requires POSIX shell")
@pytest.mark.parametrize("corrupt", [None, "full", "delta"])
def test_mirror_workflow_preflight_precedes_r2_writes(tmp_path, corrupt):
    directory, files, release, release_path, _ = _mirror_fixture(tmp_path)
    delta_name = f"OpenFocus-{LABEL}-windows-x64-from-v1.2.2.ofdelta.zip"
    files[delta_name] = b"patch"
    _write(directory / delta_name, files[delta_name])
    release["assets"].append({"name": delta_name, "size": len(files[delta_name]),
                              "digest": "sha256:" + _digest(files[delta_name]),
                              "browser_download_url": f"https://github.com/o/r/releases/download/{LABEL}/{delta_name}"})
    release_path.write_text(json.dumps(release), encoding="utf-8")
    if corrupt:
        nm = delta_name if corrupt == "delta" else next(iter(files))
        _write(directory / nm, b"x" * len(files[nm]))
    _write(tmp_path / "assets.txt", "\n".join(files).encode())
    (tmp_path / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "release_archives.py", tmp_path / "tools")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    def command(name, source):
        p = _write(bin_dir / name, (f"#!{sys.executable}\n" + textwrap.dedent(source)).encode())
        p.chmod(0o755)

    command("gh", "import json\nprint(json.dumps([[]]))\n")
    command("jq", """
        import json, sys
        args = sys.argv[1:]
        if len(args) > 1 and '.deltas[]?' in args[-2]:
            data = json.load(open(args[-1]))
            items = [*data['assets'].values(), *data.get('deltas', [])]
            if '--arg' in args:
                name = args[args.index('name') + 1]
                print(next(i['digest'] for i in items if i['name'] == name))
            else:
                print('\\n'.join(i['name'] for i in items))
        else:
            if any('.[][]' in a for a in args):
                json.load(sys.stdin)
            print('[]')
    """)
    command("aws", """
        import os, pathlib, shutil, sys
        args, root = sys.argv[1:], pathlib.Path(os.environ['RUNNER_TEMP'])
        if args[:2] == ['s3', 'cp'] and args[2].endswith('latest-release.json'):
            sys.exit(1)
        if args[:2] == ['s3', 'cp'] and args[2].startswith('assets/'):
            open(root / 'writes', 'a').write(args[3] + '\\n')
            shutil.copyfile(args[2], root / pathlib.Path(args[3]).name)
        elif args[:2] == ['s3api', 'head-object']:
            print((root / args[args.index('--key') + 1]).stat().st_size)
        elif args[:2] == ['s3', 'cp'] and args[2].startswith('s3://'):
            sys.stdout.buffer.write((root / pathlib.Path(args[2]).name).read_bytes())
        else:
            sys.exit(1)
    """)
    wf = (WORKFLOWS / "r2-mirror.yml").read_text(encoding="utf-8")

    def step(name, next_name):
        block = wf.split(f"      - name: {name}\n", 1)[1].split(f"      - name: {next_name}\n", 1)[0]
        return textwrap.dedent(block.split("        run: |\n", 1)[1]).replace("${{ steps.release.outputs.tag }}", LABEL)

    script = step("Verify all assets before writing to R2", "Upload to R2") + "\n" + step(
        "Upload to R2", "Publish latest mirrored release metadata")
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"], RUNNER_TEMP=str(tmp_path),
               GITHUB_REPOSITORY="o/r", R2_ACCOUNT_ID="test", HEAD_SHA="", WINDOWS_MANIFEST="")
    res = subprocess.run(["bash", "-e", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    writes = tmp_path / "writes"
    if corrupt:
        assert res.returncode != 0 and not writes.exists()
    else:
        assert res.returncode == 0, res.stderr
        assert {ln.rsplit("/", 1)[-1] for ln in writes.read_text().splitlines()} == set(files)
        meta = json.loads((tmp_path / "openfocus-latest.json").read_text(encoding="utf-8"))
        assert meta["deltas"] == [{"name": delta_name, "size": len(files[delta_name]),
                                   "digest": "sha256:" + _digest(files[delta_name]),
                                   "from": "v1.2.2", "platform": "windows-x64"}]


@pytest.mark.parametrize("mode", ["release", "preview", "recover", "wrong-commit", "wrong-version"])
def test_pypi_resolves_identity_from_selected_checkout(tmp_path, bash, mode):
    identity = workflow("pypi.yml")["jobs"]["identity"]
    resolve = next(step for step in identity["steps"] if step.get("id") == "resolve")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    version = rm.read_app_version()
    tag = f"v{version}"
    output = tmp_path / "github-output"
    recovery = mode in {"recover", "wrong-commit", "wrong-version"}
    event_ref = f"refs/tags/{tag}" if mode == "release" else "refs/heads/main"
    recovery_tag = ("v0.0.0" if mode == "wrong-version" else tag) if recovery else ""
    recovery_sha = ("c" * 40 if mode == "wrong-commit" else sha) if recovery else ""
    env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
           "GITHUB_REF": event_ref, "GITHUB_REF_NAME": event_ref.rsplit("/", 1)[1],
           "GITHUB_SHA": "b" * 40 if mode != "preview" else sha, "GITHUB_RUN_NUMBER": "42",
           "GITHUB_OUTPUT": str(output), "RECOVERY_TAG": recovery_tag, "RECOVERY_SHA": recovery_sha}
    result = subprocess.run([bash, "-e", "-c", resolve["run"]], cwd=ROOT, env=env, capture_output=True)
    if mode in {"wrong-commit", "wrong-version"}:
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        normal_release = mode != "preview"
        assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == {
            "tag": tag if normal_release else "", "channel": "release" if normal_release else "preview",
            "label": tag if normal_release else f"{tag}-preview.42", "version": version, "sha": sha,
        }


def test_release_workflow_gates_and_python_matrix(bash):
    release, called, pypi = workflow("release.yml"), workflow("tests.yml"), workflow("pypi.yml")
    inputs = called["on"]["workflow_call"]["inputs"]
    assert inputs["ref"]["type"] == "string" and inputs["ref"]["required"] is True
    assert inputs["run_suite"]["type"] == "boolean" and inputs["run_suite"]["default"] is True
    jobs = release["jobs"]
    caller = jobs["release-tests"]
    assert caller["uses"] == "./.github/workflows/tests.yml" and caller["needs"] == "prepare" and caller["with"]["run_suite"] is True
    assert set(jobs["release"]["needs"]) == {"prepare", "release-tests", "build-windows", "build-macos", "build-linux"}
    sha = "a" * 40
    for channel in ("preview", "release", "beta"):
        ctx = {"needs": {"prepare": {"outputs": {"sha": sha, "channel": channel}}}}
        assert bool(expression(caller["if"], ctx)) == (channel in ("release", "beta"))
        assert bool(expression(jobs["release"]["if"], ctx)) == (channel in ("release", "beta"))
        assert expression(caller["with"]["ref"], ctx) == sha
        for name in ("build-windows", "build-macos", "build-linux", "release"):
            assert expression(checkout(jobs[name])["with"]["ref"], ctx) == sha

    for name in ("build-windows", "build-macos", "build-linux"):
        steps = jobs[name]["steps"]
        marker = next(i for i, s in enumerate(steps) if s.get("name") == "Write packaged build identity")
        build = next(i for i, s in enumerate(steps) if s.get("name") == "Build with PyInstaller")
        assert marker < build and "--write-build-identity build_identity.py" in steps[marker]["run"]

    for job, platform, upload_name, archive_step in (
        ("windows", "windows-x64", "OpenFocus-windows", "Package zip (portable)"),
        ("macos", "${{ matrix.platform }}", "OpenFocus-${{ matrix.platform }}", "Package zip (portable)"),
        ("linux", "linux-x86_64", "OpenFocus-linux", "Verify extracted desktop on native Wayland"),
    ):
        steps = jobs[f"build-{job}"]["steps"]
        final_arc = next(i for i, s in enumerate(steps) if s.get("name") == archive_step)
        idx = next(i for i, s in enumerate(steps) if "--build-deltas" in s.get("run", ""))
        upload = next(i for i, s in enumerate(steps) if s.get("with", {}).get("name") == upload_name)
        assert final_arc < idx < upload and "if" not in steps[idx]
        assert f"--platform {platform}" in steps[idx]["run"] and steps[idx]["env"]["GH_TOKEN"] == "${{ github.token }}"
        if job == "windows":
            stage = next(i for i, s in enumerate(steps) if "stage-windows" in s.get("run", ""))
            assert idx < stage < upload and "--directory dist/release-windows" in steps[idx]["run"]
        else:
            patterns = steps[upload]["with"]["path"]
            assert f"OpenFocus-*-{platform}-from-*.ofdelta.zip" in patterns
            assert f"OpenFocus-*-{platform}-patch-from-v2.0.0.zip" in patterns

    pypi_jobs = pypi["jobs"]
    pypi_tag = "v1.2.3"
    for event, ref_type, ref, requested, channel, expected in (
        ("push", "tag", f"refs/tags/{pypi_tag}", "", "release", True),
        ("workflow_dispatch", "tag", f"refs/tags/{pypi_tag}", "", "release", True),
        ("push", "tag", "refs/tags/v1.2.3-beta.1", "", "beta", False),
        ("workflow_dispatch", "branch", "refs/heads/main", pypi_tag, "release", True),
        ("workflow_dispatch", "branch", "refs/heads/main", "v1.2.4", "release", False),
        ("workflow_dispatch", "branch", "refs/heads/main", "", "preview", False),
        ("workflow_dispatch", "branch", "refs/heads/feature", pypi_tag, "release", False),
    ):
        ctx = {"github": {"event_name": event, "ref_type": ref_type, "ref": ref, "sha": "b" * 40},
               "inputs": {"release_tag": requested},
               "needs": {"build": {"outputs": {"channel": channel, "tag": pypi_tag, "sha": sha}},
                         "identity": {"outputs": {"sha": sha}}}}
        assert bool(expression(pypi_jobs["publish"]["if"], ctx)) == expected
        for name in ("build-wheels", "build"):
            assert expression(checkout(pypi_jobs[name])["with"]["ref"], ctx) == sha
        assert expression(checkout(pypi_jobs["publish"])["with"]["ref"], ctx) == (sha if ref_type == "tag" else "b" * 40)
    assert "!v*-beta.*" in pypi["on"]["push"]["tags"]

    tjobs = called["jobs"]
    assert set(tjobs["test"]["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest", "macos-latest", "macos-15-intel"}
    actual_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for name in ("test", "headless-wheel"):
        core = tjobs[name]
        for event, enabled, expected in (("push", False, True), ("pull_request", False, True),
                                         ("workflow_dispatch", False, False), ("workflow_dispatch", True, True)):
            ctx = {"github": {"event_name": event, "sha": "c" * 40}, "inputs": {"ref": "b" * 40, "run_suite": enabled}}
            assert bool(expression(core["if"], ctx)) == expected
            assert expression(checkout(core)["with"]["ref"], ctx) == "b" * 40
        assert expression(checkout(core)["with"]["ref"], {"github": {"sha": "c" * 40}, "inputs": {"ref": ""}}) == "c" * 40
        verify = next(s for s in core["steps"] if s.get("name") == "Verify release checkout")
        assert expression(verify["if"], {"inputs": {"ref": "b" * 40}})
        assert expression(verify["env"]["EXPECTED_SHA"], {"inputs": {"ref": "b" * 40}}) == "b" * 40
        for supplied, ok in ((actual_sha, True), ("d" * 40, False), ("invalid", False)):
            res = subprocess.run([bash, "-e", "-c", verify["run"]], cwd=ROOT,
                                 env={**os.environ, "EXPECTED_SHA": supplied}, capture_output=True)
            assert (res.returncode == 0) is ok, (res.stdout, res.stderr)

    for wf_name in ("pr-checks.yml", "tests.yml", "release.yml", "pypi.yml"):
        versions = [(jn, str((s.get("with") or {}).get("python-version", "")))
                    for jn, j in workflow(wf_name)["jobs"].items()
                    for s in (j.get("steps") or ()) if str(s.get("uses", "")).startswith("actions/setup-python@")]
        assert versions and all(v == "3.12" for _, v in versions), (wf_name, versions)
    cibw = next(s for s in pypi["jobs"]["build-wheels"]["steps"] if str(s.get("uses", "")).startswith("pypa/cibuildwheel@"))
    assert cibw["env"]["CIBW_BUILD"] == "${{ matrix.cibw_build }}"
    wheel_matrix = {row["os"]: row for row in pypi["jobs"]["build-wheels"]["strategy"]["matrix"]["include"]}
    assert wheel_matrix["macos-latest"]["macos_arch"] == "arm64"
    assert wheel_matrix["macos-15-intel"]["macos_arch"] == "x86_64"
    assert "cp312-*" in wheel_matrix["macos-15-intel"]["cibw_build"].split()


@pytest.mark.parametrize("channel,failed,expected", [
    ("release", None, True), ("beta", None, True), ("preview", None, False),
    ("release", "release-tests", False), ("release", "build-windows", False),
    ("release", "build-macos", False), ("release", "prepare", False),
    ("beta", "release-tests", False), ("beta", "build-windows", False), ("beta", "build-macos", False),
])
def test_release_job_graph_requires_successful_dependencies(channel, failed, expected):
    job = workflow("release.yml")["jobs"]["release"]
    results = {name: "failure" if name == failed else "success" for name in job["needs"]}
    eligible = all(v == "success" for v in results.values()) and bool(
        expression(job["if"], {"needs": {"prepare": {"outputs": {"channel": channel}}}}))
    assert eligible is expected


@pytest.mark.parametrize("suite,test_result,wheel_result,missing,expected", [
    (True, "success", "success", None, True), (False, "success", "success", None, False),
    (True, "failure", "success", None, False), (True, "cancelled", "success", None, False),
    (True, "skipped", "success", None, False), (True, "success", "failure", None, False),
    (True, "success", "success", "ubuntu-latest", False),
    (True, "success", "success", "windows-latest", False),
    (True, "success", "success", "macos-latest", False),
    (True, "success", "success", "macos-15-intel", False),
    (True, "success", "success", "wrong-ubuntu-latest", False),
    (True, "success", "success", "wrong-windows-latest", False),
    (True, "success", "success", "wrong-macos-latest", False),
    (True, "success", "success", "wrong-macos-15-intel", False),
])
def test_summary_rejects_incomplete_release_suite(tmp_path, bash, suite, test_result, wheel_result, missing, expected):
    summary = workflow("tests.yml")["jobs"]["release-summary"]
    assert set(summary["needs"]) == {"test", "headless-wheel"}
    assert expression(summary["if"], {"inputs": {"ref": "a" * 40}}) and not expression(summary["if"], {"inputs": {"ref": ""}})
    step = next(i for i in summary["steps"] if i.get("name") == "Require all release checks")
    results = tmp_path / "release-test-results"
    results.mkdir()
    for plat in ("ubuntu-latest", "windows-latest", "macos-latest", "macos-15-intel"):
        if plat != missing:
            (results / f"release-test-{plat}").write_text(("b" if missing == f"wrong-{plat}" else "a") * 40 + "\n", encoding="utf-8")
    ctx = {"inputs": {"ref": "a" * 40, "run_suite": suite},
           "needs": {"test": {"result": test_result}, "headless-wheel": {"result": wheel_result}}}
    env = {**os.environ, **{k: str(v).lower() if isinstance(v, bool) else str(v)
                            for k, v in ((k, expression(val, ctx)) for k, val in step["env"].items())}}
    res = subprocess.run([bash, "-e", "-c", step["run"]], cwd=tmp_path, env=env, capture_output=True)
    assert (res.returncode == 0) is expected, (res.stdout, res.stderr)


def test_delta_reconstruction_cancellation_and_rejections(tmp_path, bundles):
    base, target, patch, opts = bundles
    candidate = tmp_path / "staged"
    delta.stage_delta(patch, base, candidate, **opts)
    assert patch.stat().st_size < (target / "_openfocus_runtime_v2.0.1/shared.dll").stat().st_size // 100
    expected = {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file() and p.name != "OpenFocus.portable"}
    assert {p.relative_to(candidate): p.read_bytes() for p in candidate.rglob("*") if p.is_file()} == expected
    assert (base / "OpenFocusData/project.ofproj").read_bytes() == b"local project"

    cancelled = False

    def _progress(done, _total):
        nonlocal cancelled
        cancelled = done > 1

    with pytest.raises(DownloadCancelled):
        delta.stage_delta(patch, base, tmp_path / "staged_cancel", **opts,
                          should_cancel=lambda: cancelled, on_progress=_progress)
    assert (base / "OpenFocus.exe").read_bytes() == b"old"

    for rel, problem in (("OpenFocus.exe", "does not match the patch base"),
                         ("_openfocus_runtime_v2.0.0/shared.dll", "checksum differs")):
        src = base / rel
        orig = src.read_bytes()
        with src.open("r+b") as f:
            f.write(b"!")
        with pytest.raises(ValueError, match=problem):
            delta.stage_delta(patch, base, tmp_path / "staged_bad", **opts)
        assert src.read_bytes().startswith(b"!")
        src.write_bytes(orig)

    with zipfile.ZipFile(patch, "a") as zf:
        zf.writestr("../other", "unexpected")
    with pytest.raises(ValueError, match="manifest differ"):
        delta.stage_delta(patch, base, tmp_path / "staged_out", **opts)
    assert not (tmp_path / "other").exists()


@pytest.mark.skipif(os.name == "nt", reason="needs Unix symlinks and modes")
def test_reconstructs_bundle_symlinks_and_execution_mode(tmp_path):
    base, target, candidate = (tmp_path / name for name in ("base", "target", "staged"))
    for root in (base, target):
        root.mkdir()
        exe = root / "OpenFocus"
        exe.write_bytes(b"#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        (root / "runtime").symlink_to("OpenFocus")
    (target / "runtime-data").write_bytes(b"new release data")
    patch = tmp_path / "delta.zip"
    opts = dict(base_tag="v2.0.0", target_tag="v2.0.1", platform="linux-x86_64")
    build_delta(base, target, patch, **opts)
    delta.stage_delta(patch, base, candidate, **opts)
    assert os.readlink(candidate / "runtime") == "OpenFocus"
    assert (candidate / "runtime").read_bytes() == b"#!/bin/sh\nexit 0\n"
    assert os.access(candidate / "OpenFocus", os.X_OK)
