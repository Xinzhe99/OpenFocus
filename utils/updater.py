"""Release update checker backed by the OpenFocus download mirror."""
from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import os
import re
import sys
import threading
from typing import Callable, Optional, Tuple

from utils.logging_setup import get_logger
from utils.version_tags import is_beta

_logger = get_logger(__name__)

RELEASES_API_URL = "https://openfocus.top/api/updates"
RELEASES_PAGE_URL = "https://openfocus.top/#download"
RELEASE_DOWNLOAD_URL = "https://openfocus.top/download/releases"
SHA256_DIGEST_RE = re.compile(r"sha256:[0-9a-fA-F]{64}")
_ASSET_SUFFIXES = {
    "windows-setup": "setup.exe", "windows-zip": "windows-x64.zip",
    "macos-dmg": "macos.dmg", "macos-zip": "macos-arm64.zip",
    "macos-intel-dmg": "macos-x86_64.dmg", "macos-intel-zip": "macos-x86_64.zip",
    "linux-desktop": "linux-x86_64.tar.gz",
}
_PACKAGE_KINDS = {"windows-x64": "windows-zip", "macos-arm64": "macos-zip",
                  "macos-x86_64": "macos-intel-zip", "linux-x86_64": "linux-desktop"}
_INSTALLER_KINDS = {"windows-x64": "windows-setup", "macos-arm64": "macos-dmg",
                    "macos-x86_64": "macos-intel-dmg"}
_OFFICIAL_TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-beta\.[1-9][0-9]*)?")
REQUEST_TIMEOUT_S = 10
_MAX_RELEASE_NOTES = 31
_MAX_API_BYTES = 4 * 1024 * 1024
_STRONG_ETAG = re.compile(r'"[\x21\x23-\x7e\x80-\xff]*"')
_CONTENT_RANGE = re.compile(r"bytes ([0-9]{1,19})-([0-9]{1,19})/([0-9]{1,19})", re.IGNORECASE)
_MAX_PART_METADATA = 16 * 1024


def _release_notes_mod():
    import utils.release_notes
    return utils.release_notes


def _release_notes_attr(name):
    if name in globals():
        return globals()[name]
    return getattr(_release_notes_mod(), name)


def __getattr__(name):
    """Serve deferred seams lazily; importing this module stays network- and notes-free."""
    if name == "open_url":
        from utils.tls import open_url as value
        globals()["open_url"] = value
        return value
    if name == "urllib":
        import urllib.request
        globals()["urllib"] = urllib
        return urllib
    if name in ("LANGUAGES", "RELEASE_NOTES", "localized_bodies"):
        value = getattr(_release_notes_mod(), name)
        globals()[name] = value
        return value
    raise AttributeError(name)


@dataclass(frozen=True)
class DeltaOffer:
    name: str
    url: str
    size: int
    digest: str
    base_tag: str
    platform: str


@dataclass(frozen=True)
class UpdateOffer:
    tag: str
    url: str
    digest: str = ""
    size: int = 0
    delta: Optional[DeltaOffer] = None


@dataclass(frozen=True)
class InstallerOffer:
    tag: str
    url: str
    digest: str
    size: int


def platform_asset_kinds() -> Tuple[str, str]:
    from utils.release_delta import platform_key
    if sys.platform == "win32":
        return "windows-zip", "windows-setup"
    platform = platform_key()
    return _PACKAGE_KINDS.get(platform, ""), _INSTALLER_KINDS.get(platform, "")


def select_delta_asset(deltas, *, target_tag: str, current_version: str,
                       full_size: int, full_digest: str) -> Optional[DeltaOffer]:
    """Accept at most one exact-base patch from the version-pinned mirror."""
    from utils.release_delta import delta_name, platform_key
    platform = platform_key()
    if not platform or not isinstance(current_version, str) or not isinstance(target_tag, str):
        return None
    base_tag = "v" + current_version.strip().lstrip("vV")
    if (not isinstance(deltas, list) or max(len(base_tag), len(target_tag)) > 32
            or not _OFFICIAL_TAG.fullmatch(base_tag) or not _OFFICIAL_TAG.fullmatch(target_tag)
            or not is_newer(target_tag, base_tag) or type(full_size) is not int or full_size <= 0
            or not isinstance(full_digest, str) or not SHA256_DIGEST_RE.fullmatch(full_digest)):
        return None
    name = delta_name(target_tag, base_tag, platform)
    matching = [item for item in deltas if isinstance(item, dict)
                and item.get("from") == base_tag and item.get("platform") == platform]
    if len(matching) != 1:
        return None
    item = matching[0]
    size, digest = item.get("size"), item.get("digest")
    if (item.get("name") != name or type(size) is not int or not 0 < size < full_size
            or not isinstance(digest, str) or not SHA256_DIGEST_RE.fullmatch(digest)):
        return None
    return DeltaOffer(name, f"{RELEASE_DOWNLOAD_URL}/{target_tag}/delta/{base_tag}/{platform}",
                      size, digest, base_tag, platform)


def parse_version(tag: str) -> Optional[Tuple[int, ...]]:
    if not isinstance(tag, str):
        return None
    match = re.fullmatch(r"[vV]?([0-9]+(?:\.[0-9]+)*)(?:-beta\.([1-9][0-9]*))?", tag.strip())
    return tuple(map(int, match.group(1).split("."))) if match else None


def _beta_number(tag: str) -> Optional[int]:
    match = re.search(r"-beta\.([1-9][0-9]*)$", tag.strip())
    return int(match.group(1)) if match else None


def is_newer(latest_tag: str, current_version: str) -> bool:
    latest, current = parse_version(latest_tag), parse_version(current_version)
    if latest is None or current is None:
        return False
    width = max(len(latest), len(current))
    latest, current = latest + (0,) * (width - len(latest)), current + (0,) * (width - len(current))
    if latest != current:
        return latest > current
    latest_beta, current_beta = _beta_number(latest_tag), _beta_number(current_version)
    return False if current_beta is None else (latest_beta is None or latest_beta > current_beta)


def _release_tags(release: dict) -> Optional[Tuple[str, str]]:
    if not isinstance(release, dict):
        return None
    tag = release.get("tag")
    if not isinstance(tag, str) or not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)*", tag):
        return None
    if "actual_tag" not in release:
        return None if any(int(p) == 999999999 for p in tag[1:].split(".")) else (tag, tag)
    actual = release["actual_tag"]
    if not isinstance(actual, str):
        return None
    match = re.fullmatch(r"(v[0-9]+(?:\.[0-9]+)*)-beta\.([1-9][0-9]*)", actual)
    if (not match or tag != f"{match.group(1)}.999999999.{match.group(2)}"
            or any(int(p) == 999999999 for p in match.group(1)[1:].split("."))):
        return None
    return tag, actual


def _mirror_asset(release: dict, kind: str) -> Optional[dict]:
    if (tags := _release_tags(release)) is None:
        return None
    tag, actual_tag = tags
    suffix, assets = _ASSET_SUFFIXES.get(kind), release.get("assets")
    asset = assets.get(kind) if isinstance(assets, dict) else None
    if not suffix or not isinstance(asset, dict):
        return None
    name, size, digest = f"OpenFocus-{tag}-{suffix}", asset.get("size"), asset.get("digest")
    if (asset.get("name") != name or type(size) is not int or size <= 0
            or not isinstance(digest, str) or not SHA256_DIGEST_RE.fullmatch(digest)):
        return None
    return {"name": name, "url": f"{RELEASE_DOWNLOAD_URL}/{actual_tag}/{kind}", "size": size, "digest": digest}


def find_portable_zip_asset(release: dict) -> Optional[dict]:
    return _mirror_asset(release, platform_asset_kinds()[0])


def find_installer_asset(release: dict) -> Optional[dict]:
    return _mirror_asset(release, platform_asset_kinds()[1])


def fetch_latest_release(include_beta: bool = False, *,
                         current_version: str = "") -> Tuple[bool, str, str, Optional[dict], Optional[dict], list]:
    data = _api_get(f"{RELEASES_API_URL}?channel={'beta' if include_beta else 'stable'}")
    if (tags := _release_tags(data)) is None:
        raise ValueError("Invalid update metadata")
    _, tag = tags
    if not include_beta and (is_beta(tag) or is_beta(data.get("tag", ""))):
        raise ValueError("Beta update returned for stable channel")
    releases = data.get("releases") if isinstance(data.get("releases"), list) else []
    if not include_beta:
        releases = [item for item in releases if isinstance(item, dict) and not is_beta(item.get("tag_name", ""))]
    package = find_portable_zip_asset(data)
    if package and current_version:
        package["delta"] = select_delta_asset(
            data.get("deltas"), target_tag=tag, current_version=current_version,
            full_size=package["size"], full_digest=package["digest"],
        )
    return True, tag, RELEASES_PAGE_URL, find_installer_asset(data), package, releases


_MD_RULES = (
    (re.compile(r"^\s{0,3}#{1,6}\s*"), ""),
    (re.compile(r"`{1,3}([^`]*)`{1,3}"), r"\1"),
    (re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)"), r"\1 (\2)"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"__([^_]+)__"), r"\1"),
    (re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)"), r"\1"),
    (re.compile(r"^\s*[-*+]\s+"), "• "),
    (re.compile(r"^\s*\d+\.\s+"), lambda m: m.group().strip()),
    (re.compile(r"^\s*>\s?"), ""),
)


def _md_to_plain(md: str) -> str:
    out, in_code = [], False
    for line in (md or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            out.append("    " + line.strip())
            continue
        for pat, repl in _MD_RULES:
            line = pat.sub(repl, line)
        out.append(re.sub(r" {2,}", "  ", line.replace("|", " ")))
    text = "\n".join(out).strip()
    return text if text else (md or "").strip()


def _api_get(url: str, timeout: int = REQUEST_TIMEOUT_S) -> Optional[dict]:
    import urllib.request
    from utils._http_client import read_bounded
    from utils.updater import open_url

    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "OpenFocus"})
    with open_url(urllib.request.urlopen, req, timeout=timeout) as resp:
        raw = read_bounded(resp, _MAX_API_BYTES)
        if raw is None or not isinstance(data := json.loads(raw.decode("utf-8")), dict):
            raise ValueError("Invalid update metadata")
        return data


def _note_version(tag: str) -> tuple:
    version = parse_version(tag) or ()
    while len(version) > 1 and version[-1] == 0:
        version = version[:-1]
    return version


def _note_key(tag: str) -> tuple:
    beta = _beta_number(tag)
    return _note_version(tag), (0, beta) if beta is not None else (1, 0)


def release_note_entries(current_version: str, latest_tag: str, releases,
                         max_releases: int = _MAX_RELEASE_NOTES) -> list:
    if not parse_version(latest_tag) or max_releases <= 0:
        return []
    release_notes = _release_notes_attr("RELEASE_NOTES")
    localized = _release_notes_attr("localized_bodies")
    languages = _release_notes_attr("LANGUAGES")
    candidates, bundled_by_version = {}, {_note_version(v): bodies for v, bodies in release_notes.items()}
    in_window = lambda ver: not ((parse_version(current_version) and not is_newer(ver, current_version))
                                 or is_newer(ver, latest_tag))
    for item in releases if isinstance(releases, list) else []:
        if not isinstance(item, dict):
            continue
        tag = item.get("tag_name")
        if not isinstance(tag, str) or not re.fullmatch(r"[vV]?[0-9]+(?:\.[0-9]+)*(?:-beta\.[1-9][0-9]*)?", tag):
            continue
        if alias := re.fullmatch(r"(v[0-9]+(?:\.[0-9]+)*)\.999999999\.([1-9][0-9]*)", tag):
            actual = f"{alias.group(1)}-beta.{alias.group(2)}"
            if _release_tags({"tag": tag, "actual_tag": actual}) is None:
                continue
            tag = actual
        if not in_window(tag):
            continue
        body = item.get("body", "") if isinstance(item.get("body", ""), str) else ""
        translations = localized(body)
        if isinstance(supplied := item.get("body_i18n"), dict):
            translations.update({
                lang: text.strip() for lang, text in supplied.items()
                if lang in languages and isinstance(text, str) and text.strip()
            })
        bundled = bundled_by_version.get(_note_version(tag), {}) if _beta_number(tag) is None else {}
        translations = {**bundled, **translations}
        if localized(body):
            body = translations.get("en", "")
        entry = {
            "tag_name": tag, "body": body.strip()[:12000],
            "body_i18n": {lang: text[:12000] for lang, text in translations.items()},
        }
        if entry["body"] or entry["body_i18n"]:
            candidates.setdefault(_note_key(tag), entry)
    for version, translations in release_notes.items():
        if in_window(version):
            candidates.setdefault(_note_key(version), {
                "tag_name": "v" + version, "body": "", "body_i18n": dict(translations),
            })
    return [candidates[k] for k in sorted(candidates, reverse=True)
            if candidates[k]["body"] or candidates[k]["body_i18n"]][:max_releases]


def format_release_notes(current_version: str, latest_tag: str, releases,
                         language: str = "en", max_releases: int = _MAX_RELEASE_NOTES) -> str:
    lang = str(language).lower().replace("-", "_").split("_")[0]
    blocks = []
    for item in release_note_entries(current_version, latest_tag, releases, max_releases):
        bodies = item["body_i18n"]
        if body := (bodies.get(lang) or bodies.get("en") or item["body"]):
            ver = item["tag_name"].lstrip("vV")
            blocks.append(f"{ver}\nhttps://github.com/Xinzhe99/OpenFocus/releases/tag/v{ver}\n\n{_md_to_plain(body)}")
    return "\n\n".join(blocks)


def fetch_release_notes(current_version: str, latest_tag: str, max_releases: int = _MAX_RELEASE_NOTES,
                        timeout: int = 3, releases=None, language: str = "en") -> str:
    if not parse_version(latest_tag) or max_releases <= 0:
        return ""
    if releases is None:
        try:
            data = _api_get(RELEASES_API_URL, timeout)
        except Exception:
            _logger.debug("Release notes fetch failed", exc_info=True)
            return ""
        releases = data.get("releases", []) if isinstance(data, dict) else []
    return format_release_notes(current_version, latest_tag, releases, language, max_releases)


class DownloadCancelled(Exception):
    """Raised out of download_to_file when should_cancel() asked to stop."""


class DownloadIntegrityError(ValueError):
    """The response bytes or metadata do not match the release asset."""


def _download_length(raw: Optional[str]) -> Optional[int]:
    value = (raw or "").strip()
    if value.isascii() and value.isdecimal():
        digits = value.lstrip("0")
        if len(digits) <= 19:
            return int(digits or "0")
    return None


def _load_download_partial(part_path, metadata_path, identity):
    if identity is not None:
        try:
            offset = os.path.getsize(part_path)
            if 0 < offset < identity["size"]:
                with open(metadata_path, encoding="utf-8") as metadata_file:
                    raw = metadata_file.read(_MAX_PART_METADATA + 1)
                if len(raw) <= _MAX_PART_METADATA:
                    metadata = json.loads(raw)
                    if isinstance(metadata, dict) and metadata.get("asset") == identity:
                        etag, response_url = metadata.get("etag"), metadata.get("response_url")
                        if (isinstance(etag, str) and _STRONG_ETAG.fullmatch(etag)
                                and isinstance(response_url, str) and response_url):
                            return offset, etag, response_url
        except (OSError, ValueError, RecursionError):
            pass
    for path in (metadata_path, part_path):
        with suppress(FileNotFoundError):
            os.unlink(path)
    return 0, "", ""


def _matching_download_range(response, offset, size, etag, response_url):
    headers = response.headers
    span = _CONTENT_RANGE.fullmatch(headers.get("Content-Range", "").strip())
    raw_length = headers.get("Content-Length")
    return (response.status == 206 and span is not None
            and tuple(map(int, span.groups())) == (offset, size - 1, size)
            and (raw_length is None or _download_length(raw_length) == size - offset)
            and headers.get("ETag") == etag and response.geturl() == response_url
            and headers.get("Content-Encoding", "identity").strip().lower() == "identity")


def _write_download_response(response, paths, offset, expected_size, identity, on_progress, check_cancelled):
    from http.client import HTTPException

    part_path, metadata_path = paths
    length = _download_length(response.headers.get("Content-Length"))
    metadata = ""
    if not offset:
        with suppress(FileNotFoundError):
            os.unlink(metadata_path)
        encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
        if (response.headers.get("Content-Range") is not None
                or (expected_size and length is not None and length != expected_size)
                or (identity and encoding != "identity")):
            raise DownloadIntegrityError("Installer size does not match release metadata")
        etag = response.headers.get("ETag", "")
        if identity and _STRONG_ETAG.fullmatch(etag):
            metadata = json.dumps({"asset": identity, "etag": etag, "response_url": response.geturl()})
            if len(metadata) > _MAX_PART_METADATA:
                metadata = ""

    done, total, resumable = offset, expected_size or length or 0, bool(offset or metadata)
    with open(part_path, "ab" if offset else "wb") as output:
        if metadata:
            with open(metadata_path, "w", encoding="utf-8") as metadata_file:
                metadata_file.write(metadata)
        while True:
            check_cancelled()
            try:
                chunk = response.read(256 * 1024)
            except (OSError, HTTPException) as exc:
                _logger.debug("Download stream read failed after %d bytes", done, exc_info=True)
                return done, total, resumable, exc
            if not chunk:
                return done, total, resumable, None
            done += len(chunk)
            if expected_size and done > expected_size:
                raise DownloadIntegrityError("Installer size does not match release metadata")
            output.write(chunk)
            if on_progress is not None:
                with suppress(Exception):
                    on_progress(done, total)


def download_to_file(url: str, dest_path: str, on_progress: Callable[[int, int], None] = None,
                     should_cancel: Callable[[], bool] = None, *,
                     expected_size: int = 0, expected_digest: str = "") -> bool:
    import urllib.error
    import urllib.request
    from http.client import HTTPException
    from utils.updater import open_url

    part_path = dest_path + ".part"
    metadata_path = part_path + ".json"
    identity = ({"url": url, "size": expected_size, "digest": expected_digest.lower()}
                if expected_size > 0 and SHA256_DIGEST_RE.fullmatch(expected_digest or "") else None)

    def check_cancelled():
        if should_cancel is not None and should_cancel():
            raise DownloadCancelled("download cancelled")

    keep_partial = False
    try:
        check_cancelled()
        offset, etag, response_url = _load_download_partial(part_path, metadata_path, identity)
        while True:
            check_cancelled()
            headers = {"User-Agent": "OpenFocus", "Accept-Encoding": "identity"}
            if offset:
                headers.update({"Range": f"bytes={offset}-", "If-Range": etag})
            request = urllib.request.Request(url, headers=headers)
            try:
                response = open_url(urllib.request.urlopen, request, timeout=REQUEST_TIMEOUT_S)
            except urllib.error.HTTPError as exc:
                exc.close()
                if not offset or exc.code not in (400, 416, 501):
                    check_cancelled()
                    keep_partial = bool(offset and (exc.code == 429 or exc.code >= 500))
                    raise
            except (urllib.error.URLError, ConnectionError, TimeoutError, HTTPException):
                check_cancelled()
                keep_partial = bool(offset)
                raise
            else:
                with response:
                    status = getattr(response, "status", 200)
                    if status == 200 or (offset and _matching_download_range(
                            response, offset, expected_size, etag, response_url)):
                        done, total, resumable, read_error = _write_download_response(
                            response, (part_path, metadata_path), offset if status == 206 else 0,
                            expected_size, identity, on_progress, check_cancelled,
                        )
                        break
                    if not offset:
                        raise DownloadIntegrityError("Installer size does not match release metadata")
            with suppress(FileNotFoundError):
                os.unlink(metadata_path)
            os.unlink(part_path)
            offset, etag = 0, ""
        check_cancelled()
        if read_error is not None or (total and done != total):
            keep_partial = resumable and 0 < done < total
            if read_error is not None:
                raise read_error
            if expected_size and not keep_partial:
                raise DownloadIntegrityError("Installer size does not match release metadata")
            raise RuntimeError(f"download truncated: {done} of {total} bytes")
        if expected_digest and verify_file_digest(part_path, expected_digest, should_cancel) is not True:
            raise DownloadIntegrityError("Installer SHA-256 does not match release metadata")
        check_cancelled()
        with suppress(FileNotFoundError):
            os.unlink(metadata_path)
        os.replace(part_path, dest_path)
    finally:
        if not keep_partial:
            for path in (metadata_path, part_path):
                with suppress(OSError):
                    os.unlink(path)
    return True


def verify_file_digest(path: str, digest: str, should_cancel: Callable[[], bool] = None) -> Optional[bool]:
    match = re.match(r"^(?:sha256[:=])?([0-9a-fA-F]{64})$", str(digest or "").strip())
    if not match:
        return None
    expected, h = match.group(1).lower(), hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            if should_cancel is not None and should_cancel():
                raise DownloadCancelled("verification cancelled")
            h.update(chunk)
    return h.hexdigest() == expected


def download_verified_installer(url: str, dest_path: str, *, digest: str, size: int,
                                on_progress=None, should_cancel=None) -> None:
    if type(size) is not int or size <= 0 or not isinstance(digest, str) or not SHA256_DIGEST_RE.fullmatch(digest):
        raise ValueError("Installer verification metadata is missing or invalid")
    download_to_file(url, dest_path, on_progress, should_cancel, expected_size=size, expected_digest=digest)


def check_async(current_version: str, on_result: Callable[..., None], quiet: bool = False,
                include_beta: bool = False, *, with_offer: bool = False) -> None:
    def worker():
        try:
            options = {"current_version": current_version} if with_offer else {}
            ok, tag, url, asset, portable_zip, releases = fetch_latest_release(include_beta, **options)
            if not ok:
                raise ValueError("Invalid update metadata")
            setup_url, zip_url = (asset or {}).get("url", ""), (portable_zip or {}).get("url", "")
            zip_digest = (portable_zip or {}).get("digest", "")
            if is_newer(tag, current_version):
                args = ("update", tag, url, zip_url, setup_url, zip_digest,
                        release_note_entries(current_version, tag, releases))
                if with_offer:
                    offer = UpdateOffer(tag, zip_url, zip_digest, portable_zip.get("size", 0),
                                        portable_zip.get("delta")) if portable_zip else None
                    installer = InstallerOffer(tag, setup_url, asset["digest"], asset["size"]) if asset else None
                    on_result(*args, offer, installer)
                else:
                    on_result(*args)
            elif not quiet:
                on_result("latest", tag or "", url)
        except Exception as exc:
            from utils.tls import classify_network_error
            _logger.warning(
                "Update check failed (%s: %s)",
                classify_network_error(exc),
                type(exc).__name__,
            )
            _logger.debug("Update check failure details", exc_info=True)
            if not quiet:
                on_result("error", "", RELEASES_PAGE_URL)
    threading.Thread(target=worker, daemon=True, name="update-check").start()
