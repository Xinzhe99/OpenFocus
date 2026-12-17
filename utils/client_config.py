"""Anonymous client configuration and its conditional HTTP cache."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from types import MappingProxyType
from typing import Mapping

from utils.app_paths import user_cache_dir, user_data_dir
from utils.logging_setup import get_logger


_logger = get_logger(__name__)
_CONFIG_URL = "https://account.openfocus.top/v1/client-config"
_REQUEST_TIMEOUT = 10
_RETRY_SECONDS = 30
_MAX_RESPONSE_BYTES = 256 * 1024
_MAX_CACHE_ENTRIES = 4
_MAX_CACHE_BYTES = _MAX_CACHE_ENTRIES * (_MAX_RESPONSE_BYTES + 1024)
_MAX_DELTA_SECONDS = 2 ** 31 - 1
_NOTICE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_FLAG_KEY = re.compile(r"[a-z0-9_]{2,48}")
_CACHE_KEY = re.compile(r"[0-9a-f]{64}")
_ETAG = re.compile(r'(?:W/)?"[\x21\x23-\x7e]*"')
_BAD_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_LINK_AUTHORITY = re.compile(
    rf"(?:{_HOST_LABEL}(?:\.{_HOST_LABEL})*\.?|\[[0-9a-f:.]+\])(?::[0-9]+)?",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True)
class ClientNotice:
    id: str
    severity: str
    display_style: str
    dismissible: bool
    title: str
    body: str
    cta_label: str
    cta_url: str


@dataclass(frozen=True)
class ReleasePolicy:
    current_version_status: str
    min_supported_version: str
    latest_recommended_version: str
    update_eligible: bool
    reason: str
    update_url: str
    revision: int
    rollout_percent: int


@dataclass(frozen=True)
class TermsPolicy:
    version: str
    required: bool
    reconsent_required: bool


@dataclass(frozen=True)
class ClientConfig:
    notices: tuple[ClientNotice, ...]
    release: ReleasePolicy
    terms: TermsPolicy
    feature_flags: Mapping[str, bool]
    telemetry_enabled: bool


@dataclass(frozen=True)
class ConfigRefresh:
    config: ClientConfig | None
    delay_seconds: float


@dataclass(frozen=True)
class _CacheEntry:
    config: ClientConfig
    etag: str
    max_age: int
    fresh_from: float
    fresh_until: float


def _open_request(request, *, timeout):
    from urllib.request import HTTPRedirectHandler, build_opener
    from utils.tls import https_handlers

    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    return build_opener(_NoRedirect(), *https_handlers()).open(request, timeout=timeout)


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("Expected object")
    return value


def _text(value, limit, *, required=False, multiline=False):
    if not isinstance(value, str) or len(value) > limit or _BAD_TEXT.search(value):
        raise ValueError("Invalid text")
    if (required and not value.strip()) or (not multiline and any(c in value for c in "\r\n\t")):
        raise ValueError("Invalid text")
    return value


def _bool(value):
    if type(value) is not bool:
        raise ValueError("Expected boolean")
    return value


def _int_in_range(value, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("Invalid integer")
    return value


def _https_url(value):
    from urllib.parse import urlsplit

    try:
        value = _text(value, 2048, required=True)
        if "\\" in value or any(c.isspace() for c in value):
            return ""
        parsed = urlsplit(value)
        if (
            parsed.scheme == "https"
            and _LINK_AUTHORITY.fullmatch(parsed.netloc)
            and parsed.port != 0
        ):
            return value
    except ValueError:
        pass
    return ""


def _parse_notices(values):
    notices = []
    seen = set()
    for value in values:
        try:
            data = _object(value)
            notice_id = _text(data.get("id"), 128)
            severity = data.get("severity")
            style = data.get("display_style")
            if (
                not _NOTICE_ID.fullmatch(notice_id)
                or notice_id in seen
                or severity not in ("info", "warn", "critical")
                or style not in ("runtime_banner", "banner")
            ):
                continue
            label = _text(data.get("cta_label", ""), 40).strip()
            url = _https_url(data.get("cta_url")) if label else ""
            notice = ClientNotice(
                id=notice_id,
                severity=severity,
                display_style=style,
                dismissible=_bool(data.get("dismissible")),
                title=_text(data.get("title"), 120, required=True),
                body=_text(data.get("body"), 500, required=True, multiline=True),
                cta_label=label if url else "",
                cta_url=url,
            )
        except ValueError:
            continue
        notices.append(notice)
        seen.add(notice_id)
    return tuple(notices)


def _parse_config(value):
    data = _object(value)
    notices = data.get("notices")
    if not isinstance(notices, list) or len(notices) > 10:
        raise ValueError("Invalid notices")
    release = _object(data.get("release"))
    terms = _object(data.get("terms"))
    flags = _object(data.get("feature_flags"))
    status = release.get("current_version_status")
    if status not in ("ok", "deprecated", "recalled"):
        raise ValueError("Invalid release status")
    return ClientConfig(
        notices=_parse_notices(notices),
        release=ReleasePolicy(
            current_version_status=status,
            min_supported_version=_text(release.get("min_supported_version"), 48),
            latest_recommended_version=_text(release.get("latest_recommended_version"), 48),
            update_eligible=_bool(release.get("update_eligible")),
            reason=_text(release.get("reason"), 240, multiline=True),
            update_url=_https_url(release.get("update_url")),
            revision=_int_in_range(release.get("revision"), 2 ** 53 - 1),
            rollout_percent=_int_in_range(release.get("rollout_percent"), 100),
        ),
        terms=TermsPolicy(
            version=_text(terms.get("version"), 128, required=True),
            required=_bool(terms.get("required")),
            reconsent_required=_bool(terms.get("reconsent_required")),
        ),
        feature_flags=MappingProxyType({
            key: enabled for key, enabled in flags.items()
            if type(enabled) is bool and _FLAG_KEY.fullmatch(key)
        }),
        telemetry_enabled=_bool(data.get("telemetry_enabled")),
    )


def _read_json(stream, limit):
    raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Configuration exceeds size limit")
    return json.loads(raw.decode("utf-8"))


def _etag(value):
    if isinstance(value, str) and len(value) <= 256 and _ETAG.fullmatch(value):
        return value
    return ""


def _delta_seconds(raw):
    if len(raw) <= 10 and raw.isascii() and raw.isdecimal():
        return min(int(raw), _MAX_DELTA_SECONDS)
    return 0


def _max_age(headers, fallback):
    raw = headers.get("cache-control")
    if raw is None:
        return fallback
    directives = {}
    for directive in raw.split(","):
        key, _, value = directive.strip().partition("=")
        directives[key.strip().lower()] = value.strip().strip('"')
    if "no-store" in directives:
        return None
    if "no-cache" in directives:
        return 0
    return _delta_seconds(directives.get("max-age", ""))


def _remaining_freshness(headers, max_age, started, now):
    from email.utils import parsedate_to_datetime

    age = _delta_seconds(headers.get("age", "")) + max(0, now - started)
    if headers.get("date"):
        try:
            date = parsedate_to_datetime(headers["date"])
            if date.tzinfo is not None:
                age = max(age, now - date.timestamp())
        except (ValueError, OverflowError, OSError):
            pass
    return max(0, max_age - age)


def _load_entries(path):
    try:
        with path.open("rb") as stream:
            stored = _object(_read_json(stream, _MAX_CACHE_BYTES))
        if len(stored) > _MAX_CACHE_ENTRIES:
            return {}
    except (OSError, ValueError, RecursionError):
        return {}
    entries = {}
    for key, value in stored.items():
        if not _CACHE_KEY.fullmatch(key):
            continue
        try:
            data = _object(value)
            max_age = _int_in_range(data.get("max_age"), _MAX_DELTA_SECONDS)
            start, end = data.get("fresh_from"), data.get("fresh_until")
            if not all(type(x) in (int, float) and math.isfinite(x) for x in (start, end)):
                continue
            if not 0 <= end - start <= max_age + 0.000001:
                continue
            entries[key] = _CacheEntry(
                _parse_config(data.get("config")), _etag(data.get("etag")), max_age, start, end,
            )
        except (ValueError, OverflowError):
            continue
    return entries


def _save_entries(path, entries):
    stored = {}
    for key, entry in entries.items():
        config = entry.config
        stored[key] = {
            "max_age": entry.max_age,
            "fresh_from": entry.fresh_from,
            "fresh_until": entry.fresh_until,
            "etag": entry.etag,
            "config": {
                "notices": [asdict(notice) for notice in config.notices],
                "release": asdict(config.release),
                "terms": asdict(config.terms),
                "feature_flags": dict(config.feature_flags),
                "telemetry_enabled": config.telemetry_enabled,
            },
        }
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".client-config-", delete=False) as stream:
            temporary = stream.name
            json.dump(stored, stream, ensure_ascii=False, separators=(",", ":"))
        os.replace(temporary, path)
        temporary = None
    except OSError:
        pass
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


class ClientConfigClient:
    """Refresh configuration synchronously from a single polling worker."""

    def __init__(self, cache_path=None, *, opener=None, clock=time.time):
        if cache_path is None:
            directory = user_data_dir() if os.environ.get("OPENFOCUS_DATA_DIR") else user_cache_dir()
            cache_path = directory / "client-config.json"
        self._cache_path = Path(cache_path)
        self._opener = _open_request if opener is None else getattr(opener, "open", opener)
        self._clock = clock
        self._entries = None

    def refresh(self, *, version, platform, channel, language, install_id=None) -> ConfigRefresh:
        from http.client import HTTPException
        from urllib.error import HTTPError
        from urllib.parse import urlencode
        from urllib.request import Request

        params = {"version": version, "platform": platform, "channel": channel, "lang": language}
        if install_id:
            params["install_id"] = install_id
        query = urlencode(params)
        key = sha256(query.encode("ascii")).hexdigest()
        if self._entries is None:
            self._entries = _load_entries(self._cache_path)
        cached = self._entries.get(key)
        started = self._clock()
        if cached and cached.fresh_from <= started < cached.fresh_until:
            return ConfigRefresh(cached.config, cached.fresh_until - started)

        headers = {"Accept": "application/json"}
        if cached and cached.etag:
            headers["If-None-Match"] = cached.etag
        request = Request(f"{_CONFIG_URL}?{query}", headers=headers, method="GET")
        try:
            try:
                response = self._opener(request, timeout=_REQUEST_TIMEOUT)
            except HTTPError as error:
                if error.code != 304:
                    error.close()
                    raise
                response = error
            with response:
                status = response.getcode()
                headers = {key.lower(): value for key, value in response.headers.items()}
                etag = _etag(headers.get("etag"))
                if status == 304 and cached and cached.etag:
                    if "etag" in headers and etag.removeprefix("W/") != cached.etag.removeprefix("W/"):
                        raise ValueError("Mismatched ETag")
                    config = cached.config
                    etag = etag or cached.etag
                    max_age = _max_age(headers, cached.max_age)
                elif status == 200:
                    config = _parse_config(_read_json(response, _MAX_RESPONSE_BYTES))
                    max_age = _max_age(headers, 0)
                else:
                    raise ValueError("Unexpected status")
        except (OSError, HTTPException, ValueError, RecursionError) as error:
            _logger.debug("Client configuration refresh failed (%s)", type(error).__name__)
            return ConfigRefresh(None, _RETRY_SECONDS)

        now = self._clock()
        remaining = _remaining_freshness(headers, max_age, started, now) if max_age else 0
        entry = None
        if max_age is not None and (remaining or etag):
            # An immediately stale entry only needs its validator and max-age.
            fresh_from, fresh_until = (now, now + remaining) if remaining else (0, 0)
            entry = _CacheEntry(config, etag, max_age, fresh_from, fresh_until)
        if entry != cached:
            self._entries.pop(key, None)
            if entry is not None:
                self._entries[key] = entry
                if len(self._entries) > _MAX_CACHE_ENTRIES:
                    self._entries.pop(next(iter(self._entries)))
            _save_entries(self._cache_path, self._entries)

        if max_age and not remaining:
            return ConfigRefresh(None, 1)
        return ConfigRefresh(config, remaining or 1)
