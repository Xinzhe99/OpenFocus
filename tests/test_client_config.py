import io
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from utils.client_config import ClientConfigClient


SCOPE = dict(version="1.2.3-beta.1+build", platform="windows", channel="stable", language="en")
ETAG = '"configuration-1"'


@pytest.fixture
def payload():
    return {
        "lang": "en",
        "notices": [{
            "id": "maintenance-1",
            "severity": "warn",
            "display_style": "runtime_banner",
            "dismissible": True,
            "title": "Scheduled maintenance",
            "body": "The service may be unavailable.\nPlease try again later.",
            "cta_label": "Status page",
            "cta_url": "https://openfocus.top/status#maintenance",
        }],
        "release": {
            "current_version_status": "recalled",
            "min_supported_version": "1.1.0",
            "latest_recommended_version": "1.2.4",
            "update_eligible": True,
            "reason": "This release has a stability issue.",
            "update_url": "https://openfocus.top/#download",
            "revision": 3,
            "rollout_percent": 0,
        },
        "terms": {"version": "2026-11", "required": True, "reconsent_required": False},
        "feature_flags": {"example_feature": True, "disabled_feature": False},
        "telemetry_enabled": False,
    }


class Response(io.BytesIO):
    def __init__(self, value, *, etag=ETAG, max_age=60, age=None):
        super().__init__(value if isinstance(value, bytes) else json.dumps(value).encode("utf-8"))
        self.headers = {
            "ETag": etag,
            "Cache-Control": f"public, max-age={max_age}, must-revalidate",
        }
        if age is not None:
            self.headers["Age"] = str(age)

    def getcode(self):
        return 200


class Origin:
    def __init__(self):
        self.requests = []
        self.responses = []
        self.now = 1000.0

    def open(self, request, *, timeout):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def clock(self):
        return self.now

    def not_modified(self, *, max_age, etag=ETAG):
        self.responses.append(HTTPError(
            "https://account.openfocus.top/v1/client-config", 304, "Not Modified",
            {"ETag": etag, "Cache-Control": f"public, max-age={max_age}, must-revalidate"},
            io.BytesIO(),
        ))


@pytest.fixture
def origin():
    return Origin()


def test_request_is_anonymous_and_fresh_disk_cache_skips_network(tmp_path, origin, payload):
    cache = tmp_path / "client-config.json"
    args = dict(SCOPE, install_id="rollout+id/with=escapes")
    client = ClientConfigClient(cache, opener=origin.open, clock=origin.clock)
    origin.responses.append(Response(payload, max_age=50, age=5))
    refreshed = client.refresh(**args)
    request, = origin.requests
    url = urlsplit(request.full_url)
    assert (url.scheme, url.hostname, url.path) == ("https", "account.openfocus.top", "/v1/client-config")
    assert request.get_method() == "GET"
    assert parse_qs(url.query) == {
        "version": [SCOPE["version"]], "platform": ["windows"], "channel": ["stable"],
        "lang": ["en"], "install_id": [args["install_id"]],
    }
    assert all(name.lower() not in {"authorization", "cookie"} for name, _ in request.header_items())
    assert refreshed.delay_seconds == 45
    assert refreshed.config.notices[0].cta_url == payload["notices"][0]["cta_url"]
    assert refreshed.config.notices[0].body == payload["notices"][0]["body"]
    assert refreshed.config.release.current_version_status == "recalled"
    assert refreshed.config.release.update_eligible is True
    assert refreshed.config.release.rollout_percent == 0
    assert refreshed.config.release.revision == 3
    assert refreshed.config.terms.version == "2026-11"
    assert refreshed.config.terms.required is True
    assert refreshed.config.terms.reconsent_required is False
    assert refreshed.config.feature_flags == payload["feature_flags"]
    assert refreshed.config.telemetry_enabled is False
    assert args["install_id"] not in cache.read_text(encoding="utf-8")

    origin.now += 12
    restarted = ClientConfigClient(cache, opener=origin.open, clock=origin.clock)
    cached = restarted.refresh(**args)
    assert cached.config == refreshed.config
    assert cached.delay_seconds == 33
    assert origin.requests == [request]


def test_stale_cache_sends_etag_and_304_extends_disk_freshness(tmp_path, origin, payload):
    cache = tmp_path / "client-config.json"
    client = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    origin.responses.append(Response(payload, max_age=15))
    initial = client.refresh(**SCOPE)
    assert "install_id" not in parse_qs(urlsplit(origin.requests[0].full_url).query)

    origin.now += 15
    origin.not_modified(max_age=40, etag=f"W/{ETAG}")
    restarted = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    revalidated = restarted.refresh(**SCOPE)
    assert origin.requests[-1].get_header("If-none-match") == ETAG
    assert revalidated.config == initial.config
    assert revalidated.delay_seconds == 40

    origin.now += 38
    cached = ClientConfigClient(cache, opener=origin, clock=origin.clock).refresh(**SCOPE)
    assert cached.config == initial.config
    assert cached.delay_seconds == 2
    assert len(origin.requests) == 2


def test_expired_notice_is_hidden_on_failure_and_can_be_revalidated(tmp_path, origin, payload):
    client = ClientConfigClient(tmp_path / "client-config.json", opener=origin, clock=origin.clock)
    origin.responses.append(Response(payload, max_age=5))
    initial = client.refresh(**SCOPE)

    origin.now += 5
    origin.responses.append(URLError("Network unavailable"))
    failed = client.refresh(**SCOPE)
    assert failed.config is None
    assert failed.delay_seconds > 0
    assert origin.requests[-1].get_header("If-none-match") == ETAG

    origin.now += failed.delay_seconds
    origin.not_modified(max_age=60)
    assert client.refresh(**SCOPE).config == initial.config


def test_zero_max_age_checks_on_each_refresh_without_rewriting_validator(tmp_path, origin, payload):
    cache = tmp_path / "client-config.json"
    client = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    origin.responses.append(Response(payload, max_age=0))
    first = client.refresh(**SCOPE)
    assert first.config.notices
    assert first.delay_seconds > 0

    os.utime(cache, (10_000, 10_000))
    saved_time = cache.stat().st_mtime_ns
    origin.now += 1
    origin.not_modified(max_age=0)
    assert client.refresh(**SCOPE) == first
    assert origin.requests[-1].get_header("If-none-match") == ETAG
    assert cache.stat().st_mtime_ns == saved_time

    origin.responses.append(URLError("Network unavailable"))
    assert client.refresh(**SCOPE).config is None


@pytest.mark.parametrize("dimension, alternative", [
    ("version", "1.8.0"), ("platform", "macos"), ("channel", "beta"),
    ("language", "zh"), ("install_id", "other-rollout"),
])
def test_cache_keys_keep_request_scopes_isolated(tmp_path, origin, payload, dimension, alternative):
    cache = tmp_path / "client-config.json"
    client = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    origin.responses.append(Response(payload))
    original = client.refresh(**SCOPE).config
    other = dict(SCOPE, **{dimension: alternative})

    origin.responses.append(URLError("Network unavailable"))
    assert client.refresh(**other).config is None
    assert origin.requests[-1].get_header("If-none-match") is None

    payload["notices"][0]["title"] = "Other scope"
    origin.responses.append(Response(payload, etag='"configuration-2"'))
    assert client.refresh(**other).config.notices[0].title == "Other scope"
    restarted = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    assert restarted.refresh(**SCOPE).config == original
    assert restarted.refresh(**other).config.notices[0].title == "Other scope"
    assert len(origin.requests) == 3


def test_unmatched_304_cannot_extend_an_expired_notice(tmp_path, origin, payload):
    client = ClientConfigClient(tmp_path / "client-config.json", opener=origin, clock=origin.clock)
    origin.responses.append(Response(payload, max_age=5))
    assert client.refresh(**SCOPE).config.notices

    origin.now += 5
    origin.not_modified(max_age=60, etag='"unrelated-configuration"')
    assert client.refresh(**SCOPE).config is None


def test_invalid_notices_and_unsafe_actions_cannot_reach_consumers(tmp_path, origin, payload):
    valid = payload["notices"][0]
    payload["notices"] += [
        dict(valid, id="bad/control"),
        dict(valid, id="bad-severity", severity="emergency"),
        dict(valid, id="bad-style", display_style="modal"),
        dict(valid, id="empty-title", title=" "),
        dict(valid, id="bad-body", body="Bad\x00body"),
        dict(valid, id="unsafe-cta", cta_url="javascript:alert(1)"),
        dict(valid, id="unsafe-host", cta_url="https://openfocus.top@other.example/"),
        dict(valid, id="malformed-host", cta_url="https://[::1]suffix/"),
        dict(valid, title="Duplicate notice"),
    ]
    payload["release"]["update_url"] = "http://openfocus.top/#download"
    payload["feature_flags"].update({"counter": 1, "string_value": "true"})
    origin.responses.append(Response(payload))
    client = ClientConfigClient(tmp_path / "client-config.json", opener=origin, clock=origin.clock)

    config = client.refresh(**SCOPE).config
    assert [notice.id for notice in config.notices] == [
        "maintenance-1", "unsafe-cta", "unsafe-host", "malformed-host",
    ]
    assert config.notices[0].title == "Scheduled maintenance"
    assert all(notice.cta_label == notice.cta_url == "" for notice in config.notices[1:])
    assert config.release.current_version_status == "recalled"
    assert config.release.update_url == ""
    assert config.feature_flags == {"example_feature": True, "disabled_feature": False}


@pytest.mark.parametrize("group, field, bad_value", [
    ("release", "current_version_status", "ban"),
    ("release", "rollout_percent", True),
    ("terms", "reconsent_required", "false"),
    (None, "telemetry_enabled", 1),
])
def test_malformed_policy_is_unavailable_and_does_not_seed_cache(
    tmp_path, origin, payload, group, field, bad_value,
):
    cache = tmp_path / "client-config.json"
    (payload if group is None else payload[group])[field] = bad_value
    origin.responses.append(Response(payload))
    client = ClientConfigClient(cache, opener=origin, clock=origin.clock)

    assert client.refresh(**SCOPE).config is None
    assert not cache.exists()


def test_oversized_responses_and_startup_cache_are_unavailable(tmp_path, origin, payload):
    cache = tmp_path / "client-config.json"
    origin.responses.append(Response(payload))
    client = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    assert client.refresh(**SCOPE).config.notices
    with cache.open("ab") as stream:
        stream.write(b" " * (2 * 1024 * 1024))

    oversized = json.dumps(payload).encode("utf-8") + b" " * (512 * 1024)
    origin.responses.append(Response(oversized))
    restarted = ClientConfigClient(cache, opener=origin, clock=origin.clock)
    assert restarted.refresh(**SCOPE).config is None
    assert origin.requests[-1].get_header("If-none-match") is None
