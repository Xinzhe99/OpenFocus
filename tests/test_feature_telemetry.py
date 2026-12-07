"""Comprehensive unit, contract-parity, and instrumentation tests for feature telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import threading
import time
import urllib.error

import numpy as np
import pytest

from core.algorithms import fusion_algorithms, registration_algorithms
from utils import feature_telemetry as ft


_BACKEND_VERSION_RE = re.compile(
    r"^[0-9]+(?:\.[0-9]+){1,3}(?:-[A-Za-z0-9._-]{1,24})?$"
)
_ALLOWED_EVENT_KEYS = frozenset({
    "feature", "outcome", "source", "fusion_method", "align_method",
    "image_width", "image_height", "layer_count", "input_format",
    "raw_subtype", "bit_depth", "compute_backend", "gpu_fallback",
    "duration_ms", "error_code", "count",
})


def test_v2_catalog_matches_backend():
    assert ft.ALLOWED_FEATURES == {
        "fusion", "align", "crop_only", "compare_all", "flat_field",
        "live_preview", "wipe_compare", "retouch", "auto_background", "raw_develop",
        "roi", "crop", "label", "scale_bar", "watermark", "exposure_match", "sharpness_curve",
        "depth_map", "depth_measurement", "stitch",
        "import", "demo_stack", "project_save", "project_open", "render_queue",
        "render_substacks", "batch", "batch_converter", "watch_folder",
        "export", "export_image", "export_layered_tiff", "export_video", "export_gif",
        "export_turntable", "export_stereo_3d", "export_html_3d", "export_html_anim",
        "export_mesh_3d", "other",
    }
    assert ft.ALLOWED_SOURCES == {"gui", "cli", "batch", "watch", "control"}


def assert_backend_contract(payload: dict) -> None:
    """Strictly mirror openfocus-cloud account/feature_telemetry.js validation."""
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert len(raw) <= ft.TELEMETRY_MAX_BODY_BYTES
    assert set(payload.keys()) == {"app_version", "platform", "events"}
    assert type(payload["app_version"]) is str
    assert len(payload["app_version"]) <= 32
    assert _BACKEND_VERSION_RE.fullmatch(payload["app_version"])
    assert payload["platform"] in ft.ALLOWED_PLATFORMS

    events = payload["events"]
    assert isinstance(events, list) and 1 <= len(events) <= 50
    for ev in events:
        assert set(ev.keys()) == _ALLOWED_EVENT_KEYS
        assert ev["feature"] in ft.ALLOWED_FEATURES
        assert ev["outcome"] in ft.ALLOWED_OUTCOMES
        assert ev["source"] in ft.ALLOWED_SOURCES
        assert ev["fusion_method"] is None or ev["fusion_method"] in ft.ALLOWED_FUSION_METHODS
        assert ev["align_method"] is None or ev["align_method"] in ft.ALLOWED_ALIGN_METHODS

        w, h = ev["image_width"], ev["image_height"]
        assert (w is None) == (h is None)
        if w is not None:
            assert type(w) is int and 1 <= w <= 100000
            assert type(h) is int and 1 <= h <= 100000

        if ev["layer_count"] is not None:
            assert type(ev["layer_count"]) is int and 1 <= ev["layer_count"] <= 10000

        assert ev["input_format"] in ft.ALLOWED_INPUT_FORMATS
        if ev["input_format"] == "raw":
            assert ev["raw_subtype"] in ft.ALLOWED_RAW_SUBTYPES
        else:
            assert ev["raw_subtype"] is None

        assert ev["bit_depth"] in ft.ALLOWED_BIT_DEPTHS
        assert ev["compute_backend"] in ft.ALLOWED_COMPUTE_BACKENDS
        assert type(ev["gpu_fallback"]) is bool

        if ev["duration_ms"] is not None:
            assert type(ev["duration_ms"]) is int and 0 <= ev["duration_ms"] <= 86400000

        if ev["outcome"] == "failed":
            assert ev["error_code"] in ft.ALLOWED_ERROR_CODES
        else:
            assert ev["error_code"] is None

        assert type(ev["count"]) is int and 1 <= ev["count"] <= 1000


@pytest.fixture(autouse=True)
def _clean_telemetry_singleton(monkeypatch):
    """Ensure every test in this module starts clean and never hits the network."""
    original_send = ft._send
    monkeypatch.setattr(ft, "_send", lambda payload, **kwargs: False)
    ft.get_feature_telemetry().reset(enabled=False)
    yield original_send
    ft.get_feature_telemetry().reset(enabled=False)


# ---------------------------------------------------------------------------
# 1. Consent & Privacy Gating
# ---------------------------------------------------------------------------

def test_disabled_reporter_is_noop_and_sends_nothing():
    sent: list[dict] = []
    reporter = ft.FeatureTelemetry(
        sender=lambda p: sent.append(dict(p)) or True,
        enabled=False,
        platform_provider=lambda: "windows",
    )
    assert not reporter.is_enabled()
    assert reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b") is False
    assert reporter.pending_count() == 0
    assert reporter.flush_sync(timeout=0.5) is True
    assert sent == []


def test_disabling_wipes_buffer_and_blocks_flush():
    sent: list[dict] = []
    reporter = ft.FeatureTelemetry(
        sender=lambda p: sent.append(dict(p)) or True,
        enabled=True,
        flush_interval=60.0,
        flush_threshold=50,
        platform_provider=lambda: "linux",
    )
    assert reporter.record(feature="fusion", outcome="success", fusion_method="stackmffv4") is True
    assert reporter.pending_count() == 1
    reporter.set_enabled(False)
    assert reporter.pending_count() == 0
    assert reporter.flush_sync(timeout=0.5) is True
    assert sent == []


def test_usage_analytics_toggle_syncs_feature_telemetry(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from utils import usage_analytics

    monkeypatch.setattr(usage_analytics, "_send", lambda payload: False)
    settings = QSettings(str(tmp_path / "telemetry_toggle.ini"), QSettings.Format.IniFormat)
    settings.setValue(usage_analytics.ENABLED_KEY, True)
    analytics = usage_analytics.UsageAnalytics(settings=settings, sender=lambda payload: False)
    try:
        telemetry = ft.get_feature_telemetry()
        assert telemetry.is_enabled() is True
        assert ft.record_feature_event(feature="fusion", outcome="success", fusion_method="openfocus_b")
        assert telemetry.pending_count() == 1

        analytics.set_enabled(False)
        assert telemetry.is_enabled() is False
        assert telemetry.pending_count() == 0
        assert not ft.record_feature_event(feature="fusion", outcome="success")

        analytics.set_enabled(True)
        assert telemetry.is_enabled() is True
        assert ft.record_feature_event(feature="export", outcome="success")
        assert telemetry.pending_count() == 1
    finally:
        analytics.shutdown()


def test_remote_gate_preserves_local_preferences_and_discards_pending_events(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from utils.usage_analytics import UsageAnalytics

    sent: list[dict] = []
    monkeypatch.setattr(ft, "_send", lambda payload, **kwargs: sent.append(payload) or True)
    monkeypatch.setattr(UsageAnalytics, "start", lambda self: None)
    path = tmp_path / "telemetry_toggle.ini"
    settings = QSettings(str(path), QSettings.Format.IniFormat)
    analytics = UsageAnalytics(settings=settings)
    telemetry = ft.get_feature_telemetry()
    try:
        analytics.set_enabled(True)
        assert ft.record_feature_event(feature="fusion", outcome="success")
        assert telemetry.has_pending()

        ft.set_remote_telemetry_enabled(False)
        assert analytics.enabled() is True
        assert ft._read_enabled_from_ini_file(path) is True
        assert telemetry.pending_count() == 0
        assert telemetry.flush_sync(timeout=0.5)
        assert sent == []

        analytics.set_enabled(False)
        ft.set_remote_telemetry_enabled(True)
        assert analytics.enabled() is False
        assert ft._read_enabled_from_ini_file(path) is False
        assert not ft.is_feature_telemetry_enabled()
        assert not ft.record_feature_event(feature="fusion", outcome="success")

        ft.set_remote_telemetry_enabled(False)
        analytics.set_enabled(True)
        assert analytics.enabled() is True
        assert ft._read_enabled_from_ini_file(path) is True
        assert not ft.is_feature_telemetry_enabled()
        assert not ft.record_feature_event(feature="fusion", outcome="success")

        ft.set_remote_telemetry_enabled(True)
        assert ft.is_feature_telemetry_enabled()
        assert ft.record_feature_event(feature="export", outcome="success")
        assert telemetry.flush_sync(timeout=0.5)
        assert [event["feature"] for batch in sent for event in batch["events"]] == ["export"]
    finally:
        analytics.shutdown()


def test_remote_reenable_respects_environment_and_shutdown(monkeypatch):
    reporter = ft.FeatureTelemetry(enabled=True)
    reporter.set_remote_telemetry_enabled(False)
    with monkeypatch.context() as env:
        env.setenv(ft.DISABLE_ENV_VAR, "1")
        reporter.set_remote_telemetry_enabled(True)
        assert not reporter.is_enabled()
        assert not reporter.record(feature="export", outcome="success")

    reporter.set_remote_telemetry_enabled(False)
    reporter.shutdown(timeout=0)
    reporter.set_remote_telemetry_enabled(True)
    assert not reporter.is_enabled()
    assert not reporter.record(feature="export", outcome="success")


# ---------------------------------------------------------------------------
# 2. Allowlist Normalization & Metadata Profiling
# ---------------------------------------------------------------------------

def test_all_registered_algorithms_map_to_explicit_allowlist():
    for spec in fusion_algorithms():
        normalized = ft.normalize_fusion_method(spec.id)
        assert normalized in ft.ALLOWED_FUSION_METHODS
        assert normalized != "other", f"Unmapped fusion algorithm: {spec.id}"

    for spec in registration_algorithms():
        normalized = ft.normalize_align_method(spec.id)
        assert normalized in ft.ALLOWED_ALIGN_METHODS
        assert normalized != "other", f"Unmapped alignment algorithm: {spec.id}"


@pytest.mark.parametrize("raw,expected", [
    ("stackmffv1", "stackmff"),
    ("stackmff_v1", "stackmff"),
    ("StackMFF-V4", "stackmffv4"),
    ("gfg_fgf", "gfgfgf"),
    ("gfg-fgf", "gfgfgf"),
    ("gff", "guided_filter"),
    ("guided", "guided_filter"),
    ("openfocusa", "openfocus_a"),
    ("of-b", "openfocus_b"),
    ("none", None),
    (None, None),
    ("experimental_custom_algo", "other"),
])
def test_fusion_method_aliases(raw, expected):
    assert ft.normalize_fusion_method(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("none", "none"),
    ("sift", "homography"),
    ("sift_homography", "homography"),
    ("sift_ecc", "homography_ecc"),
    ("homography_then_ecc", "homography_ecc"),
    ("openfocus_align", "openfocus"),
    ("affine", "similarity"),
    ("both", "both"),
    ("center_crop", "other"),
    ("unknown_align", "other"),
    (None, None),
])
def test_align_method_aliases(raw, expected):
    assert ft.normalize_align_method(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("CUDAExecutionProvider", "cuda"),
    ("TORCH_CUDA", "cuda"),
    ("CUDA + CPU", "cuda"),
    ("TensorRT", "cuda"),
    ("DmlExecutionProvider", "directml"),
    ("DirectML", "directml"),
    ("dml", "directml"),
    ("CoreMLExecutionProvider", "mps"),
    ("MPS", "mps"),
    ("OpenCL (GPU)", "opencl"),
    ("cl", "opencl"),
    ("CPUExecutionProvider", "cpu"),
    ("CPU", "cpu"),
    ("ROCMExecutionProvider", "unknown"),
    ("", "unknown"),
    (None, "unknown"),
])
def test_compute_backend_normalization(raw, expected):
    assert ft.normalize_compute_backend(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    (np.dtype("uint8"), "8bit"),
    (np.dtype("uint16"), "16bit"),
    (np.dtype("float32"), "32bit_float"),
    (np.dtype("float64"), "32bit_float"),
    (8, "8bit"),
    (16, "16bit"),
    (32, "32bit_float"),
    (True, "unknown"),
    ("bogus", "unknown"),
])
def test_bit_depth_normalization(raw, expected):
    assert ft.normalize_bit_depth(raw) == expected


def test_error_classification_never_leaks_free_text():
    secret = r"C:\Users\Alice\Private\Specimen_42.arw"
    cases = [
        (MemoryError(f"failed on {secret}"), "oom"),
        (RuntimeError(f"Out of memory allocating tile for {secret}"), "oom"),
        (RuntimeError(f"ECC alignment did not converge for {secret}"), "alignment_failed"),
        (RuntimeError(f"LibRaw decode error on {secret}"), "decode_failed"),
        (RuntimeError(f"DirectML device error on {secret}"), "gpu_error"),
        (RuntimeError(f"Render subprocess crashed exit code -11 on {secret}"), "worker_crash"),
        (PermissionError(f"Access denied writing {secret}"), "io_error"),
        (ValueError(f"Transparent CMYK unsupported format {secret}"), "unsupported_format"),
        (TimeoutError(f"Timed out reading {secret}"), "timeout"),
        ("CANCELLED: user cancelled", "cancelled"),
        (RuntimeError(f"Completely unexpected mystery failure {secret}"), "other"),
    ]
    for exc, expected in cases:
        code = ft.classify_error_code(exc)
        assert code == expected
        assert code in ft.ALLOWED_ERROR_CODES
        assert "Alice" not in code and "Specimen" not in code


@dataclass
class _MetaFrame:
    path: str
    shape: tuple[int, int, int]
    dtype: np.dtype
    page: int = 0
    _raw_kind: str = ""
    linear_metadata: object = None


def test_profile_stack_inputs_metadata_only_and_formats():
    # Single RAW subtype (nonexistent paths prove zero file I/O / pixel decode).
    arw_frames = [
        _MetaFrame(f"/nonexistent/secret_user/img_{i}.ARW", (4000, 6000, 3), np.dtype("uint16"))
        for i in range(5)
    ]
    prof = ft.profile_stack_inputs(frames=arw_frames)
    assert prof == {
        "image_width": 6000,
        "image_height": 4000,
        "layer_count": 5,
        "input_format": "raw",
        "raw_subtype": "arw",
        "bit_depth": "16bit",
    }

    # Mixed RAW subtypes -> raw_subtype="other"
    mixed_raw = [
        _MetaFrame("/no/a.cr3", (1000, 1500, 3), np.dtype("uint16")),
        _MetaFrame("/no/b.nef", (1000, 1500, 3), np.dtype("uint16")),
    ]
    assert ft.profile_stack_inputs(frames=mixed_raw)["raw_subtype"] == "other"

    # Unlisted camera RAW extension (.x3f) -> raw + other
    x3f = [_MetaFrame("/no/a.x3f", (100, 200, 3), np.dtype("uint16"))]
    p_x3f = ft.profile_stack_inputs(frames=x3f)
    assert p_x3f["input_format"] == "raw" and p_x3f["raw_subtype"] == "other"

    # Multi-page TIFF (page > 0 or repeated same .tif path)
    mp_tiff = [
        _MetaFrame("/no/zstack.tif", (512, 512, 3), np.dtype("uint16"), page=0),
        _MetaFrame("/no/zstack.tif", (512, 512, 3), np.dtype("uint16"), page=1),
    ]
    p_mp = ft.profile_stack_inputs(frames=mp_tiff)
    assert p_mp["input_format"] == "multipage_tiff" and p_mp["raw_subtype"] is None

    # Lossless, lossy, heif, video, mixed
    assert ft.profile_stack_inputs(paths=["/no/1.png", "/no/2.png"])["input_format"] == "standard_lossless"
    assert ft.profile_stack_inputs(paths=["/no/1.jpg", "/no/2.webp"])["input_format"] == "standard_lossy"
    assert ft.profile_stack_inputs(paths=["/no/1.heic", "/no/2.avif"])["input_format"] == "heif"
    assert ft.profile_stack_inputs(paths=["/no/clip.mp4"])["input_format"] == "video"
    assert ft.profile_stack_inputs(frames=arw_frames, is_video=True)["input_format"] == "video"
    assert ft.profile_stack_inputs(paths=["/no/1.png", "/no/2.jpg"])["input_format"] == "mixed"


def test_normalize_event_strict_bounds_and_pairing():
    # Width without height -> both omitted
    ev = ft.normalize_event(
        feature="fusion", outcome="success", image_width=1920, image_height=None,
        layer_count=999999, duration_ms=999999999, count=5000,
        input_format="standard_lossless", raw_subtype="arw", error_code="oom",
    )
    assert ev["image_width"] is None and ev["image_height"] is None
    assert ev["layer_count"] == 10000
    assert ev["duration_ms"] == 86400000
    assert ev["count"] == 1000
    assert ev["raw_subtype"] is None
    assert ev["error_code"] is None

    # Bool rejected for ints
    ev_bool = ft.normalize_event(
        feature="fusion", outcome="cancelled", image_width=True, image_height=False,
        layer_count=True, duration_ms=False, error_code="oom",
    )
    assert ev_bool["image_width"] is None and ev_bool["image_height"] is None
    assert ev_bool["layer_count"] is None
    assert ev_bool["duration_ms"] is None
    assert ev_bool["error_code"] is None

    # Failed without error_code defaults to "other"
    ev_fail = ft.normalize_event(feature="fusion", outcome="failed", error_code=None)
    assert ev_fail["error_code"] == "other"


def test_app_version_normalization():
    assert ft.normalize_app_version("v2.1.3") == "2.1.3"
    assert ft.normalize_app_version("2.1.3-beta.1") == "2.1.3-beta.1"
    bad = ft.normalize_app_version("not a valid version with spaces / paths")
    assert _BACKEND_VERSION_RE.fullmatch(bad)


# ---------------------------------------------------------------------------
# 3. Pre-Aggregation, Batching, Size Cap, Buffer Cap, Async Flush & Shutdown
# ---------------------------------------------------------------------------

def test_pre_aggregation_and_count_rollover():
    sent: list[dict] = []
    reporter = ft.FeatureTelemetry(
        sender=lambda p: sent.append(dict(p)) or True,
        enabled=True,
        flush_threshold=100,
        flush_interval=60.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    # Same normalized fields + same duration bucket (1-5s) -> collapse into one event
    reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b", duration_ms=1200)
    reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b", duration_ms=1800)
    # Different duration bucket (<1s) -> distinct key
    reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b", duration_ms=200)
    assert reporter.pending_count() == 2

    # Rollover past count=1000 creates a second chunk rather than losing counts
    reporter.record(feature="export", outcome="success", count=999)
    reporter.record(feature="export", outcome="success", count=5)
    assert reporter.flush_sync(timeout=2.0) is True
    assert len(sent) == 1
    assert_backend_contract(sent[0])
    events = sent[0]["events"]
    fusion_1_5s = next(e for e in events if e["feature"] == "fusion" and e["duration_ms"] == 1500)
    assert fusion_1_5s["count"] == 2
    export_counts = sorted(e["count"] for e in events if e["feature"] == "export")
    assert export_counts == [5, 999]


def test_buffer_hard_cap_bounds_memory():
    reporter = ft.FeatureTelemetry(
        sender=lambda p: True,
        enabled=True,
        flush_threshold=1000,
        max_buffer_keys=50,
        flush_interval=60.0,
        platform_provider=lambda: "linux",
    )
    for w in range(1, 200):
        reporter.record(feature="fusion", outcome="success", image_width=w, image_height=100)
    assert reporter.pending_count() <= 50


def test_build_batches_respects_50_event_and_32kib_limits():
    events = [
        ft.normalize_event(
            feature="fusion",
            outcome="success",
            source="gui",
            fusion_method="stackmffv4",
            align_method="homography_ecc",
            image_width=1000 + i,
            image_height=2000,
            layer_count=10 + i,
            input_format="raw",
            raw_subtype="arw",
            bit_depth="16bit",
            compute_backend="cuda",
            gpu_fallback=False,
            duration_ms=2500,
        )
        for i in range(125)
    ]
    batches = ft.build_batches(events, app_version="2.1.3", platform_name="windows")
    assert len(batches) == 3
    assert [len(b["events"]) for b in batches] == [50, 50, 25]
    for b in batches:
        assert_backend_contract(b)

    # Strict byte cap splitting when max_body_bytes is tight
    tight = ft.build_batches(
        events[:20], app_version="2.1.3", platform_name="windows", max_body_bytes=1200
    )
    assert len(tight) > 1
    assert sum(len(b["events"]) for b in tight) == 20
    for b in tight:
        raw = json.dumps(b, separators=(",", ":")).encode("utf-8")
        assert len(raw) <= 1200
        assert_backend_contract(b)


def test_shutdown_bounded_timeout_when_sender_hangs():
    gate = threading.Event()

    def hanging_sender(payload):
        gate.wait(timeout=10.0)
        return True

    reporter = ft.FeatureTelemetry(
        sender=hanging_sender,
        enabled=True,
        flush_threshold=100,
        flush_interval=60.0,
        platform_provider=lambda: "windows",
    )
    reporter.record(feature="fusion", outcome="success")
    t0 = time.monotonic()
    reporter.shutdown(timeout=0.15)
    elapsed = time.monotonic() - t0
    gate.set()
    assert elapsed < 0.8


def test_http_sender_headers_tls_and_silent_failures(monkeypatch):
    # Restore real _send for this test via module reload reference or direct call
    captured: list[tuple] = []

    class _FakeResponse:
        def __init__(self, status=200, body=b'{"ok":true,"accepted":1}'):
            self.status = status
            self._body = body

        def read(self, n=-1):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open_url(opener_fn, request, *, timeout):
        captured.append((request.full_url, dict(request.header_items()), request.data, timeout))
        return _FakeResponse(200, b'{"ok":true,"accepted":1}')

    monkeypatch.setattr(ft, "open_url", fake_open_url)
    monkeypatch.setenv("OPENFOCUS_ACCOUNT_BASE_URL", "https://staging.openfocus.top")

    # Need the original _send function (autouse fixture monkeypatched ft._send).
    import importlib
    orig_send = importlib.reload(ft)._send
    monkeypatch.setattr(ft, "open_url", fake_open_url)

    payload = ft.build_batches(
        [ft.normalize_event(feature="fusion", outcome="success", fusion_method="openfocus_b")],
        app_version="2.1.3",
        platform_name="windows",
    )[0]
    assert orig_send(payload) is True
    assert len(captured) == 1
    url, headers, body, timeout = captured[0]
    assert url == "https://staging.openfocus.top/v1/telemetry/events"
    assert headers.get("Content-type") == "application/json"
    assert headers.get("User-agent", "").startswith("OpenFocus/")
    assert "Authorization" not in headers
    assert_backend_contract(json.loads(body.decode("utf-8")))
    assert timeout == ft.TELEMETRY_HTTP_TIMEOUT_SECONDS

    # HTTP 400 / 429 (with Retry-After) / 500 / 503 (collector disabled) / network error all return False silently
    for err in (
        urllib.error.HTTPError(url, 400, "Bad Request", {}, None),
        urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "600"}, None),
        urllib.error.HTTPError(url, 500, "Server Error", {}, None),
        urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None),
        urllib.error.URLError("offline"),
        TimeoutError("timed out"),
    ):
        def failing_open_url(opener_fn, request, *, timeout, _err=err):
            raise _err

        monkeypatch.setattr(ft, "open_url", failing_open_url)
        assert orig_send(payload) is False


@pytest.mark.parametrize("status,headers", [
    (503, {}),
    (429, {"Retry-After": "600"}),
])
def test_silent_drop_and_no_retry_on_503_and_429(monkeypatch, status, headers):
    import importlib

    attempts = 0
    orig_send = importlib.reload(ft)._send

    def failing_open_url(opener_fn, request, *, timeout):
        nonlocal attempts
        attempts += 1
        raise urllib.error.HTTPError(
            request.full_url, status, "Unavailable", headers, None
        )

    monkeypatch.setattr(ft, "open_url", failing_open_url)

    reporter = ft.FeatureTelemetry(
        sender=lambda batch: orig_send(batch),
        enabled=True,
        flush_threshold=200,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    # Record 75 distinct events (> 1 batch of 50) to verify the first failure
    # halts the flush immediately with zero re-queuing and zero aggressive retries.
    for i in range(75):
        reporter.record(
            feature="fusion",
            outcome="success",
            fusion_method="openfocus_b",
            image_width=100 + i,
            image_height=200,
        )
    assert reporter.pending_count() == 75
    assert reporter.flush_sync(timeout=2.0) is True
    assert attempts == 1
    assert reporter.pending_count() == 0
    # A subsequent flush does not retry dropped batches.
    assert reporter.flush_sync(timeout=2.0) is True
    assert attempts == 1


# ---------------------------------------------------------------------------
# 4. Instrumentation Coverage Tests
# ---------------------------------------------------------------------------

def _capture_events(monkeypatch) -> list[dict]:
    recorded: list[dict] = []
    telemetry = ft.get_feature_telemetry()
    telemetry.reset(enabled=True)
    monkeypatch.setattr(
        ft, "_send", lambda payload, **kwargs: recorded.extend(payload["events"]) or True
    )
    return recorded


def _flush_recorded() -> None:
    ft.get_feature_telemetry().flush_sync(timeout=2.0)


def test_instrumentation_render_manager_fusion_align_roi_exposure_cancel_and_compare(qapp, monkeypatch):
    from controllers.render_manager import RenderManager

    recorded = _capture_events(monkeypatch)

    class _DummyWindow:
        def current_alignment_method(self):
            return "ecc"

    mgr = RenderManager(_DummyWindow())
    frames = [_MetaFrame("/no/a.arw", (1000, 1500, 3), np.dtype("uint16"))] * 3

    # Fusion success with ROI crop & GPU fallback
    mgr._record_render_telemetry(
        context={
            "algorithm": "stackmffv4",
            "alignment_method": "homography",
            "comparison_source": frames,
            "source_paths": tuple(f.path for f in frames),
            "preview": False,
            "roi": True,
            "roi_mode": "crop",
            "parameters": {"exposure_match": True},
            "started_at": time.monotonic() - 0.5,
        },
        outcome="success",
        device_name="CUDA + CPU",
        gpu_fallback=True,
        duration_ms=520,
    )
    # Draft preview must be skipped
    mgr._record_render_telemetry(
        context={"algorithm": "openfocus_b", "preview": True, "source": frames},
        outcome="success",
    )
    # Align-only cancelled -> feature="align", error_code=None
    mgr._record_render_telemetry(
        context={
            "algorithm": "none",
            "alignment_method": "ecc",
            "comparison_source": frames,
            "preview": False,
        },
        outcome="cancelled",
        error="CANCELLED: render cancelled",
    )
    # Compare all success
    mgr._compare_started_at = time.monotonic() - 1.0
    mgr._compare_profile = ft.profile_stack_inputs(frames=frames)
    mgr._compare_align_method = "both"
    mgr._record_compare_telemetry(outcome="success")

    _flush_recorded()
    by_feat = {e["feature"]: e for e in recorded}
    assert set(by_feat.keys()) == {"fusion", "roi", "exposure_match", "align", "compare_all"}
    assert by_feat["fusion"]["fusion_method"] == "stackmffv4"
    assert by_feat["fusion"]["align_method"] == "homography"
    assert by_feat["fusion"]["compute_backend"] == "cuda"
    assert by_feat["fusion"]["gpu_fallback"] is True
    assert by_feat["fusion"]["input_format"] == "raw"
    assert by_feat["fusion"]["raw_subtype"] == "arw"
    assert by_feat["align"]["outcome"] == "cancelled"
    assert by_feat["align"]["error_code"] is None
    assert by_feat["align"]["fusion_method"] is None
    assert by_feat["compare_all"]["align_method"] == "both"
    for b in ft.build_batches(recorded, app_version="2.1.3", platform_name="windows"):
        assert_backend_contract(b)


def test_instrumentation_batch_watch_and_export(qapp, monkeypatch):
    from controllers.batch_manager import BatchManager
    from controllers.export_manager import ExportManager
    from core.watch_folder import FolderMonitorEngine, StackCandidate, WatchFolderConfig, _WatchJob, _WatchRenderWorker

    recorded = _capture_events(monkeypatch)

    # Batch cancelled -> source="batch", error_code=None
    class _DummyStatusBar:
        def showMessage(self, *args, **kwargs):
            pass

    class _DummyWin:
        def statusBar(self):
            return _DummyStatusBar()

    bm = BatchManager(_DummyWin())
    bm._batch_started_at = time.monotonic() - 0.2
    bm._batch_fusion_method = "openfocus_b"
    bm._batch_align_method = "ecc"
    monkeypatch.setattr(bm, "_window_unavailable", lambda: False)
    monkeypatch.setattr(bm, "_show_message", lambda **kwargs: None)
    bm._handle_finished({"success": 0, "total": 2, "failed": [], "cancelled": True})

    # Watch folder success & cancelled
    engine = FolderMonitorEngine()
    engine._config = WatchFolderConfig(
        watch_dir="/no/watch", output_dir="/no/out",
        fusion_method="openfocus_a", alignment_method="homography",
    )
    cand = StackCandidate(
        stack_id="s1", name="stack1", source_dir="/no/watch",
        file_paths=("/no/watch/1.png", "/no/watch/2.png"),
        signature="sig1",
    )
    job = _WatchJob(cand, engine._config, engine._folder_pair)
    engine._retry_jobs_by_pair[job.folder_pair] = {}
    engine._ledger_key = (None, "")
    monkeypatch.setattr(engine, "_save_ledger", lambda _path: None)

    def cancel(*_args):
        raise InterruptedError

    for render in (lambda *_: "/no/out/stack1.png", cancel):
        worker = _WatchRenderWorker(job, render, parent=engine)
        engine._active_worker = worker
        worker.run()
        engine._record_worker_completion(worker)
        worker.deleteLater()
    engine._active_worker = None

    # ExportManager GIF success (verifying elapsed runtime, NOT per-frame delay) & video cancelled
    em = ExportManager(_DummyWin())
    monkeypatch.setattr("controllers.export_manager._window_unavailable", lambda w: False)
    monkeypatch.setattr("controllers.export_manager._show_saved_box_with_open_folder", lambda *a, **k: None)
    monkeypatch.setattr("controllers.export_manager.show_message_box", lambda *a, **k: None)
    em._gif_export_started_at = time.monotonic() - 3.5
    em.on_gif_saved(True, "/no/out.gif", 100)  # 100ms is GIF frame delay, NOT export elapsed time
    assert em._gif_export_started_at is None
    em._gif_export_started_at = time.monotonic() - 1.2
    em.on_gif_saved(False, "CANCELLED", 100)
    em._gif_export_started_at = time.monotonic() - 0.8
    em.on_gif_saved(False, "disk full", 100)
    em.on_video_saved(False, "CANCELLED", None)

    _flush_recorded()
    features = [(e["feature"], e["outcome"], e["source"], e["error_code"]) for e in recorded]
    assert ("batch", "cancelled", "batch", None) in features
    assert ("watch_folder", "success", "watch", None) in features
    assert ("watch_folder", "cancelled", "watch", None) in features
    assert ("export_gif", "success", "gui", None) in features
    assert ("export_gif", "cancelled", "gui", None) in features
    assert ("export_gif", "failed", "gui", "io_error") in features
    gif_success = next(e for e in recorded if e["feature"] == "export_gif" and e["outcome"] == "success")
    assert gif_success["duration_ms"] is not None and gif_success["duration_ms"] >= 3000
    gif_cancelled = next(
        e for e in recorded
        if e["feature"] == "export_gif" and e["outcome"] == "cancelled" and e["duration_ms"] is not None
    )
    assert gif_cancelled["duration_ms"] >= 1000
    gif_failed = next(e for e in recorded if e["feature"] == "export_gif" and e["outcome"] == "failed")
    assert gif_failed["duration_ms"] is not None and gif_failed["duration_ms"] >= 500
    for b in ft.build_batches(recorded, app_version="2.1.3", platform_name="windows"):
        assert_backend_contract(b)


def test_instrumentation_retouch_flat_field_depth_stitch_and_import(qapp, tmp_path, monkeypatch):
    import cv2
    from main import OpenFocus

    recorded = _capture_events(monkeypatch)

    # 1. Retouch apply via OpenFocus._apply_retouch_output
    class _DummyOutputMgr:
        def add_retouched_output(self, base_record, image):
            pass

    class _DummyStatus:
        def showMessage(self, *args, **kwargs):
            pass

    class _RetouchHost:
        output_manager = _DummyOutputMgr()
        def statusBar(self):
            return _DummyStatus()

    img = np.zeros((100, 120, 3), dtype=np.uint8)
    ok, err = OpenFocus._apply_retouch_output(_RetouchHost(), object(), img)
    assert ok is True and err == ""

    # 2. Flat field via OpenFocus.apply_flat_field_to_stack (prepared fast path)
    class _FFHost:
        raw_images = [img, img.copy()]
        base_images = None
        image_filenames = ["a.png", "b.png"]
        image_source_paths = ["/no/a.png", "/no/b.png"]
        image_source_exifs = [b"", b""]
        image_icc_profiles = [b"", b""]
        current_scale_factor = 1.0
        base_scale_factor = 1.0
        source_transforms = []
        source_revision = 0
        source_content_revision = 0
        def push_undo(self):
            pass
        def _refresh_after_stack_edit(self, *a, **k):
            pass

    # Exercise failure branch cleanly (ResourceLimitError)
    from core.resource_policy import ResourceLimitError
    monkeypatch.setattr("main.show_warning_box", lambda *a, **k: None)
    monkeypatch.setattr(
        "utils.frame_pixels.run_pixel_worker",
        lambda *a, **k: (_ for _ in ()).throw(ResourceLimitError("memory budget exceeded")),
    )
    assert OpenFocus.apply_flat_field_to_stack(_FFHost(), np.ones((100, 120), dtype=np.float32)) is False

    # 3. DepthMapDialog._worker_finished (cancelled + success) and _export_finished
    from dialogs.depthmap import DepthMapDialog

    class _StubLbl:
        def setText(self, _t):
            pass

    class _StubDepthDlg:
        _closing = False
        _cancelling = True
        _request = 1
        _worker_outcome = None
        _export_outcome = (True, {"files": ["/no/depth.png"]})
        status_lbl = _StubLbl()
        def _reconcile_controls(self):
            pass

    class _StubDepthWorker:
        _cancelled = True
        request = 1
        _images = [img, img]
        source_paths = ("/no/a.png", "/no/b.png")
        _method = "openfocus_b"
        alignment = "ecc"
        def deleteLater(self):
            pass

    dm_host = _StubDepthDlg()
    w_dm = _StubDepthWorker()
    dm_host._worker = w_dm
    DepthMapDialog._worker_finished(dm_host, w_dm)
    w_exp = _StubDepthWorker()
    dm_host._export_worker = w_exp
    DepthMapDialog._export_finished(dm_host, w_exp)

    # 4. MosaicDialog._run with telemetry_feature="stitch" (success)
    from dialogs.mosaic import MosaicDialog

    class _StubMosaicWorker:
        def __init__(self, op, parent):
            self._stop = threading.Event()
            self._op = op
            self._res_cb = []
            self._fin_cb = []
            self.progress = type("S", (), {"connect": lambda s, fn: None})()
            self.result = type("S", (), {"connect": lambda s, fn: self._res_cb.append(fn)})()
            self.error = type("S", (), {"connect": lambda s, fn: None})()
            self.cancelled = type("S", (), {"connect": lambda s, fn: None})()
            self.finished = type("S", (), {"connect": lambda s, fn: self._fin_cb.append(fn)})()
        def start(self):
            val = self._op(lambda: False, lambda a, b: None)
            for fn in self._res_cb:
                fn(val)
            for fn in self._fin_cb:
                fn()
        def deleteLater(self):
            pass

    monkeypatch.setattr("dialogs.mosaic._Worker", _StubMosaicWorker)
    monkeypatch.setattr("ui.progress.show_waiting", lambda *a, **k: None)

    class _StubMosaicDlg:
        worker = None
        frames = [type("F", (), {"image": img, "source_path": "/no/tile1.png"})()]
        status = _StubLbl()
        progress = object()
        _close_pending = False
        list = type("L", (), {"currentRow": lambda self: -1})()
        def _progress(self, *a):
            pass
        def _refresh_controls(self):
            pass
        def _select_row(self, *a, **k):
            pass

    MosaicDialog._run(_StubMosaicDlg(), lambda c, p: "ok", "stitching", lambda v: None, telemetry_feature="stitch")

    # 5. SourceManager import (via direct load of a tiny 2-frame folder)
    from controllers.source_manager import SourceManager
    src_dir = tmp_path / "import_stack"
    src_dir.mkdir()
    cv2.imwrite(str(src_dir / "a.png"), img)
    cv2.imwrite(str(src_dir / "b.png"), img)
    done_ev = threading.Event()

    class _ImportWin:
        image_loader = __import__("core.image_loader", fromlist=["ImageStackLoader"]).ImageStackLoader()
        raw_images = []
        base_images = []
        image_filenames = []
        image_source_paths = []
        image_source_exifs = []
        image_icc_profiles = []
        current_folder_path = ""
        current_scale_factor = 1.0
        base_scale_factor = 1.0
        source_revision = 0
        linear_dng_metadata = None
        defect_mask_path = ""
        thread_count = 1
        resource_preference = "balanced"
        def statusBar(self):
            return _DummyStatus()

    finish_ev = threading.Event()
    sm = SourceManager(_ImportWin())
    monkeypatch.setattr(sm, "_render_blocks_load", lambda: False)
    monkeypatch.setattr(sm, "_show_load_status", lambda: None)
    monkeypatch.setattr(sm, "_on_load_progress", lambda *a, **k: None)

    def _finish_load_worker_cleanup(w) -> None:
        if sm._load_worker is w:
            sm._load_worker = None
        w.deleteLater()
        finish_ev.set()

    monkeypatch.setattr(sm, "_finish_load_worker", _finish_load_worker_cleanup)
    # Trigger cancelled import cleanly
    worker = None
    try:
        sm._start_load_worker(
            filepaths=[str(src_dir / "missing_file.png")],
            on_error=lambda _msg: None,
            on_finished=lambda _err: done_ev.set(),
            non_interactive=True,
        )
        worker = sm._load_worker
        deadline = time.monotonic() + 5.0
        while not (done_ev.is_set() and finish_ev.is_set()) and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert done_ev.is_set()
        assert finish_ev.is_set()
    finally:
        if worker is not None:
            worker.wait(5000)
            if not finish_ev.is_set():
                worker.deleteLater()
        sm.deleteLater()
        qapp.processEvents()

    _flush_recorded()
    feats = {(e["feature"], e["outcome"]) for e in recorded}
    assert ("retouch", "success") in feats
    assert ("flat_field", "failed") in feats
    assert ("depth_map", "cancelled") in feats
    assert ("export_image", "success") in feats
    assert ("stitch", "success") in feats
    assert any(e["feature"] == "import" for e in recorded)
    for b in ft.build_batches(recorded, app_version="2.1.3", platform_name="windows"):
        assert_backend_contract(b)


def test_instrumentation_cli_single_and_flush(tmp_path, monkeypatch):
    import cv2
    from core import cli

    recorded = _capture_events(monkeypatch)
    src_dir = tmp_path / "stack"
    src_dir.mkdir()
    for i in range(2):
        img = np.full((64, 80, 3), 80 + i * 20, dtype=np.uint8)
        cv2.imwrite(str(src_dir / f"frame_{i}.png"), img)
    out_file = tmp_path / "fused.png"

    rc = cli.run_cli(["-i", str(src_dir), "-o", str(out_file), "-m", "openfocus_b", "-a", "none"])
    assert rc == 0
    assert out_file.is_file()
    # CLI flushes automatically on exit!
    assert any(
        e["feature"] == "fusion"
        and e["outcome"] == "success"
        and e["source"] == "cli"
        and e["fusion_method"] == "openfocus_b"
        and e["align_method"] == "none"
        and e["image_width"] == 80
        and e["image_height"] == 64
        and e["layer_count"] == 2
        and e["input_format"] == "standard_lossless"
        and e["bit_depth"] == "8bit"
        for e in recorded
    ), recorded
    for b in ft.build_batches(recorded, app_version="2.1.3", platform_name="windows"):
        assert_backend_contract(b)


def test_privacy_copy_updated_across_all_12_locales():
    from pathlib import Path
    from locales import trans

    trans._ensure_all_packs_loaded()
    langs = [code for code, _label in trans.available_languages()]
    assert len(langs) == 12
    for code in langs:
        pack = trans._translations[code]
        assert "usage_disclosure" in pack and len(pack["usage_disclosure"]) > 80

    site_copy_dir = Path("site/copy")
    json_files = sorted(site_copy_dir.glob("*.json"))
    assert len(json_files) == 12
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "180" in data["privacy"]["retention"], f"Missing 180-day retention in {path.name}"
        assert "90" in data["privacy"]["retention"], f"Missing 90-day retention in {path.name}"


# ---------------------------------------------------------------------------
# 5. Client QA Boundary Regression Tests (PR #540)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("remote", [False, True])
def test_consent_revocation_race_blocks_open_url_at_transport_boundary(monkeypatch, remote):
    """Cancel a batch paused before socket open, even if the remote gate reopens."""
    import importlib

    mod = importlib.reload(ft)
    entered_resolve = threading.Event()
    release_resolve = threading.Event()
    open_calls: list[str] = []

    def paused_resolve(base_url=None):
        entered_resolve.set()
        release_resolve.wait(timeout=5.0)
        return "https://account.openfocus.top"

    def spy_open_url(opener_fn, request, *, timeout):
        open_calls.append(request.full_url)
        raise AssertionError("open_url must not be called after consent revocation")

    monkeypatch.setattr(mod, "_resolve_base_url", paused_resolve)
    monkeypatch.setattr(mod, "open_url", spy_open_url)

    reporter = mod.FeatureTelemetry(
        enabled=True,
        flush_threshold=100,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b")
    thread = reporter.flush_async()
    assert thread is not None
    assert entered_resolve.wait(timeout=3.0), "flush worker did not enter _resolve_base_url"

    if remote:
        reporter.set_remote_telemetry_enabled(False)
        reporter.set_remote_telemetry_enabled(True)
    else:
        reporter.set_enabled(False)
    release_resolve.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert open_calls == []


def test_headless_ini_fallback_precedence_with_pyqt6_blocked(tmp_path):
    """Headless CLI without PyQt6 honors %APPDATA%/OpenFocus.ini fallback & app-level override."""
    import subprocess
    import sys

    probe = (
        "import importlib.abc, sys\n"
        "class _BlockQt(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in ('PyQt6', 'PySide6', 'PyQt5'):\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockQt())\n"
        "from utils import feature_telemetry as ft\n"
        "print('ENABLED=' + str(ft.FeatureTelemetry().is_enabled()))\n"
    )
    base_env = {
        k: v for k, v in __import__("os").environ.items()
        if k not in ("OPENFOCUS_DATA_DIR", "OPENFOCUS_DISABLE_TELEMETRY")
    }
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    home = tmp_path / "home"
    (home / ".config").mkdir(parents=True)
    base_env.update({
        "APPDATA": str(appdata),
        "XDG_CONFIG_HOME": str(xdg),
        "HOME": str(home),
        "USERPROFILE": str(home),
    })

    # 1. Org-level fallback INI sets usage/enabled=false (with unrelated @ByteArray line)
    if sys.platform == "win32":
        org_ini = appdata / "OpenFocus.ini"
        app_ini = appdata / "OpenFocus" / "OpenFocus.ini"
    elif sys.platform == "darwin":
        org_ini = home / ".config" / "OpenFocus.ini"
        app_ini = home / ".config" / "OpenFocus" / "OpenFocus.ini"
    else:
        org_ini = xdg / "OpenFocus.ini"
        app_ini = xdg / "OpenFocus" / "OpenFocus.ini"

    org_ini.write_text(
        "[ui]\nwindow_geometry=@ByteArray(\\x01\\xd9\\x00%bad)\n\n[usage]\nenabled=false\n",
        encoding="utf-8",
    )
    r1 = subprocess.run([sys.executable, "-c", probe], env=base_env, capture_output=True, text=True, timeout=30)
    assert r1.returncode == 0, r1.stderr
    assert "ENABLED=False" in r1.stdout

    # 2. App-level INI overrides org-level fallback (matching Qt QSettings precedence)
    app_ini.parent.mkdir(parents=True, exist_ok=True)
    app_ini.write_text("[usage]\nenabled=true\n", encoding="utf-8")
    r2 = subprocess.run([sys.executable, "-c", probe], env=base_env, capture_output=True, text=True, timeout=30)
    assert r2.returncode == 0, r2.stderr
    assert "ENABLED=True" in r2.stdout

    # 3. App-level false overrides org-level true
    org_ini.write_text("[usage]\nenabled=true\n", encoding="utf-8")
    app_ini.write_text("[usage]\nenabled=false\n", encoding="utf-8")
    r3 = subprocess.run([sys.executable, "-c", probe], env=base_env, capture_output=True, text=True, timeout=30)
    assert r3.returncode == 0, r3.stderr
    assert "ENABLED=False" in r3.stdout


def test_shutdown_timeout_prevents_second_batch_post_after_return():
    """When batch #1 blocks past shutdown(timeout), batch #2 must never start after shutdown returns."""
    batch1_started = threading.Event()
    release_batch1 = threading.Event()
    calls: list[int] = []

    def blocking_sender(batch):
        calls.append(len(batch["events"]))
        if len(calls) == 1:
            batch1_started.set()
            release_batch1.wait(timeout=5.0)
        return True

    reporter = ft.FeatureTelemetry(
        sender=blocking_sender,
        enabled=True,
        flush_threshold=500,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    # 75 distinct events -> 2 batches (50 + 25)
    for i in range(75):
        reporter.record(
            feature="fusion", outcome="success", image_width=100 + i, image_height=200
        )

    t0 = time.monotonic()
    reporter.shutdown(timeout=0.12)
    elapsed = time.monotonic() - t0
    assert batch1_started.is_set()
    assert elapsed < 0.8

    # Release batch #1 after shutdown() has already returned; batch #2 must NOT start!
    release_batch1.set()
    time.sleep(0.1)
    assert calls == [50]


def test_429_retry_after_and_503_cooldown_suppress_subsequent_flushes(monkeypatch):
    """HTTP 429 Retry-After (and 503) installs cooldown suppressing threshold/async/shutdown flushes."""
    import importlib

    mod = importlib.reload(ft)
    now = [1000.0]
    attempts = 0
    mode = ["429"]

    class _OkResp:
        status = 200
        headers: dict[str, str] = {}
        def read(self, n=-1):
            return b'{"ok":true,"accepted":1}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_open_url(opener_fn, request, *, timeout):
        nonlocal attempts
        attempts += 1
        if mode[0] == "429":
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", {"Retry-After": "600"}, None
            )
        if mode[0] == "503":
            raise urllib.error.HTTPError(
                request.full_url, 503, "Service Unavailable", {}, None
            )
        return _OkResp()

    monkeypatch.setattr(mod, "open_url", fake_open_url)

    reporter = mod.FeatureTelemetry(
        enabled=True,
        flush_threshold=3,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
        clock=lambda: now[0],
    )
    # 1. Trigger 429 with Retry-After: 600
    reporter.record(feature="fusion", outcome="success", image_width=100, image_height=100)
    assert reporter.flush_sync(timeout=2.0) is True
    assert attempts == 1

    # 2. Recording past threshold while inside 600s cooldown must NOT trigger a POST
    for i in range(5):
        reporter.record(feature="fusion", outcome="success", image_width=200 + i, image_height=100)
    assert reporter.flush_async() is None
    assert attempts == 1

    # 3. Advance clock past 600s -> flush resumes and triggers 503 (900s cooldown)
    now[0] += 601.0
    mode[0] = "503"
    assert reporter.flush_sync(timeout=2.0) is True
    assert attempts == 2

    # 4. Inside 900s 503 cooldown -> even shutdown() must NOT send
    reporter.record(feature="export", outcome="success")
    now[0] += 300.0
    reporter.shutdown(timeout=1.0)
    assert attempts == 2

    # 5. After resetting and advancing past cooldown, normal 200 succeeds
    reporter.reset(enabled=True)
    mode[0] = "200"
    reporter.record(feature="export", outcome="success")
    assert reporter.flush_sync(timeout=2.0) is True
    assert attempts == 3


@pytest.mark.parametrize("result", ["success", "revoked", "429", "503", "failure", "shutdown"])
def test_flush_completion_with_threshold_buffered(monkeypatch, _clean_telemetry_singleton, result):
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    attempts = []
    now = [1000.0]

    class OkResponse:
        status = 200
        headers: dict[str, str] = {}

        def read(self, n=-1):
            return b'{"ok":true}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open_url(opener_fn, request, *, timeout):
        attempts.append(len(json.loads(request.data)["events"]))
        if len(attempts) == 1:
            first_started.set()
            if not release_first.wait(5.0):
                raise TimeoutError("test did not release first flush")
            if result in ("429", "503"):
                raise urllib.error.HTTPError(
                    request.full_url, int(result), "Back off", {"Retry-After": "600"}, None,
                )
            if result == "failure":
                raise OSError("transport failed")
        else:
            second_started.set()
        return OkResponse()

    monkeypatch.setattr(ft, "open_url", fake_open_url)
    monkeypatch.setattr(ft, "_send", _clean_telemetry_singleton)
    reporter = ft.FeatureTelemetry(
        enabled=True, clock=lambda: now[0], platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    threshold = ft.TELEMETRY_FLUSH_THRESHOLD
    reporter.record(feature="export", outcome="success")
    first = reporter.flush_async()
    assert first is not None
    try:
        assert first_started.wait(5.0)
        for i in range(threshold):
            assert reporter.record(feature="fusion", outcome="success",
                                   image_width=100 + i, image_height=200)
        assert reporter.pending_count() == threshold

        if result == "revoked":
            reporter.set_enabled(False)
        elif result == "shutdown":
            reporter.shutdown(timeout=0.0)

        release_first.set()
        first.join(5.0)
        assert not first.is_alive()
        if result == "success":
            assert second_started.wait(5.0)
            assert reporter.flush_sync(timeout=5.0)
            assert attempts == [1, threshold]
            assert reporter.pending_count() == 0
        else:
            assert attempts == [1]
            assert reporter.pending_count() == (0 if result in ("revoked", "shutdown") else threshold)
            if result in ("429", "503"):
                assert reporter.flush_async() is None
                assert attempts == [1]
                now[0] += 901.0
                assert reporter.flush_sync(timeout=5.0)
                assert attempts == [1, threshold]
    finally:
        reporter.set_enabled(False)
        release_first.set()
        first.join(5.0)


def test_env_disable_telemetry_blocks_in_process_and_cli_subprocess(tmp_path, monkeypatch):
    """OPENFOCUS_DISABLE_TELEMETRY=1 hard-disables telemetry in-process and in spawned CLI."""
    import cv2
    import http.server
    import subprocess
    import sys

    # In-process check
    monkeypatch.setenv("OPENFOCUS_DISABLE_TELEMETRY", "1")
    reporter = ft.FeatureTelemetry(enabled=True, sender=lambda p: (_ for _ in ()).throw(AssertionError("sent")))
    assert reporter.is_enabled() is False
    assert reporter.record(feature="fusion", outcome="success") is False
    assert reporter.flush_async() is None

    # Spawned CLI subprocess against a local loopback server -> must make 0 HTTP requests
    hits: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true,"accepted":1}')
        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        src_dir = tmp_path / "cli_stack"
        src_dir.mkdir()
        for i in range(2):
            cv2.imwrite(str(src_dir / f"f{i}.png"), np.full((32, 32, 3), 100 + i * 20, dtype=np.uint8))
        out_path = tmp_path / "out.png"
        env = __import__("os").environ.copy()
        env["OPENFOCUS_DISABLE_TELEMETRY"] = "1"
        env["OPENFOCUS_ACCOUNT_BASE_URL"] = f"http://127.0.0.1:{port}"
        env["OPENFOCUS_DATA_DIR"] = str(tmp_path / "data")
        proc = subprocess.run(
            [sys.executable, "main.py", "-i", str(src_dir), "-o", str(out_path), "-m", "openfocus_b", "-a", "none"],
            env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert out_path.is_file()
        assert hits == []
    finally:
        server.shutdown()
        server.server_close()


def test_disabled_fast_path_skips_profile_stack_inputs(qapp, monkeypatch):
    """When telemetry is disabled, controllers never call profile_stack_inputs or scan frames."""
    from controllers.render_manager import RenderManager

    ft.get_feature_telemetry().reset(enabled=False)

    def forbidden_profile(*args, **kwargs):
        raise AssertionError("profile_stack_inputs must not be called when telemetry is disabled")

    monkeypatch.setattr(ft, "profile_stack_inputs", forbidden_profile)

    class _DummyWindow:
        def current_alignment_method(self):
            return "ecc"

    mgr = RenderManager(_DummyWindow())
    huge_frames = [_MetaFrame(f"/no/frame_{i}.arw", (4000, 6000, 3), np.dtype("uint16")) for i in range(1000)]
    mgr._record_render_telemetry(
        context={
            "algorithm": "openfocus_b",
            "alignment_method": "ecc",
            "comparison_source": huge_frames,
            "preview": False,
        },
        outcome="success",
        device_name="CPU",
        duration_ms=100,
    )


def test_headless_ini_macos_xdg_and_explicit_profile_isolation(tmp_path, monkeypatch):
    """macOS honors XDG_CONFIG_HOME, and explicit/portable profiles never fall through to user profile."""
    # 1. macOS XDG_CONFIG_HOME opt-out
    xdg_dir = tmp_path / "mac_xdg"
    (xdg_dir / "OpenFocus").mkdir(parents=True)
    (xdg_dir / "OpenFocus" / "OpenFocus.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
    monkeypatch.delenv("OPENFOCUS_DATA_DIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    monkeypatch.setattr(ft.sys, "platform", "darwin")
    from utils import app_paths
    monkeypatch.setattr(app_paths, "is_portable_mode", lambda: False)
    assert ft._read_enabled_from_ini_candidates() is False

    # 2. Explicit OPENFOCUS_DATA_DIR with absent key must NOT inherit unrelated APPDATA/XDG opt-out
    explicit_dir = tmp_path / "isolated_profile"
    explicit_dir.mkdir()
    appdata_dir = tmp_path / "unrelated_appdata"
    appdata_dir.mkdir()
    (appdata_dir / "OpenFocus.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
    monkeypatch.setenv("APPDATA", str(appdata_dir))
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(explicit_dir))
    monkeypatch.setattr(ft.sys, "platform", "win32")
    # Absent in explicit profile -> stays default True (does NOT leak unrelated APPDATA opt-out)
    assert ft._read_enabled_from_ini_candidates() is True
    # Setting opt-out inside the explicit profile disables it cleanly
    (explicit_dir / "settings.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
    assert ft._read_enabled_from_ini_candidates() is False


def test_cross_process_headless_opt_out_refreshed_before_flush(tmp_path, monkeypatch):
    """If another process writes usage/enabled=false to INI before flush, headless reporter drops & sends 0."""
    profile_dir = tmp_path / "shared_profile"
    profile_dir.mkdir()
    ini_path = profile_dir / "settings.ini"
    ini_path.write_text("[usage]\nenabled=true\n", encoding="utf-8")
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(profile_dir))

    sent: list[dict] = []
    # Headless reporter (enabled=None -> disk-backed, not explicitly bound to in-process Qt UsageAnalytics)
    reporter = ft.FeatureTelemetry(
        sender=lambda p: sent.append(dict(p)) or True,
        enabled=None,
        flush_threshold=50,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    assert reporter.is_enabled() is True
    assert reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b") is True
    assert reporter.pending_count() == 1

    # Simulate another Qt process writing usage/enabled=false to the shared INI
    ini_path.write_text("[usage]\nenabled=false\n", encoding="utf-8")

    # Flushing must re-read disk INI, wipe buffer immediately, and send 0 requests!
    assert reporter.flush_sync(timeout=2.0) is True
    assert sent == []
    assert reporter.pending_count() == 0
    assert reporter.is_enabled() is False


def test_cli_instrumentation_grouped_cpu_batch_cancel_and_video_exts(tmp_path, monkeypatch):
    """Verify CLI grouped CPU backend, batch Ctrl+C cancel, fusion_details.cpu_fallback, and wmv/flv."""
    import cv2
    from core import cli
    from core.video_import import is_video_file

    # 1. Video helper covers .wmv and .flv
    assert is_video_file("clip.wmv") is True
    assert is_video_file("clip.flv") is True

    # 2. Grouped CPU fusion populates compute_backend="cpu"
    recorded = _capture_events(monkeypatch)
    src_dir = tmp_path / "grouped_stack"
    src_dir.mkdir()
    for i in range(4):
        cv2.imwrite(str(src_dir / f"f{i}.png"), np.full((32, 40, 3), 60 + i * 25, dtype=np.uint8))
    out_file = tmp_path / "grouped_out.png"
    rc = cli.run_cli([
        "-i", str(src_dir), "-o", str(out_file),
        "-m", "openfocus_b", "-a", "none", "--cpu",
        "--group-size", "3", "--group-overlap", "1",
    ])
    assert rc == 0
    assert any(
        e["feature"] == "fusion"
        and e["outcome"] == "success"
        and e["source"] == "cli"
        and e["compute_backend"] == "cpu"
        for e in recorded
    ), recorded

    # 3. Batch Ctrl+C records feature="batch", outcome="cancelled", source="cli"
    recorded.clear()
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    b_dir = tmp_path / "batch_in"
    b_sub = b_dir / "s1"
    b_sub.mkdir(parents=True)
    for i in range(2):
        cv2.imwrite(str(b_sub / f"f{i}.png"), np.full((24, 24, 3), 90 + i * 20, dtype=np.uint8))
    out_dir = tmp_path / "batch_out"
    out_dir.mkdir()
    with pytest.raises(KeyboardInterrupt):
        cli._run_cli_parsed(cli.build_parser().parse_args([
            "-i", str(b_sub), "--output-dir", str(out_dir), "-m", "openfocus_b", "-a", "none",
        ]))
    _flush_recorded()
    assert any(
        e["feature"] == "batch"
        and e["outcome"] == "cancelled"
        and e["source"] == "cli"
        and e["error_code"] is None
        for e in recorded
    ), recorded


def test_flat_field_undo_failure_emits_failed_not_success(qapp, monkeypatch):
    """If push_undo raises during apply_flat_field_to_stack, no flat_field/success is emitted."""
    from main import OpenFocus

    recorded = _capture_events(monkeypatch)
    img = np.zeros((32, 32, 3), dtype=np.uint8)

    class _UndoFailHost:
        raw_images = [img, img.copy()]
        base_images = None
        image_filenames = ["a.png", "b.png"]
        image_source_paths = ["/no/a.png", "/no/b.png"]
        image_source_exifs = [b"", b""]
        image_icc_profiles = [b"", b""]
        current_scale_factor = 1.0
        base_scale_factor = 1.0

        def push_undo(self):
            raise OSError("disk full saving undo snapshot")

    host = _UndoFailHost()
    with pytest.raises(OSError, match="disk full"):
        OpenFocus.apply_flat_field_to_stack(
            host,
            np.ones((32, 32), dtype=np.float32),
            prepared=([img.copy(), img.copy()], None),
        )
    _flush_recorded()
    assert not any(e["feature"] == "flat_field" and e["outcome"] == "success" for e in recorded)
    assert any(
        e["feature"] == "flat_field"
        and e["outcome"] == "failed"
        and e["error_code"] == "io_error"
        for e in recorded
    ), recorded


def test_consent_revocation_during_tls_setup_blocks_socket_open(monkeypatch):
    """Pausing utils.tls.create_ssl_context, revoking consent, then releasing must open 0 sockets."""
    import importlib
    from utils import tls as tls_mod

    mod = importlib.reload(ft)
    entered_tls = threading.Event()
    release_tls = threading.Event()
    urlopen_calls: list[str] = []
    real_create_ctx = tls_mod.create_ssl_context

    def paused_create_ssl_context():
        entered_tls.set()
        release_tls.wait(timeout=5.0)
        return real_create_ctx()

    def spy_urlopen(req, *args, **kwargs):
        urlopen_calls.append(getattr(req, "full_url", str(req)))
        raise AssertionError("urlopen must not be called after consent revocation during TLS setup")

    monkeypatch.setattr(tls_mod, "create_ssl_context", paused_create_ssl_context)
    monkeypatch.setattr(mod.urllib.request, "urlopen", spy_urlopen)
    monkeypatch.setattr(mod.urllib.request, "getproxies", lambda: {})

    reporter = mod.FeatureTelemetry(
        enabled=True,
        flush_threshold=100,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b")
    thread = reporter.flush_async()
    assert thread is not None
    assert entered_tls.wait(timeout=3.0), "flush worker did not enter create_ssl_context"

    reporter.set_enabled(False)
    release_tls.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert urlopen_calls == []


def test_shutdown_invalidates_registered_but_unstarted_flush_thread(monkeypatch):
    """If flush_async registers a thread whose start() is delayed until after shutdown(), 0 POSTs occur."""
    sent: list[dict] = []
    started_threads: list[threading.Thread] = []
    real_thread_cls = threading.Thread

    class _DeferredStartThread(real_thread_cls):
        def start(self):
            started_threads.append(self)

        def real_start(self):
            super().start()

    monkeypatch.setattr(ft.threading, "Thread", _DeferredStartThread)

    reporter = ft.FeatureTelemetry(
        sender=lambda p: sent.append(dict(p)) or True,
        enabled=True,
        flush_threshold=100,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    reporter.record(feature="fusion", outcome="success", fusion_method="openfocus_b")
    t = reporter.flush_async()
    assert t is not None
    assert len(started_threads) == 1
    assert not t.is_alive()
    assert reporter.pending_count() == 0

    # Shutdown runs while buffer is empty and flush thread has not yet started
    reporter.shutdown(timeout=0.5)

    # Now allow the previously registered thread to actually start -> must send 0 POSTs
    started_threads[0].real_start()
    started_threads[0].join(timeout=3.0)
    assert not started_threads[0].is_alive()
    assert sent == []


def test_headless_system_scope_ini_fallback_and_precedence(tmp_path, monkeypatch):
    """Headless reader honors PROGRAMDATA (Windows) and XDG_CONFIG_DIRS (Linux/macOS) with user override."""
    from utils import app_paths

    monkeypatch.delenv("OPENFOCUS_DATA_DIR", raising=False)
    monkeypatch.setattr(app_paths, "is_portable_mode", lambda: False)

    # 1. Windows PROGRAMDATA system-scope fallback + APPDATA user override
    appdata = tmp_path / "win_appdata"
    appdata.mkdir()
    progdata = tmp_path / "win_progdata"
    (progdata / "OpenFocus").mkdir(parents=True)
    (progdata / "OpenFocus" / "OpenFocus.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("PROGRAMDATA", str(progdata))
    monkeypatch.setattr(ft.sys, "platform", "win32")
    assert ft._read_enabled_from_ini_candidates() is False

    # User-scope app INI overrides system-scope
    (appdata / "OpenFocus").mkdir(parents=True)
    (appdata / "OpenFocus" / "OpenFocus.ini").write_text("[usage]\nenabled=true\n", encoding="utf-8")
    assert ft._read_enabled_from_ini_candidates() is True

    # 2. Linux XDG_CONFIG_DIRS system-scope fallback + XDG_CONFIG_HOME user override
    xdg_home = tmp_path / "lin_xdg_home"
    xdg_home.mkdir()
    xdg_sys = tmp_path / "lin_xdg_sys"
    (xdg_sys / "OpenFocus").mkdir(parents=True)
    (xdg_sys / "OpenFocus" / "OpenFocus.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_home))
    monkeypatch.setenv("XDG_CONFIG_DIRS", str(xdg_sys))
    monkeypatch.setattr(ft.sys, "platform", "linux")
    assert ft._read_enabled_from_ini_candidates() is False

    (xdg_home / "OpenFocus.ini").write_text("[usage]\nenabled=true\n", encoding="utf-8")
    assert ft._read_enabled_from_ini_candidates() is True

    # 3. Explicit OPENFOCUS_DATA_DIR stays isolated from system-scope PROGRAMDATA
    isolated = tmp_path / "isolated_dir"
    isolated.mkdir()
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(isolated))
    monkeypatch.setattr(ft.sys, "platform", "win32")
    assert ft._read_enabled_from_ini_candidates() is True


def test_default_flush_cadence_and_has_pending(monkeypatch):
    timers = []

    class Timer:
        def __init__(self, interval, callback):
            self.interval = interval
            self.callback = callback
            self.cancelled = False
            timers.append(self)

        def start(self):
            pass

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(ft.threading, "Timer", Timer)
    reporter = ft.FeatureTelemetry()
    reporter.set_enabled(True)
    flushes = []
    monkeypatch.setattr(reporter, "flush_async", lambda: flushes.append(reporter.pending_count()))

    assert ft.TELEMETRY_FLUSH_THRESHOLD == 8
    assert ft.TELEMETRY_FLUSH_INTERVAL_SECONDS == 60.0
    assert not reporter.has_pending()
    for feature in sorted(ft.ALLOWED_FEATURES)[:7]:
        assert reporter.record(feature=feature, outcome="success")
    assert reporter.has_pending()
    assert len(timers) == 1
    assert timers[0].interval == 60.0
    assert flushes == []
    timers[0].callback()
    assert flushes == [7]
    assert reporter.record(feature="wipe_compare", outcome="success")
    assert flushes == [7, 8]
    monkeypatch.setenv(ft.DISABLE_ENV_VAR, "1")
    assert not reporter.has_pending()
    reporter.set_enabled(False)
    assert not reporter.has_pending()


def test_gui_flush_timer_lifecycle(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _new_main_window

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    timer = window._feature_telemetry_timer
    telemetry = ft.get_feature_telemetry()
    flushes = []
    monkeypatch.setattr(telemetry, "flush_async", lambda: flushes.append(True))
    try:
        assert timer.parent() is window and timer.isActive()
        assert timer.interval() == 60_000

        telemetry.set_enabled(False)
        with monkeypatch.context() as opt_out:
            def unexpected():
                pytest.fail("Disabled timer must skip the telemetry buffer")

            opt_out.setattr(telemetry, "has_pending", unexpected)
            timer.timeout.emit()
        assert flushes == []

        telemetry.set_enabled(True)
        timer.timeout.emit()
        assert flushes == []
        assert telemetry.record(feature="wipe_compare", outcome="success")
        timer.timeout.emit()
        assert flushes == [True]

        telemetry.set_enabled(False)
        shutdown = window.usage_analytics.shutdown

        def check_shutdown():
            assert not timer.isActive()
            shutdown()

        monkeypatch.setattr(window.usage_analytics, "shutdown", check_shutdown)
        window._force_quit = True
        assert window.close()
    finally:
        window._force_quit = True
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_cli_export_telemetry_reports_once_per_write(tmp_path, monkeypatch):
    from core.cli import _save
    from utils import image_utils

    recorded = _capture_events(monkeypatch)
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    _save(str(tmp_path / "saved.png"), img)
    with pytest.raises(KeyboardInterrupt):
        _save(str(tmp_path / "cancelled.png"), img, should_cancel=lambda: True)
    monkeypatch.setattr(image_utils, "imwrite_auto", lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError):
        _save(str(tmp_path / "private-name.png"), img)
    _flush_recorded()

    assert {(event["feature"], event["source"], event["outcome"], event["count"]) for event in recorded} == {
        ("export_image", "cli", outcome, 1) for outcome in ("success", "cancelled", "failed")
    }
    assert "private-name" not in json.dumps(recorded)


def test_control_action_telemetry_skips_polling_and_unauthorized_requests(monkeypatch):
    from types import SimpleNamespace
    from core.control.server import ControlServer

    recorded = _capture_events(monkeypatch)
    host = SimpleNamespace(
        window=SimpleNamespace(),
        _cmd_project_save=lambda args: {"saved": True},
        _cmd_ping=lambda args: {},
    )
    for command, token in (("ping", "valid"), ("project.save", "ignored"), ("project.save", "valid")):
        ControlServer.handle_line(host, json.dumps({
            "id": "private-id", "cmd": command, "token": token, "args": {"path": "private-path"},
        }), token="valid")
    _flush_recorded()

    assert [(event["feature"], event["source"], event["outcome"], event["count"]) for event in recorded] == [
        ("other", "control", "success", 1),
    ]
    assert "private-" not in json.dumps(recorded)


@pytest.mark.parametrize(("status", "outcome"), [("error", "failed"), ("cancelled", "cancelled")])
def test_queued_render_records_terminal_outcome_once(qapp, monkeypatch, status, outcome):
    from core.render_queue import RenderQueueItem, RenderQueueManager

    recorded = _capture_events(monkeypatch)
    queue = RenderQueueManager(runner=lambda _item: status)
    item = RenderQueueItem(method="openfocus_b", align_method="none")
    queue.enqueue(item)
    queue.notify_job_cancelled(item.job_id)
    queue.notify_job_failed(item.job_id, "private path")
    _flush_recorded()

    assert [(event["feature"], event["outcome"], event["count"]) for event in recorded] == [
        ("render_queue", outcome, 1),
    ]


def test_project_open_waits_for_installed_state_and_save_omits_path(qapp, monkeypatch):
    from types import SimpleNamespace
    from main import OpenFocus
    from utils import project_file

    recorded = _capture_events(monkeypatch)
    callbacks = {}
    host = SimpleNamespace(
        project_path="private.ofproj",
        _clear_project_dirty=lambda: None,
        add_recent_project=lambda _path: None,
        _show_status_message=lambda *args: None,
    )
    monkeypatch.setattr(project_file, "validate_project_for_open", lambda *_args: (True, None, {}))
    monkeypatch.setattr(project_file, "apply_project", lambda *args, **kwargs: callbacks.update(kwargs))
    monkeypatch.setattr(project_file, "save_project", lambda *_args: (True, None))

    OpenFocus._load_project_path(host, host.project_path)
    assert not ft.get_feature_telemetry().has_pending()
    callbacks["on_loaded"]()
    callbacks["on_finished"](None)
    OpenFocus.save_project_dialog(host)
    _flush_recorded()

    assert {(event["feature"], event["outcome"], event["count"]) for event in recorded} == {
        ("project_open", "success", 1), ("project_save", "success", 1),
    }
    assert "private.ofproj" not in json.dumps(recorded)


def test_flush_sync_waits_for_chained_full_threshold_batch():
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    second_done = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        if len(attempts) == 1:
            first_started.set()
            assert release_first.wait(5.0)
            return True
        second_started.set()
        time.sleep(0.15)
        second_done.set()
        return True

    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=8,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    try:
        for i in range(8):
            assert reporter.record(
                feature="fusion", outcome="success", image_width=100 + i, image_height=200
            )
        assert first_started.wait(5.0)
        for i in range(11):
            assert reporter.record(
                feature="depth_map", outcome="success", image_width=300 + i, image_height=200
            )
        assert reporter.pending_count() == 11

        threading.Timer(0.03, release_first.set).start()
        assert reporter.flush_sync(timeout=2.0) is True
        assert second_started.is_set()
        assert second_done.is_set()
        assert attempts == [8, 11]
        assert reporter.pending_count() == 0
    finally:
        release_first.set()
        reporter.shutdown(timeout=2.0)


def test_flush_sync_flushes_subthreshold_events_buffered_during_inflight_flush():
    first_started = threading.Event()
    release_first = threading.Event()
    second_done = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        if len(attempts) == 1:
            first_started.set()
            assert release_first.wait(5.0)
            return True
        time.sleep(0.08)
        second_done.set()
        return True

    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=8,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    try:
        for i in range(8):
            assert reporter.record(
                feature="fusion", outcome="success", image_width=100 + i, image_height=100
            )
        assert first_started.wait(5.0)
        for i in range(3):
            assert reporter.record(
                feature="export_image", outcome="success", image_width=200 + i, image_height=100
            )
        assert reporter.pending_count() == 3

        threading.Timer(0.03, release_first.set).start()
        assert reporter.flush_sync(timeout=2.0) is True
        assert second_done.is_set()
        assert attempts == [8, 3]
        assert reporter.pending_count() == 0
    finally:
        release_first.set()
        reporter.shutdown(timeout=2.0)


def test_flush_sync_waits_for_inflight_exact_threshold_flush_when_buffer_empty():
    batch_done = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        time.sleep(0.12)
        batch_done.set()
        return True

    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=8,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    try:
        for i in range(8):
            assert reporter.record(
                feature="fusion", outcome="success", image_width=100 + i, image_height=120
            )
        assert reporter.pending_count() == 0
        assert not batch_done.is_set()
        assert reporter.flush_sync(timeout=2.0) is True
        assert batch_done.is_set()
        assert attempts == [8]
    finally:
        reporter.shutdown(timeout=2.0)


def test_flush_sync_shares_single_deadline_across_chained_batches():
    release_second = threading.Event()
    second_started = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        if len(attempts) == 1:
            time.sleep(0.08)
            return True
        second_started.set()
        release_second.wait(5.0)
        return True

    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=8,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    try:
        for i in range(8):
            assert reporter.record(
                feature="fusion", outcome="success", image_width=100 + i, image_height=140
            )
        for i in range(8):
            assert reporter.record(
                feature="align", outcome="success", image_width=200 + i, image_height=140
            )
        t0 = time.monotonic()
        ok = reporter.flush_sync(timeout=0.2)
        elapsed = time.monotonic() - t0
        assert ok is False
        assert second_started.wait(1.0)
        assert elapsed < 0.8
    finally:
        release_second.set()
        reporter.shutdown(timeout=2.0)


def test_cli_exit_waits_for_chained_followup_batch(tmp_path, monkeypatch):
    import cv2
    from core import cli

    first_started = threading.Event()
    release_first = threading.Event()
    second_done = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        if len(attempts) == 1:
            first_started.set()
            assert release_first.wait(5.0)
            return True
        time.sleep(0.15)
        second_done.set()
        return True

    telemetry = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=2,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    monkeypatch.delenv(ft.DISABLE_ENV_VAR, raising=False)
    monkeypatch.setattr(ft, "_SINGLETON", telemetry)

    configs = {}
    inputs = []
    for idx, (method, align) in enumerate((("dct", "none"), ("gfgfgf", "ecc"))):
        folder = tmp_path / f"stack_{idx}"
        folder.mkdir()
        for frame in range(2):
            img = np.full((32, 32, 3), 80 + frame * 30, dtype=np.uint8)
            cv2.imwrite(str(folder / f"{frame}.png"), img)
        inputs.append(str(folder))
        configs[folder.name] = {"method": method, "align": align}
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(configs), encoding="utf-8")
    out_dir = tmp_path / "out"

    release_timer = None
    try:
        def _release_when_followup_buffered() -> None:
            if first_started.wait(10.0):
                deadline = time.monotonic() + 10.0
                while telemetry.pending_count() < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
                release_first.set()

        release_timer = threading.Thread(target=_release_when_followup_buffered, daemon=True)
        release_timer.start()
        rc = cli.run_cli([
            "-i", *inputs, "--output-dir", str(out_dir),
            "--config", str(config_path), "--experimental", "--depth-map",
            "--cpu", "-t", "1",
        ])
        assert rc == 0
        assert second_done.is_set()
        assert len(attempts) >= 2
        assert sum(attempts) >= 4
        assert telemetry.pending_count() == 0
    finally:
        release_first.set()
        if release_timer is not None:
            release_timer.join(timeout=2.0)
        telemetry.shutdown(timeout=2.0)


def test_flush_sync_waits_for_registered_but_unstarted_successor_within_deadline(monkeypatch):
    first_started = threading.Event()
    release_first = threading.Event()
    successor_registered = threading.Event()
    release_successor = threading.Event()
    second_done = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        if len(attempts) == 1:
            first_started.set()
            assert release_first.wait(5.0)
            return True
        time.sleep(0.05)
        second_done.set()
        return True

    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=ft.TELEMETRY_FLUSH_THRESHOLD,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    orig_start = threading.Thread.start
    successor_timer: threading.Timer | None = None
    first: threading.Thread | None = None
    try:
        assert reporter.record(feature="export_image", outcome="success", source="cli")
        first = reporter.flush_async()
        assert first is not None
        assert first_started.wait(5.0)

        def delayed_start(thread_self):
            if thread_self.name == "feature-telemetry-flush" and threading.current_thread() is first:
                successor_registered.set()
                assert release_successor.wait(5.0)
            return orig_start(thread_self)

        monkeypatch.setattr(threading.Thread, "start", delayed_start)
        for i in range(ft.TELEMETRY_FLUSH_THRESHOLD):
            assert reporter.record(
                feature="depth_map", outcome="success", source="cli", layer_count=i + 1
            )
        release_first.set()
        assert successor_registered.wait(5.0)
        assert reporter.pending_count() == 0

        successor_timer = threading.Timer(0.15, release_successor.set)
        successor_timer.start()
        assert reporter.flush_sync(timeout=1.0) is True
        assert second_done.is_set()
        assert attempts == [1, ft.TELEMETRY_FLUSH_THRESHOLD]
        assert reporter.pending_count() == 0
    finally:
        release_first.set()
        release_successor.set()
        if successor_timer is not None:
            successor_timer.cancel()
            successor_timer.join(timeout=2.0)
        if first is not None:
            first.join(timeout=2.0)
        reporter.shutdown(timeout=2.0)


def test_flush_sync_times_out_when_registered_thread_start_exceeds_deadline(monkeypatch):
    registered = threading.Event()
    release_start = threading.Event()
    sent: list[int] = []
    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=lambda batch: sent.append(len(batch["events"])) or True,
        flush_threshold=100,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    orig_start = threading.Thread.start

    def blocked_start(thread_self):
        if thread_self.name == "feature-telemetry-flush":
            registered.set()
            assert release_start.wait(5.0)
        return orig_start(thread_self)

    monkeypatch.setattr(threading.Thread, "start", blocked_start)
    starter: threading.Thread | None = None
    try:
        assert reporter.record(feature="fusion", outcome="success", source="cli")
        starter = threading.Thread(target=reporter.flush_async, daemon=True)
        starter.start()
        assert registered.wait(5.0)
        t0 = time.monotonic()
        ok = reporter.flush_sync(timeout=0.15)
        elapsed = time.monotonic() - t0
        assert ok is False
        assert elapsed < 0.6
    finally:
        release_start.set()
        if starter is not None:
            starter.join(timeout=2.0)
        reporter.shutdown(timeout=2.0)


def test_consent_revocation_wakes_flush_sync_and_cancels_unstarted_thread(monkeypatch):
    registered = threading.Event()
    release_start = threading.Event()
    unstarted_ref: list[threading.Thread] = []
    sent: list[dict] = []
    orig_start = threading.Thread.start

    def gated_start(thread_self):
        if thread_self.name == "feature-telemetry-flush":
            unstarted_ref.append(thread_self)
            registered.set()
            assert release_start.wait(5.0)
        return orig_start(thread_self)

    monkeypatch.setattr(threading.Thread, "start", gated_start)
    reporter = ft.FeatureTelemetry(
        enabled=True,
        sender=lambda batch: sent.append(dict(batch)) or True,
        flush_threshold=100,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    starter: threading.Thread | None = None
    sync_results: list[bool] = []
    sync_thread: threading.Thread | None = None
    try:
        assert reporter.record(feature="fusion", outcome="success", source="cli")
        starter = threading.Thread(target=reporter.flush_async, daemon=True)
        starter.start()
        assert registered.wait(5.0)

        sync_thread = threading.Thread(
            target=lambda: sync_results.append(reporter.flush_sync(timeout=2.0)),
            daemon=True,
        )
        t0 = time.monotonic()
        sync_thread.start()
        time.sleep(0.03)
        reporter.set_enabled(False)
        sync_thread.join(timeout=0.8)
        elapsed = time.monotonic() - t0
        assert not sync_thread.is_alive()
        assert sync_results == [True]
        assert elapsed < 0.8

        release_start.set()
        starter.join(timeout=2.0)
        for thr in unstarted_ref:
            thr.join(timeout=2.0)
        assert sent == []
    finally:
        release_start.set()
        if starter is not None:
            starter.join(timeout=2.0)
        if sync_thread is not None:
            sync_thread.join(timeout=2.0)
        for thr in unstarted_ref:
            thr.join(timeout=2.0)
        reporter.shutdown(timeout=2.0)


def test_cli_exit_waits_for_delayed_successor_start(tmp_path, monkeypatch):
    import cv2
    from core import cli

    first_started = threading.Event()
    release_first = threading.Event()
    successor_delayed = threading.Event()
    second_done = threading.Event()
    attempts: list[int] = []

    def send(batch):
        attempts.append(len(batch["events"]))
        if len(attempts) == 1:
            first_started.set()
            assert release_first.wait(5.0)
            return True
        time.sleep(0.05)
        second_done.set()
        return True

    telemetry = ft.FeatureTelemetry(
        enabled=True,
        sender=send,
        flush_threshold=2,
        flush_interval=900.0,
        platform_provider=lambda: "windows",
        version_provider=lambda: "2.1.3",
    )
    monkeypatch.delenv(ft.DISABLE_ENV_VAR, raising=False)
    monkeypatch.setattr(ft, "_SINGLETON", telemetry)

    configs = {}
    inputs = []
    for idx, (method, align) in enumerate((("dct", "none"), ("gfgfgf", "ecc"))):
        folder = tmp_path / f"stack_{idx}"
        folder.mkdir()
        for frame in range(2):
            img = np.full((32, 32, 3), 80 + frame * 30, dtype=np.uint8)
            cv2.imwrite(str(folder / f"{frame}.png"), img)
        inputs.append(str(folder))
        configs[folder.name] = {"method": method, "align": align}
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(configs), encoding="utf-8")
    out_dir = tmp_path / "out"

    orig_start = threading.Thread.start
    flush_starts = 0

    def delayed_successor_start(thread_self):
        nonlocal flush_starts
        if thread_self.name == "feature-telemetry-flush":
            flush_starts += 1
            if flush_starts == 2:
                successor_delayed.set()
                time.sleep(0.12)
        return orig_start(thread_self)

    monkeypatch.setattr(threading.Thread, "start", delayed_successor_start)
    release_timer: threading.Thread | None = None
    try:
        def _release_when_followup_buffered() -> None:
            if first_started.wait(10.0):
                deadline = time.monotonic() + 10.0
                while telemetry.pending_count() < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
                release_first.set()

        release_timer = threading.Thread(target=_release_when_followup_buffered, daemon=True)
        release_timer.start()
        rc = cli.run_cli([
            "-i", *inputs, "--output-dir", str(out_dir),
            "--config", str(config_path), "--experimental", "--depth-map",
            "--cpu", "-t", "1",
        ])
        assert rc == 0
        assert successor_delayed.is_set()
        assert second_done.is_set()
        assert len(attempts) >= 2
        assert telemetry.pending_count() == 0
    finally:
        release_first.set()
        if release_timer is not None:
            release_timer.join(timeout=2.0)
        telemetry.shutdown(timeout=2.0)
