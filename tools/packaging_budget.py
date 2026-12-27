"""Non-regression budget gate for release packaging container sizes.

The committed baseline (``tools/packaging_baseline.json``) records the final
release container sizes measured from the v2.2.3 GitHub release assets and its
uploaded packaging-report artifacts. Allowed growth is::

    max(min_allowed_growth_bytes, ceil(baseline_bytes * growth_ratio))

The gate accepts candidate sizes from a ``tools/packaging_report.py`` JSON
report (matched by basename suffix and container kind) and/or explicit
``--artifact KEY=PATH`` files. It prints every container result before failing
on unexpected growth; ``--warn-only`` reports the same details without failing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_BASELINE = Path(__file__).with_name("packaging_baseline.json")


class BudgetError(ValueError):
    """Invalid baseline, report, artifact, or platform input."""


def load_baseline(path: Path = DEFAULT_BASELINE) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise BudgetError(f"cannot read baseline {path}: {exc}") from exc
    except ValueError as exc:
        raise BudgetError(f"invalid baseline JSON {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise BudgetError("baseline schema must be 1")
    tolerance = data.get("tolerance")
    if not isinstance(tolerance, dict):
        raise BudgetError("baseline tolerance must be an object")
    ratio = tolerance.get("growth_ratio")
    floor = tolerance.get("min_allowed_growth_bytes")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or ratio < 0:
        raise BudgetError("baseline tolerance.growth_ratio must be nonnegative")
    if isinstance(floor, bool) or not isinstance(floor, int) or floor < 0:
        raise BudgetError("baseline tolerance.min_allowed_growth_bytes must be a nonnegative integer")
    platforms = data.get("platforms")
    if not isinstance(platforms, dict) or not platforms:
        raise BudgetError("baseline platforms must be a nonempty object")
    for platform, config in platforms.items():
        _platform_config(data, platform, platforms)
        _validate_platform(platform, config)
    return data


def _validate_platform(platform: str, config: dict) -> None:
    if not isinstance(config, dict):
        raise BudgetError(f"platform {platform!r} must be an object")
    containers = config.get("containers")
    if not isinstance(containers, dict) or not containers:
        raise BudgetError(f"platform {platform!r} has no containers")
    for key, container in containers.items():
        if not isinstance(container, dict):
            raise BudgetError(f"platform {platform!r} container {key!r} must be an object")
        baseline_bytes = container.get("baseline_bytes")
        if isinstance(baseline_bytes, bool) or not isinstance(baseline_bytes, int) or baseline_bytes <= 0:
            raise BudgetError(f"platform {platform!r} container {key!r} needs positive baseline_bytes")
        suffix = container.get("filename_suffix")
        if not isinstance(suffix, str) or not suffix:
            raise BudgetError(f"platform {platform!r} container {key!r} needs filename_suffix")
        kind = container.get("kind")
        if kind is not None and not isinstance(kind, str):
            raise BudgetError(f"platform {platform!r} container {key!r} kind must be a string")


def _platform_config(baseline: dict, platform: str, platforms: dict | None = None) -> dict:
    platforms = baseline["platforms"] if platforms is None else platforms
    if platform not in platforms:
        supported = ", ".join(sorted(platforms))
        raise BudgetError(f"unknown platform {platform!r}; baseline platforms: {supported}")
    return platforms[platform]


def _load_report(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise BudgetError(f"cannot read report {path}: {exc}") from exc
    except ValueError as exc:
        raise BudgetError(f"invalid report JSON {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise BudgetError("report schema must be 1")
    if not isinstance(data.get("packages"), list):
        raise BudgetError("report packages must be a list")
    return data


def _package_name(package: dict) -> str:
    raw = package.get("path")
    if not isinstance(raw, str):
        return ""
    return raw.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _container_matches(report: dict, container: dict) -> list[tuple[str, int]]:
    suffix = str(container["filename_suffix"]).lower()
    expected_kind = container.get("kind")
    matches: list[tuple[str, int]] = []
    for package in report["packages"]:
        if not isinstance(package, dict):
            continue
        name = _package_name(package)
        if not name.endswith(suffix):
            continue
        if expected_kind is not None and package.get("kind") != expected_kind:
            continue
        value = package.get("container_bytes")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise BudgetError(f"report package {name!r} has no integer container_bytes")
        matches.append((name, value))
    return matches


def infer_platform(report: dict, baseline: dict) -> str:
    candidates = []
    for platform, config in baseline["platforms"].items():
        containers = config["containers"].values()
        if all(_container_matches(report, container) for container in containers):
            candidates.append(platform)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise BudgetError("cannot infer platform from report; pass --platform")
    raise BudgetError(
        "ambiguous platform from report: " + ", ".join(sorted(candidates)) + "; pass --platform"
    )


def collect_report_sizes(report: dict, platform: str, baseline: dict) -> dict[str, int]:
    config = _platform_config(baseline, platform)
    sizes: dict[str, int] = {}
    for key, container in config["containers"].items():
        matches = _container_matches(report, container)
        if not matches:
            suffix = container["filename_suffix"]
            kind = container.get("kind") or "any"
            raise BudgetError(
                f"report is missing {platform} container {key!r} "
                f"(suffix {suffix!r}, kind {kind!r})"
            )
        if len(matches) > 1:
            names = ", ".join(name for name, _value in matches)
            raise BudgetError(f"report has ambiguous packages for {platform} {key!r}: {names}")
        sizes[key] = matches[0][1]
    return sizes


def _parse_artifact_specs(specs: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise BudgetError(f"--artifact expects KEY=PATH, got {spec!r}")
        key, raw_path = spec.split("=", 1)
        key = key.strip()
        if not key or not raw_path:
            raise BudgetError(f"--artifact expects KEY=PATH, got {spec!r}")
        if key in parsed:
            raise BudgetError(f"duplicate --artifact key {key!r}")
        parsed[key] = Path(raw_path)
    return parsed


def collect_artifact_sizes(platform: str, baseline: dict, specs: list[str]) -> dict[str, int]:
    config = _platform_config(baseline, platform)
    containers = config["containers"]
    sizes: dict[str, int] = {}
    for key, path in _parse_artifact_specs(specs).items():
        if key not in containers:
            expected = ", ".join(sorted(containers))
            raise BudgetError(f"unknown container {key!r} for {platform}; expected: {expected}")
        if not path.is_file():
            raise BudgetError(f"artifact for {key!r} not found: {path}")
        sizes[key] = path.stat().st_size
    return sizes


def allowed_growth_bytes(baseline_bytes: int, baseline: dict) -> int:
    tolerance = baseline["tolerance"]
    ratio_growth = math.ceil(baseline_bytes * float(tolerance["growth_ratio"]))
    return max(int(tolerance["min_allowed_growth_bytes"]), ratio_growth)


def evaluate(baseline: dict, platform: str, candidate_sizes: dict[str, int]) -> dict:
    config = _platform_config(baseline, platform)
    results = []
    failures = 0
    for key, container in config["containers"].items():
        if key not in candidate_sizes:
            raise BudgetError(f"missing candidate size for {platform} container {key!r}")
        baseline_bytes = container["baseline_bytes"]
        candidate_bytes = candidate_sizes[key]
        if isinstance(candidate_bytes, bool) or not isinstance(candidate_bytes, int) or candidate_bytes < 0:
            raise BudgetError(f"candidate size for {key!r} must be a nonnegative integer")
        allowed = allowed_growth_bytes(baseline_bytes, baseline)
        max_bytes = baseline_bytes + allowed
        status = "ok" if candidate_bytes <= max_bytes else "over"
        if status == "over":
            failures += 1
        delta = candidate_bytes - baseline_bytes
        results.append({
            "key": key,
            "kind": container.get("kind"),
            "baseline_bytes": baseline_bytes,
            "candidate_bytes": candidate_bytes,
            "allowed_growth_bytes": allowed,
            "max_bytes": max_bytes,
            "delta_bytes": delta,
            "delta_ratio": delta / baseline_bytes,
            "status": status,
        })
    return {
        "platform": platform,
        "baseline_tag": baseline.get("source", {}).get("tag", "unknown"),
        "passed": failures == 0,
        "failures": failures,
        "containers": results,
    }


def format_result(result: dict, baseline: dict) -> str:
    source = baseline.get("source", {})
    header = f"Packaging budget [{result['platform']}] baseline {result['baseline_tag']}"
    if source.get("workflow_run"):
        header += f" (run {source['workflow_run']})"
    lines = [header]
    for item in result["containers"]:
        state = "OK" if item["status"] == "ok" else "OVER"
        lines.append(
            f"  {item['key']}: {item['baseline_bytes']:,} -> {item['candidate_bytes']:,} bytes "
            f"({item['delta_bytes']:+,}, {item['delta_ratio'] * 100:+.2f}%); "
            f"allowed +{item['allowed_growth_bytes']:,}, max {item['max_bytes']:,} [{state}]"
        )
    if result["passed"]:
        lines.append("Packaging budget: PASS")
    else:
        lines.append(f"Packaging budget: FAIL ({result['failures']} over budget)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE,
                        help="committed packaging baseline JSON")
    parser.add_argument("--platform", help="baseline platform key (inferred from --report if omitted)")
    parser.add_argument("--report", type=Path, help="packaging_report.py JSON output")
    parser.add_argument("--artifact", action="append", default=[], metavar="KEY=PATH",
                        help="candidate container artifact path; repeatable")
    parser.add_argument("--warn-only", action="store_true",
                        help="print growth details and exit 0 even when over budget")
    args = parser.parse_args(argv)
    if args.report is None and not args.artifact:
        parser.error("provide --report or at least one --artifact KEY=PATH")
    try:
        baseline = load_baseline(args.baseline)
        report = _load_report(args.report) if args.report is not None else None
        platform = args.platform
        if report is not None and not platform:
            platform = infer_platform(report, baseline)
        if not platform:
            raise BudgetError("--platform is required with --artifact")
        candidate_sizes: dict[str, int] = {}
        if report is not None:
            candidate_sizes.update(collect_report_sizes(report, platform, baseline))
        if args.artifact:
            candidate_sizes.update(collect_artifact_sizes(platform, baseline, args.artifact))
        result = evaluate(baseline, platform, candidate_sizes)
        print(format_result(result, baseline))
        if result["passed"]:
            return 0
        if args.warn_only:
            print(
                f"WARNING: packaging budget exceeded for {platform} "
                f"({result['failures']} container(s) over budget)",
                file=sys.stderr,
            )
            return 0
        return 1
    except (BudgetError, OSError, ValueError) as exc:
        print(f"packaging_budget: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
