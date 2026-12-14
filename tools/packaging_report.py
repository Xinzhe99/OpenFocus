"""Report PyInstaller TOCs and release bundle/ZIP sizes as JSON.

TOC compressed sizes are zlib estimates of source files, not PyInstaller's
actual compressed sizes. ZIP sizes come from its central directory; filesystem
bundles have no per-file compressed size. Installer and disk image sizes can
be reported as opaque files, since they do not expose portable per-path sizes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import zipfile
import zlib


def _estimate_file(path: Path) -> tuple[int, int]:
    compressor = zlib.compressobj()
    original = compressed = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            original += len(chunk)
            compressed += len(compressor.compress(chunk))
    return original, compressed + len(compressor.flush())


def _toc_entries(value):
    if (isinstance(value, tuple) and len(value) == 3
            and isinstance(value[0], str) and isinstance(value[1], str)
            and isinstance(value[2], str) and value[2] in {
                "BINARY", "DATA", "EXTENSION", "PYMODULE", "PYSOURCE",
                "PYZ", "PKG", "DEPENDENCY", "OPTION", "SYMLINK",
                "EXECUTABLE", "SPLASH", "ZIPFILE", "MERGED_BINARY",
                "PYMODULE-1", "PYMODULE-2", "PYSOURCE-1", "PYSOURCE-2",
            }):
        yield value
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _toc_entries(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _toc_entries(child)


def _entry(path, original_bytes, compressed_bytes, **extra):
    return {"path": path.replace("\\", "/"), "original_bytes": original_bytes,
            "compressed_bytes": compressed_bytes, **extra}


def _group(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    while parts and (parts[0].lower() in {"openfocus", "openfocus.app", "contents",
                                           "resources", "frameworks", "_internal"}
                     or parts[0].lower().startswith("_openfocus_runtime_")):
        parts.pop(0)
    if not parts:
        return "application"
    if parts[0].lower() in {"assets", "docs", "weights", "locales"}:
        return "resources/" + parts[0].lower()
    return "dependencies/" + parts[0]


def _summary(entries):
    groups = {}
    for entry in entries:
        group = _group(entry["path"])
        totals = groups.setdefault(group, {"original_bytes": 0,
                                          "compressed_bytes": 0,
                                          "unknown_original_entries": 0,
                                          "unknown_compressed_entries": 0})
        for key in ("original_bytes", "compressed_bytes"):
            size = entry[key]
            if size is None:
                totals["unknown_" + key.removesuffix("_bytes") + "_entries"] += 1
            else:
                totals[key] += size
    return {name: groups[name] for name in sorted(groups)}


def report_toc(path: Path) -> dict:
    path = Path(path)
    data = ast.literal_eval(path.read_text(encoding="utf-8"))
    entries = []
    sizes = {}
    for destination, source, typecode in _toc_entries(data):
        source_path = Path(source)
        if source_path.is_file():
            if source not in sizes:
                sizes[source] = _estimate_file(source_path)
            original, compressed = sizes[source]
        else:
            original = compressed = None
        entries.append(_entry(destination, original, compressed,
                              source=source, typecode=typecode))
    if not entries:
        raise ValueError(f"No PyInstaller TOC entries found in {path}")
    entries.sort(key=lambda entry: (entry["path"], entry["source"], entry["typecode"]))
    return {"path": str(path), "kind": "pyinstaller_toc",
            "compressed_size_basis": "zlib estimate of source file, not packaged bytes",
            "entries": entries, "groups": _summary(entries)}


def _bundle_entries(root: Path):
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        # os.walk places directory symlinks in directories even without following
        # them; account for the link itself without traversing its target.
        links = [name for name in directories if (current_path / name).is_symlink()]
        directories[:] = sorted(name for name in directories if name not in links)
        for name in sorted(files + links):
            item = current_path / name
            relative = item.relative_to(root).as_posix()
            if item.is_symlink():
                yield _entry(relative, len(os.fsencode(os.readlink(item))), None,
                             kind="symlink")
            elif item.is_file():
                yield _entry(relative, item.stat().st_size, None, kind="file")


def report_package(path: Path) -> dict:
    path = Path(path)
    if path.is_dir():
        entries = list(_bundle_entries(path))
        kind, basis, container_bytes = "directory", "not applicable", None
    elif path.is_file() and path.suffix.lower() in {".exe", ".dmg"}:
        entries = []
        kind, basis, container_bytes = "opaque_file", "unavailable", path.stat().st_size
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            entries = [_entry(info.filename, info.file_size, info.compress_size,
                              kind="file")
                       for info in archive.infolist() if not info.is_dir()]
        kind, basis, container_bytes = "zip", "ZIP member data", path.stat().st_size
    elif path.is_file():
        entries = []
        kind, basis, container_bytes = "opaque_file", "unavailable", path.stat().st_size
    else:
        raise FileNotFoundError(path)
    entries.sort(key=lambda entry: entry["path"])
    return {"path": str(path), "kind": kind, "container_bytes": container_bytes,
            "compressed_size_basis": basis, "entries": entries,
            "groups": _summary(entries)}


MB = 1024 * 1024


def _package_name(pkg: dict) -> str:
    return Path(pkg["path"]).name


def compare_reports(baseline: dict, candidate: dict) -> dict:
    """Diff two report dicts: container sizes plus per-group size deltas.

    Packages are paired by file name; packages present on only one side are
    reported as added/removed. ``change_pct`` is the signed percent change of
    the container size (negative = reduction). Group deltas sum across paired
    packages; a missing group contributes zero. ``delta_compressed_mb`` is
    None when either side has no compressed size (filesystem bundles).
    """
    base = {_package_name(pkg): pkg for pkg in baseline.get("packages", [])}
    cand = {_package_name(pkg): pkg for pkg in candidate.get("packages", [])}
    containers = []
    groups: dict[str, dict] = {}
    for name in sorted(set(base) | set(cand)):
        base_pkg, cand_pkg = base.get(name), cand.get(name)
        status = "paired" if base_pkg and cand_pkg else ("removed" if base_pkg else "added")
        base_bytes = (base_pkg or {}).get("container_bytes")
        cand_bytes = (cand_pkg or {}).get("container_bytes")
        delta = None if base_bytes is None or cand_bytes is None else cand_bytes - base_bytes
        change_pct = (None if not base_bytes or delta is None
                      else round(delta / base_bytes * 100.0, 2))
        containers.append({"name": name, "status": status,
                           "baseline_bytes": base_bytes, "candidate_bytes": cand_bytes,
                           "delta_mb": None if delta is None else round(delta / MB, 2),
                           "change_pct": change_pct})
        base_groups = (base_pkg or {}).get("groups", {})
        cand_groups = (cand_pkg or {}).get("groups", {})
        for group in sorted(set(base_groups) | set(cand_groups)):
            totals = groups.setdefault(group, {"delta_original_bytes": 0,
                                               "delta_compressed_bytes": 0,
                                               "compressed_unknown": False})
            base_group = base_groups.get(group, {})
            cand_group = cand_groups.get(group, {})
            totals["delta_original_bytes"] += ((cand_group.get("original_bytes") or 0)
                                               - (base_group.get("original_bytes") or 0))
            base_comp, cand_comp = base_group.get("compressed_bytes"), cand_group.get("compressed_bytes")
            if base_comp is None or cand_comp is None:
                totals["compressed_unknown"] = True
            else:
                totals["delta_compressed_bytes"] += cand_comp - base_comp

    def _rank(item):
        delta_original, delta_compressed = item[1]["delta_original_bytes"], item[1]["delta_compressed_bytes"]
        return abs(delta_original), abs(delta_compressed)

    top_deltas = []
    for name, totals in sorted(groups.items(), key=_rank, reverse=True)[:15]:
        top_deltas.append({"group": name,
                           "delta_original_mb": round(totals["delta_original_bytes"] / MB, 2),
                           "delta_compressed_mb": (None if totals["compressed_unknown"]
                                                   else round(totals["delta_compressed_bytes"] / MB, 2))})
    return {"containers": containers, "top_group_deltas": top_deltas,
            "group_count": len(groups)}


def _format_compare(result: dict, baseline_path: Path, candidate_path: Path) -> str:
    def _mb(value):
        return "n/a" if value is None else f"{value / MB:.2f} MB"

    lines = [f"Packaging compare: {baseline_path} -> {candidate_path}", "",
             "container sizes:"]
    for item in result["containers"]:
        base = _mb(item["baseline_bytes"])
        cand = _mb(item["candidate_bytes"])
        if item["delta_mb"] is None:
            lines.append(f"  {item['name']}: {base} -> {cand} ({item['status']})")
        else:
            lines.append(f"  {item['name']}: {base} -> {cand} "
                         f"({item['delta_mb']:+.2f} MB, {item['change_pct']:+.2f}%)")
    lines += ["", f"top group deltas by absolute original-size change "
                  f"({result['group_count']} groups total):"]
    for item in result["top_group_deltas"]:
        compressed = ("n/a" if item["delta_compressed_mb"] is None
                      else f"{item['delta_compressed_mb']:+.2f} MB")
        lines.append(f"  {item['group']:<44} original {item['delta_original_mb']:+.2f} MB, "
                     f"compressed {compressed}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toc", action="append", default=[], type=Path,
                        help="PyInstaller .toc file; repeat for each TOC")
    parser.add_argument("--package", action="append", default=[], type=Path,
                        help="final bundle directory, ZIP, installer or DMG; repeatable")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), type=Path,
                        help="compare two report JSON files produced by --output")
    parser.add_argument("--output", type=Path, default=None,
                        help="output JSON path (required unless --compare is used)")
    args = parser.parse_args(argv)
    if args.compare is not None:
        if args.toc or args.package or args.output is not None:
            parser.error("--compare cannot be combined with --toc/--package/--output")
        baseline = json.loads(args.compare[0].read_text(encoding="utf-8"))
        candidate = json.loads(args.compare[1].read_text(encoding="utf-8"))
        print(_format_compare(compare_reports(baseline, candidate), *args.compare))
        return 0
    if args.output is None:
        parser.error("--output is required (unless --compare is used)")
    if not args.toc and not args.package:
        parser.error("provide at least one --toc or --package")
    report = {"schema": 1, "tocs": [report_toc(path) for path in args.toc],
              "packages": [report_package(path) for path in args.package]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
