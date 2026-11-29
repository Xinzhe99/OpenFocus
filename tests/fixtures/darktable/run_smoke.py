"""Exercise darktable's lighttable export with a portable darktable 5.6.2 build."""

import argparse
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import ImageCms
import tifffile


HERE = Path(__file__).resolve().parent
EXTENSION = HERE.parents[2] / "integrations/darktable"


def make_style(path):
    # Exposure module v7, +0.75 EV, from darktable's exposure.c parameter layout.
    document = ET.Element("darktable_style", version="1.0")
    info = ET.SubElement(document, "info")
    ET.SubElement(info, "name").text = "OpenFocus smoke exposure"
    ET.SubElement(info, "description").text = "Exposure edit for the OpenFocus roundtrip fixture"
    plugin = ET.SubElement(ET.SubElement(document, "style"), "plugin")
    params = struct.pack("<iffffii", 0, 0.0, 0.75, 50.0, -4.0, 0, 1)
    for key, value in {
        "num": 0, "module": 7, "operation": "exposure", "op_params": params.hex(), "enabled": 1,
        "blendop_params": "", "blendop_version": 0, "multi_priority": 0, "multi_name": "",
        "multi_name_hand_edited": 0,
    }.items():
        ET.SubElement(plugin, key).text = str(value)
    ET.ElementTree(document).write(path, encoding="utf-8", xml_declaration=True)


def prepare(root, executable, broken, frame_count, width, height):
    root.mkdir(parents=True)
    config, cache, scratch = (root / leaf for leaf in ("config", "cache", "temp"))
    for directory in (config, cache, scratch):
        directory.mkdir()
    source = root / "source 图像 & %PATH%"
    destination = root / "results 输出 ’"
    source.mkdir()
    destination.mkdir()
    focus = [source / f"{index + 1:02d} 焦点.tif" for index in range(frame_count)]
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rng = np.random.default_rng(751)
    texture = rng.integers(3000, 23000, size=(height, width, 3), dtype=np.uint16)
    blurred = cv2.GaussianBlur(texture, (13, 13), 2.5)
    frame = np.empty_like(blurred)
    for index, image in enumerate(focus):
        np.copyto(frame, blurred)
        left, right = width * index // frame_count, width * (index + 1) // frame_count
        frame[:, left:right] = texture[:, left:right]
        pixels = frame[:-16] if broken and index == 1 else frame
        tifffile.imwrite(image, pixels, photometric="rgb", iccprofile=profile)
    (destination / "OpenFocus Stack.tif").write_bytes(b"existing result")
    style = root / "exposure.dtstyle"
    make_style(style)
    plugin = config / "lua/openfocus"
    shutil.copytree(EXTENSION, plugin)

    def lua(path):
        return json.dumps(str(path), ensure_ascii=False)

    paths = ", ".join(map(lua, focus))
    config_data = (f"local fixture = {{executable={lua(executable)}, destination={lua(destination)}, "
                   f"style={lua(style)}, sources={{{paths}}}}}\n")
    (config / "luarc").write_text(config_data + (HERE / "smoke.lua").read_text(encoding="utf-8"), encoding="utf-8")
    return config, cache, scratch, destination, focus


def check_result(library, result, source_edits, dimensions):
    with sqlite3.connect(library) as db:
        assert db.execute("SELECT COUNT(*) FROM images WHERE filename=?", (result.name,)).fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM history WHERE operation='exposure' AND enabled=1").fetchone()[0] == source_edits
    with tifffile.TiffFile(result) as tiff:
        page = tiff.pages[0]
        assert page.dtype == np.uint16 and page.shape == (*dimensions, 3)
        profile = ImageCms.ImageCmsProfile(io.BytesIO(page.tags[34675].value))
        assert "adobe" in profile.profile.profile_description.lower()


class Benchmark:
    def __init__(self, pid, executable, scratch, destination):
        import psutil

        self.psutil = psutil
        self.app = psutil.Process(pid)
        self.executable = executable.name.lower()
        self.scratch = scratch
        self.destination = destination
        self.peaks = dict(darktable_rss=0, cli_rss=0, process_tree_rss=0,
                          developed_tiff_bytes=0, cli_scratch_bytes=0, owned_intermediate_bytes=0)

    @staticmethod
    def file_bytes(paths):
        size = 0
        for path in paths:
            try:
                if path.is_file():
                    size += path.stat().st_size
            except FileNotFoundError:
                pass
        return size

    def sample(self):
        rss = self.app.memory_info().rss
        tree_rss, cli_rss = rss, 0
        for process in self.app.children(recursive=True):
            try:
                child_rss = process.memory_info().rss
                tree_rss += child_rss
                if process.name().lower() in (self.executable, "python.exe", "python3"):
                    cli_rss += child_rss
            except self.psutil.NoSuchProcess:
                pass
        tiffs = self.file_bytes(self.scratch.glob("openfocus-*/frames/*.tif"))
        cli_scratch = self.file_bytes(self.scratch.glob("openfocus-*/scratch/**/*"))
        pending_output = self.file_bytes(self.destination.glob(".openfocus-*/*"))
        for label, value in zip(self.peaks, (rss, cli_rss, tree_rss, tiffs, cli_scratch,
                                             tiffs + cli_scratch + pending_output)):
            self.peaks[label] = max(value, self.peaks[label])

    def finish(self, events, sources, result):
        stage = {key: float(t) for t, key in re.findall(
            r"(\d+\.\d+)\s+LUA\s+OpenFocus Focus Stack timing (\w+)", events)}
        cli_ms = re.search(r"OpenFocus Focus Stack: timing cli_ms (\d+)", events)
        assert cli_ms and len(stage) == 7, (stage, cli_ms)
        copy_directory = self.scratch / "copy-baseline"
        copy_directory.mkdir()
        started = time.perf_counter()
        try:
            for source in sources:
                shutil.copyfile(source, copy_directory / source.name)
            copy_seconds = time.perf_counter() - started
            copy_bytes = self.file_bytes(copy_directory.iterdir())
        finally:
            shutil.rmtree(copy_directory)
        return {
            "prepare_seconds": stage["render_begin"] - stage["prepare_begin"],
            "render_seconds": stage["fuse_begin"] - stage["render_begin"],
            "fusion_and_validation_seconds": stage["publish_begin"] - stage["fuse_begin"],
            "cli_seconds": int(cli_ms[1]) / 1000,
            "publish_seconds": stage["import_begin"] - stage["publish_begin"],
            "import_seconds": stage["import_end"] - stage["import_begin"],
            "cleanup_seconds": stage["cleanup_end"] - stage["import_end"],
            "end_to_end_seconds": stage["cleanup_end"] - stage["prepare_begin"],
            "result_bytes": result.stat().st_size,
            "copy_baseline_seconds": copy_seconds,
            "copy_baseline_bytes": copy_bytes,
            **self.peaks,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darktable", type=Path, required=True)
    parser.add_argument("--openfocus", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True, help="New directory under .tmp/pro-workflows")
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--broken", action="store_true", help="Make the second source a different size")
    scenario.add_argument("--cancel", action="store_true", help="Send the cancellation signal to the running CLI worker")
    scenario.add_argument("--benchmark", action="store_true", help="Measure six 6000×4000 images (requires psutil)")
    parser.add_argument("--timeout", type=int, default=300, help="Export deadline in seconds")
    args = parser.parse_args()
    root = args.workspace.resolve()
    frame_count, width, height = (6, 6000, 4000) if args.benchmark else (2, 512, 320)
    executable = args.openfocus.resolve()
    config, cache, scratch, destination, sources = prepare(root, executable, args.broken, frame_count, width, height)
    env = {
        **os.environ, "TMP": str(scratch), "TEMP": str(scratch), "TMPDIR": str(scratch),
        "OPENFOCUS_DATA_DIR": str(root / "openfocus-data"), "XDG_CACHE_HOME": str(cache), "LANGUAGE": "en",
    }
    if args.benchmark or args.cancel:
        env["OPENFOCUS_DARKTABLE_TIMINGS"] = "1"
    preferences = [
        "ui_last/gui_language=en", "plugins/lighttable/export/format_name=tiff",
        "plugins/lighttable/export/width=0", "plugins/lighttable/export/height=0",
        "plugins/lighttable/export/resizing=dimensions", "plugins/lighttable/export/icctype=2",
        "plugins/lighttable/export/export_masks=FALSE", "plugins/imageio/format/tiff/bpp=16",
        "plugins/imageio/format/tiff/pixelformat=FALSE", "plugins/imageio/format/tiff/shortfile=FALSE",
        "plugins/imageio/format/tiff/compress=0",
    ]
    library = root / "library.db"
    result = destination / "OpenFocus Stack 1.tif"
    log = root / "darktable.log"
    cmd = [args.darktable.resolve(), "--configdir", config, "--cachedir", cache, "--tmpdir", scratch,
           "--library", library, "--disable-opencl", "-d", "lua"]
    for option in preferences:
        cmd.extend(("--conf", option))
    with log.open("wb") as output:
        process = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            benchmark = Benchmark(process.pid, executable, scratch, destination) if args.benchmark else None
            deadline = time.monotonic() + args.timeout
            completed = "Imported OpenFocus Stack 1.tif."
            if args.broken:
                completed = "Developed images must have identical dimensions"
            if args.cancel:
                completed = "Export cancelled."
            signalled = False
            while time.monotonic() < deadline and process.poll() is None:
                if benchmark:
                    benchmark.sample()
                events = log.read_text(encoding="utf-8", errors="replace")
                work = list(scratch.glob("openfocus-*"))
                if args.cancel and not signalled and work and "timing cli_started" in events:
                    (work[0] / "cancel").touch()
                    signalled = True
                timings_done = not benchmark or "timing cleanup_end" in events
                if completed in events and timings_done and not work and not list(destination.glob(".openfocus-*")):
                    break
                if "LUA ERROR" in events:
                    raise RuntimeError(f"darktable Lua error; see {log}")
                time.sleep(0.25)
            else:
                raise RuntimeError(f"The darktable export did not complete; see {log}")
            assert (destination / "OpenFocus Stack.tif").read_bytes() == b"existing result"
            if args.broken or args.cancel:
                assert not args.cancel or signalled
                assert not result.exists()
                with sqlite3.connect(library) as db:
                    assert db.execute("SELECT COUNT(*) FROM images").fetchone()[0] == frame_count
            else:
                check_result(library, result, source_edits=frame_count, dimensions=(height, width))
                if benchmark:
                    metrics = benchmark.finish(events, sources, result)
                    report = json.dumps(metrics, indent=2)
                    (root / "benchmark.json").write_text(report + "\n", encoding="utf-8")
                    print(report)
            print(f"darktable smoke passed. Log: {log}")
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main()
