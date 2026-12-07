"""Drive every enabled menu action in the live GUI and close what it opens.

    python tools/agent_action_sweep.py [--launch] [--timeout 120]
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.control.client import ControlError, Session  # noqa: E402
from tools._common import AgentToolBase, run_agent_cli  # noqa: E402

SKIP = {"action_exit", "action_install_update", "menu_check_updates", "action_gpu_accel"}
LANGUAGE_SKIP = {f"action_lang_{c}" for c in ("de", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "ru", "zh")}


class Sweep(AgentToolBase):
    def __init__(self, timeout: float, session: Session):
        self.timeout, self.session = timeout, session
        self.work = Path(tempfile.mkdtemp(prefix="openfocus_sweep_"))
        self.demo = ROOT / "tests" / "golden" / "offline_stack"
        self.video = self._make_video()
        self.project = self.work / "source.ofproj"
        self.save_dir = self.work / "actions"
        self.save_dir.mkdir(exist_ok=True)

    def dismiss(self, window, startup=False):
        self.dismiss_window(window, startup=startup)

    def clean_all(self):
        self.close_all(startup=True, raise_on_remaining=True)

    def answer_file(self, window, key):
        index = window["index"]
        open_map = {
            "action_open_folder": self.demo,
            "action_open_frames": self.demo / "frame_01.jpg",
            "standalone_retouch_action": self.demo / "frame_01.jpg",
            "action_open_video": self.video,
            "menu_open_project": self.project,
            "menu_open_template": self.project,
        }
        if key in open_map:
            path = open_map[key]
            if not path.exists():
                self.call("dialog.file", index=index, cancel=True)
                return
        elif key == "menu_export_all":
            path = self.save_dir
        elif key == "menu_save_template":
            path = self.save_dir / "template.oftemplate"
        elif key in ("action_save_folder_input", "action_save_folder_reg"):
            path = self.save_dir / f"{key}_dir"
            path.mkdir(exist_ok=True)
        elif key in ("menu_save_project", "menu_save_project_as"):
            path = self.save_dir / f"{key}.ofproj"
        elif key.startswith(("action_save", "menu_save", "action_export", "menu_export")):
            suffix = ".gif" if "gif" in key else ".tif" if ("mtiff" in key or "layered" in key) else ".png"
            path = self.save_dir / f"{key}{suffix}"
        else:
            self.call("dialog.file", index=index, cancel=True)
            return
        self.call("dialog.file", index=index, path=str(path))

    def settle(self, key, seen):
        empty_rounds, deadline = 0, time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if not (open_windows := self.windows()):
                if (empty_rounds := empty_rounds + 1) >= 2:
                    return []
                time.sleep(0.25)
                continue
            empty_rounds = 0
            open_windows.sort(key=lambda item: (not item["active"], item["index"]))
            window = open_windows[0]
            if window["class"] == "_PixelProgress":
                time.sleep(0.25)
                continue
            allowed = ("QFileDialog", "QColorDialog", "QInputDialog", "QMenu", "QMessageBox")
            if seen and window["class"] not in allowed and not ("retouch" in key and window["class"] == "RetouchDialog"):
                raise RuntimeError(f"unrecognized continuation dialog: {window}")
            seen.append(f"{window['class']}:{window['title']}")
            try:
                self.answer_file(window, key) if window["class"] == "QFileDialog" else self.dismiss(window)
            except ControlError:
                pass
            time.sleep(0.1)
        return ["UNRESOLVED"]

    def _make_video(self):
        import cv2
        import numpy as np

        path = self.work / "clip.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for index in range(5):
            writer.write(np.full((48, 64, 3), index * 40, np.uint8))
        writer.release()
        return path

    def ensure_ready(self):
        if self.call("stack.frames")["count"] == 0:
            started = self.call("stack.load", folder=str(self.demo))
            if (load_id := started["load_id"]) is None:
                raise RuntimeError(f"load did not return an id: {started}")
            frames = self.wait(
                lambda: self.call("stack.frames"),
                lambda v: (ld := v.get("load") or {}).get("id") == load_id and ld.get("finished") is True,
                60, "frames",
            )
            if frames["load"].get("error") or frames["count"] != 6:
                raise RuntimeError(f"load failed: {frames}")
        if self.call("output.list")["count"] == 0:
            self.call("method.set", id="dct")
            started = self.call("render.start")
            if not started.get("started") or (rid := started.get("render_id")) is None:
                raise RuntimeError(f"render did not start: {started}")
            final = self.wait(
                lambda: self.call("render.state"),
                lambda v: v.get("render_id") == rid and not v.get("busy")
                and v.get("state") in ("done", "error", "cancelled", "discarded", "idle"),
                300, "render",
            )
            if final["state"] != "done":
                raise RuntimeError(f"render failed: {final}")

    @staticmethod
    def wait(producer, predicate, timeout, what):
        deadline, last = time.monotonic() + timeout, None
        while time.monotonic() < deadline:
            if predicate(last := producer()):
                return last
            time.sleep(0.15)
        raise TimeoutError(f"{what}: {last}")

    def run(self):
        self.clean_all()
        self.ensure_ready()
        self.call("project.save", path=str(self.project))
        self.clean_all()
        results = []
        for action in self.call("ui.actions")["actions"]:
            key = action["key"]
            reason = ("unsafe" if key in SKIP or key in LANGUAGE_SKIP
                      else "dynamic recent menu" if action.get("source") == "menu"
                      else "disabled" if not action["enabled"] else None)
            if reason:
                results.append({"key": key, "status": "skip", "reason": reason})
                continue
            seen = []
            try:
                self.ensure_ready()
                self.clean_all()
                cur = next((i for i in self.call("ui.actions")["actions"] if i["key"] == key), None)
                if cur is None or not cur["enabled"]:
                    results.append({"key": key, "status": "skip", "reason": "disabled after setup"})
                    continue
                self.call("ui.trigger", key=key)
                time.sleep(0.2)
                if self.settle(key, seen):
                    raise ControlError("internal", f"unresolved: {seen}")
                status, error = "pass", None
            except Exception as exc:
                status, error = "fail", f"{type(exc).__name__}: {exc}"
                try:
                    self.clean_all()
                except Exception:
                    pass
            results.append({"key": key, "status": status, "windows": seen, "error": error})
            print(f"{status:4} {key:34} {seen} {error or ''}")
        return results


def _run_sweep(timeout: float, session: Session):
    results = Sweep(timeout, session).run()
    failures = [item for item in results if item["status"] == "fail"]
    return not failures, {
        "ok": not failures, "passed": sum(1 for i in results if i["status"] == "pass"),
        "skipped": sum(1 for i in results if i["status"] == "skip"), "failed": failures, "results": results,
    }


def main() -> int:
    return run_agent_cli(__doc__, 120, "SWEEP", _run_sweep)


if __name__ == "__main__":
    raise SystemExit(main())
