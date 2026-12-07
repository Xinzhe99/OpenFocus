"""Closed-loop agent smoke test for the live OpenFocus GUI: python tools/agent_gui_smoke.py [--launch | --allow-existing] [--quit]."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.control.client import Session, wait_for  # noqa: E402
from tools._common import AgentToolBase, all_translations as _texts, run_agent_cli  # noqa: E402


class Smoke(AgentToolBase):
    def __init__(self, timeout: float, session: Session):
        self.timeout, self.session, self.checks = timeout, session, []
        self.work, self.demo = Path(tempfile.mkdtemp(prefix="openfocus_agent_")), ROOT / "tests" / "golden" / "offline_stack"

    def check(self, name, function):
        started = time.monotonic()
        try:
            detail = function()
            self.checks.append({"check": name, "ok": True, "seconds": round(time.monotonic() - started, 2), "detail": detail})
            print(f"PASS {name}: {detail or ''}")
            return detail
        except Exception as error:
            self.checks.append({"check": name, "ok": False, "seconds": round(time.monotonic() - started, 2),
                                "error": f"{type(error).__name__}: {error}"})
            print(f"FAIL {name}: {type(error).__name__}: {error}")
            raise

    def wait_windows(self, predicate, timeout=15.0):
        deadline, last = time.monotonic() + timeout, []
        while time.monotonic() < deadline:
            if predicate(last := self.windows()):
                return last
            time.sleep(0.15)
        raise TimeoutError(f"windows: {last}")

    def wait_dialog(self, cls_name: str, timeout: float = 15.0):
        return self.wait_windows(lambda items: any(i["class"] == cls_name for i in items), timeout=timeout)

    def find_one(self, window, **query):
        return self.call("ui.find", window=window, **query)["matches"][0]

    def _wait_load(self, load_id, timeout=120):
        frames = wait_for("stack.frames", lambda v: (ld := v.get("load") or {}).get("id") == load_id and ld.get("finished") is True,
                          timeout=timeout, discovery=self.session.discovery)
        assert not frames["load"].get("error") and frames["count"] == 6, frames
        return frames

    def click_text(self, root, labels):  # type: ignore[override]
        if (clicked := super().click_text(root, *labels)) is None:
            raise AssertionError(f"no button {labels} in {root}")
        return clicked

    def startup(self):
        info = self.call("app.info")
        assert info["version"]
        self.close_all()
        ctx = self.call("ui.context")
        assert ctx["level"] == "main" and ctx["roots"] == ["main"], ctx
        return f"v{info['version']} commands={len(info['control']['commands'])}"

    def load(self):
        assert (load_id := self.call("stack.load", folder=str(self.demo))["load_id"]) is not None
        frames = self._wait_load(load_id)
        assert frames["dtype"] == "uint8"
        return f"{frames['count']} frames {frames['shape']}"

    def configure(self):
        assert self.call("method.set", id="dct")["id"] == "dct"
        for name, value in (("thread_count", 4), ("preview", False), ("profile_performance", True)):
            self.call("option.set", name=name, value=value)
        self.call("align.set", id="none")
        return "dct, cpu, 4 threads, profiled"

    def render(self):
        state = self.call("render.start")
        assert state["started"] and (rid := state["render_id"]) is not None, state
        final = wait_for("render.state", lambda v: v.get("render_id") == rid and not v.get("busy")
                         and v.get("state") in ("done", "error", "cancelled", "discarded", "idle"),
                         timeout=300, discovery=self.session.discovery)
        assert final["state"] == "done", final
        result = self.call("render.result")
        perf = result["performance"]
        assert result["shape"][0] > 0 and perf["outcome"] == "completed" and perf["stages"]["render/fusion"]["total_ms"] > 0
        self.call("option.set", name="profile_performance", value=False)
        return f"{result['shape']} {result['dtype']}, {perf['wall_ms']:.0f} ms profiled"

    def export(self):
        target = self.work / "result.png"
        self.call("output.export", path=str(target), index=0)
        assert target.is_file() and target.stat().st_size > 1000
        return f"{target.stat().st_size} bytes"

    def depth(self):
        self.call("dialog.open", name="depth")
        window = self.wait_dialog("DepthMapDialog")[0]
        self.call("ui.click", path=self.find_one(window["root"], object_name="compute_btn")["path"])
        self.wait_windows(lambda items: not items[0]["busy"], timeout=300)
        shot = self.work / "depth.png"
        self.call("ui.grab", path=window["root"], output=str(shot))
        assert shot.stat().st_size > 1000
        self.call("dialog.accept")
        return "computed + screenshot"

    def compare(self):
        self.call("dialog.open", name="compare")
        window = self.wait_dialog("CompareDialog")[0]
        for control, val in (("method_dct", True), ("method_openfocus_a", True), ("mode_combo", False)):
            self.call("ui.set", path=self.find_one(window["root"], object_name=control)["path"], value=val)
        self.call("ui.click", path=self.find_one(window["root"], object_name="btn_run")["path"])
        self.wait_windows(lambda items: not items[0]["busy"], timeout=300)
        self.call("dialog.reject")
        return "dct vs openfocus_a"

    def retouch(self):
        self.call("dialog.open", name="retouch")
        window = self.wait_windows(
            lambda items: len(items) == 1 and items[0]["class"] == "RetouchDialog" and not items[0].get("busy"), timeout=60,
        )[0]
        self.call("ui.context")
        canvas = self.find_one(window["root"], object_name="retouch_result")
        cx, cy = canvas["geometry"]["width"] // 2, canvas["geometry"]["height"] // 2
        drag = lambda: self.call("ui.mouse", path=canvas["path"], action="drag",
                                 x=cx - 30, y=cy - 30, to_x=cx + 30, to_y=cy + 30, steps=16)
        drag()
        undo = self.find_one(window["root"], object_name="retouch_undo")
        assert undo["enabled"], "retouch brush did not create an undoable stroke"
        assert self.call("ui.click", path=undo["path"])["clicked"]
        drag()
        before = self.call("output.list")["count"]
        apply_btn = self.find_one(window["root"], object_name="retouch_apply")
        assert apply_btn["enabled"], "retouch apply is disabled after the stroke"
        self.call("ui.click", path=apply_btn["path"], **{"async": True})
        self.wait_windows(lambda items: not items, timeout=20)
        assert (after := self.call("output.list")["count"]) > before, (before, after)
        return f"brush + undo + apply ({before}->{after} outputs)"

    def gestures(self):
        wipe = self.find_one("main", object_name="btn_wipe")
        if self.call("app.state")["view"]["wipe_active"]:
            self.call("ui.click", path=wipe["path"])
        self.call("ui.click", path=wipe["path"])
        time.sleep(0.2)
        view = self.call("app.state")["view"]
        assert view["wipe_active"] and view["result_page"] == 1, view
        canvas = self.find_one("main", object_name="wipe_compare")
        g = canvas["geometry"]
        self.call("ui.mouse", path=canvas["path"], action="drag",
                  x=g["width"] // 4, y=g["height"] // 2, to_x=g["width"] * 3 // 4, to_y=g["height"] // 2, steps=10)
        self.call("ui.mouse", path=canvas["path"], action="wheel", x=g["width"] // 2, y=g["height"] // 2, delta=120)
        self.call("ui.click", path=wipe["path"])
        return "wipe drag + wheel"

    def file_action(self):
        before = self.call("stack.frames")["load"]["id"]
        self.call("ui.trigger", key="action_open_folder")
        window = next(i for i in self.wait_dialog("QFileDialog") if i["class"] == "QFileDialog")
        self.call("dialog.file", index=window["index"], path=str(self.demo))
        frames = wait_for("stack.frames", lambda v: v.get("count") == 6 and (ld := v.get("load") or {}).get("id", 0) > before and ld.get("finished"),
                          timeout=120, discovery=self.session.discovery)
        assert not frames["load"].get("error"), frames["load"]
        return f"picked folder -> {frames['count']} frames"

    def labels(self):
        self.call("ui.trigger", key="action_add_label")
        titles = _texts("label_manage_title", "Manage Labels")
        window = self.wait_windows(lambda items: any(i["title"] in titles for i in items))[0]
        self.click_text(window["root"], _texts("label_add", "Add"))
        edits = self.call("ui.find", window=window["root"], control_id="label_format_edit")["matches"]
        assert len(edits) == 1, "label format editor not found"
        self.call("ui.set", path=edits[0]["path"], value="AGENT")
        find_text = lambda k, fb: next(m for text in _texts(k, fb) for m in self.call("ui.find", window=window["root"], text=text)["matches"])
        self.call("ui.set", path=find_text("label_transparent_bg", "Transparent Background")["path"], value=False)
        self.call("ui.click", path=find_text("label_choose_bg", "Choose Background Color")["path"], **{"async": True})
        color_window = next(i for i in self.wait_dialog("QColorDialog") if i["class"] == "QColorDialog")
        self.call("dialog.color", index=color_window["index"], color="#336699")
        self.click_text(window["root"], _texts("label_apply_close", "Apply and Close"))
        label_project = self.work / "labels.ofproj"
        self.call("project.save", path=str(label_project))
        saved = json.loads(label_project.read_text(encoding="utf-8"))
        assert any(lb.get("format") == "AGENT" for lb in saved["labels"]["labels_v2"]), saved["labels"]
        assert {i["key"]: i["enabled"] for i in self.call("ui.actions")["actions"]}["action_del_input_label"]
        self.call("ui.trigger", key="action_del_input_label")
        return "added, colored, applied, removed"

    def project(self):
        path = self.work / "roundtrip.ofp"
        self.call("project.save", path=str(path))
        self.call("stack.clear")
        assert self.call("stack.frames")["count"] == 0
        assert (load_id := self.call("project.open", path=str(path), force=True)["load_id"]) is not None
        return f"{self._wait_load(load_id)['count']} frames restored"

    def batch(self):
        outdir = self.work / "batch"
        self.call("dialog.open", name="batch", folders=[str(self.demo)], output_dir=str(outdir))
        window = self.wait_dialog("BatchProcessingDialog")[0]
        self.wait_windows(lambda items: not items[0]["busy"], timeout=180)
        self.call("ui.set", path=self.find_one(window["root"], object_name="fusion_combo")["path"], value="dct")
        for control, value in (("chk_grouping", True), ("group_size_spin", 3), ("group_overlap_spin", 1)):
            self.call("ui.set", path=self.find_one(window["root"], control_id=control)["path"], value=value)
        self.call("dialog.accept")
        wait_for("batch.state", lambda v: v.get("busy") or v.get("results") is not None, timeout=60, discovery=self.session.discovery)
        state = wait_for("batch.state", lambda v: not v.get("busy"), timeout=600, discovery=self.session.discovery)
        assert state["error"] is None and state["results"]["success"] >= 1, state
        assert (files := list(outdir.rglob("*.png"))), outdir
        return f"group size 3, overlap 1: {len(files)} file(s)"

    def screenshot(self):
        target = self.work / "window.png"
        self.call("ui.grab", output=str(target))
        assert target.is_file() and target.stat().st_size > 1000
        return f"{target.stat().st_size} bytes"

    def run(self):
        for name, fn in (
            ("startup/context", self.startup), ("stack load", self.load), ("configure", self.configure),
            ("render", self.render), ("export", self.export), ("depth dialog", self.depth),
            ("compare dialog", self.compare), ("retouch brush", self.retouch), ("wipe gestures", self.gestures),
            ("menu action + file picker", self.file_action), ("labels + color dialog", self.labels),
            ("project round-trip", self.project), ("grouped batch dialog", self.batch), ("screenshot", self.screenshot),
        ):
            self.check(name, fn)
        return self.checks


def _run_smoke(timeout: float, session: Session):
    smoke = Smoke(timeout, session)
    smoke.call("ping")
    checks = smoke.run()
    return (passed := all(c["ok"] for c in checks)), {"ok": passed, "checks": checks}


def main() -> int:
    return run_agent_cli(__doc__, 600, "SMOKE", _run_smoke)


if __name__ == "__main__":
    raise SystemExit(main())
