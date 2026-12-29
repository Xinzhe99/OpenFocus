"""What OpenFocus asks before quitting, and which work an export has saved."""
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QMessageBox

from locales import trans
from tests._support import write_stack_images
from tests.test_control_channel import (  # noqa: F401
    _load_stack_for_render, _wait_render, call, control_window, server, wait_until,
)


@pytest.fixture
def prompts(monkeypatch):
    """Record each message box; answer with queued locale keys, else stay."""
    seen, answers = [], []

    def run(box):
        seen.append((box.text(), [button.text() for button in box.buttons()], box.defaultButton().text()))
        wanted = trans.t(answers.pop(0) if answers else "btn_dont_quit")
        box._answer = next(button for button in box.buttons() if button.text() == wanted)
        return 0

    monkeypatch.setattr(QMessageBox, "exec", run)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box._answer)
    return seen, answers


@pytest.fixture
def stack(server, tmp_path):
    folder = tmp_path / "stack"
    write_stack_images(folder, count=3, shape=(48, 64), ext=".tif", prefix="f", dtype=np.uint16, seed=4)
    _load_stack_for_render(server, folder)
    assert call(server, "method.set", id="openfocus_a")["ok"]
    return folder


def _render(server):
    assert call(server, "render.start")["ok"]
    assert _wait_render(server, timeout=60.0)["state"] == "done"


def _export(server, path, index=0):
    assert call(server, "output.export", index=index, path=str(path))["ok"]


def _may_quit(window, *, running=False):
    return window._confirm_workspace_close(confirm_running=running) is not None


def test_exported_stack_quits_without_a_prompt(server, stack, prompts, tmp_path):
    window, (seen, _answers) = server.window, prompts
    window.source_manager.set_rows_checked([0], False)
    _render(server)
    assert window._project_dirty
    _export(server, tmp_path / "done.png")
    assert _may_quit(window) and not seen

    # Preferences are kept on their own; a new frame choice is not.
    window.set_reverse_order(True)
    assert _may_quit(window) and not seen
    window.source_manager.set_rows_checked([0], True)
    assert not _may_quit(window)
    text, buttons, default = seen.pop()
    assert trans.t("unsaved_stack_changes") in text and default == trans.t("btn_dont_quit")
    assert set(buttons) == {trans.t(k) for k in ("menu_save_project", "btn_quit_without_saving", "btn_dont_quit")}


def test_unexported_result_is_named_and_can_be_exported(server, stack, prompts, monkeypatch, tmp_path):
    from controllers import output_manager

    window, (seen, answers) = server.window, prompts
    window.source_manager.set_rows_checked([0], False)
    _render(server)
    assert not _may_quit(window)
    text, buttons, default = seen.pop()
    assert text == trans.t("quit_unexported_one") and default == trans.t("btn_dont_quit")
    assert set(buttons) == {trans.t(k) for k in ("btn_export_results", "btn_quit_without_exporting", "btn_dont_quit")}

    answers.append("btn_quit_without_exporting")
    assert _may_quit(window) and len(seen) == 1, "one decision covers the result and its edits"
    seen.clear()

    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(output_manager.FileDialog, "getExistingDirectory", lambda *_a, **_k: str(out))
    monkeypatch.setattr(window.output_manager, "_report_export_result", lambda *_a, **_k: None)
    answers.append("btn_export_results")
    assert _may_quit(window) and len(seen) == 1 and list(out.iterdir())


def test_render_with_untouched_settings_is_still_asked_about(server, stack, prompts):
    window, (seen, answers) = server.window, prompts
    window._clear_project_dirty()
    assert _may_quit(window) and not seen, "a loaded stack alone is nothing to lose"
    _render(server)
    assert not window._project_dirty
    assert not _may_quit(window) and seen.pop()[0] == trans.t("quit_unexported_one")
    answers.append("btn_quit_without_exporting")
    assert _may_quit(window) and len(seen) == 1


def test_one_export_covers_alternative_renders_but_not_another_stack(server, stack, prompts, tmp_path):
    window, (seen, _answers) = server.window, prompts
    _render(server)
    assert call(server, "method.set", id="dct")["ok"]
    _render(server)
    _export(server, tmp_path / "one.png", index=1)
    assert _may_quit(window) and not seen

    _load_stack_for_render(server, stack)
    assert _may_quit(window) and not seen
    _render(server)
    assert not _may_quit(window) and seen.pop()[0] == trans.t("quit_unexported_one")


def test_edits_made_after_the_exported_render_are_still_protected(server, stack, prompts, tmp_path):
    window, (seen, _answers) = server.window, prompts
    _render(server)
    window._set_fusion_mask(0, ({"mode": "keep"},))
    _export(server, tmp_path / "older.png")
    assert not _may_quit(window) and trans.t("unsaved_stack_changes") in seen.pop()[0]


def test_named_project_prompt_names_the_file(server, stack, prompts, tmp_path):
    window, (seen, _answers) = server.window, prompts
    _render(server)
    assert call(server, "project.save", path=str(tmp_path / "beetle.ofproj"))["ok"]
    assert _may_quit(window) and not seen
    window.set_reverse_order(True)
    _export(server, tmp_path / "done.png")
    assert not _may_quit(window) and len(seen) == 1
    assert trans.t("unsaved_project_changes").format(name="beetle.ofproj") in seen[0][0]


def test_running_work_prompt_offers_dont_quit(server, prompts, monkeypatch):
    window, (seen, _answers) = server.window, prompts
    monkeypatch.setattr(window, "_has_unfinished_job", lambda: True)
    assert not _may_quit(window, running=True)
    assert seen[0][0] == trans.t("msg_quit_during_render")
    assert set(seen[0][1]) == {trans.t("btn_quit_anyway"), trans.t("btn_dont_quit")}


def test_showing_a_photo_is_not_a_running_job(server, stack, prompts, tmp_path):
    """The shown photo's decoder waits for zoom requests as long as it is shown."""
    window, (seen, _answers) = server.window, prompts
    _render(server)
    _export(server, tmp_path / "done.png")
    index = window.current_display_index
    window._request_source_region(window._source_display_key, ("view", (0, 0, 8, 8), (8, 8)))
    assert index >= 0 and window._has_display_work()
    assert wait_until(lambda: not window._has_unfinished_job(), timeout=20.0)
    assert _may_quit(window, running=True) and not seen
