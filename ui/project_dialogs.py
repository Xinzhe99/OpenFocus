"""Desktop Qt dialogs for opening and relocating OpenFocus project files."""
from __future__ import annotations

import os

from PyQt6.QtWidgets import QMessageBox

from locales import trans
from ui.file_dialogs import FileDialog
from ui.ui_utils import style_message_box
from utils.project_file import apply_source_relocation, validate_project


def validate_project_for_open(window, path):
    """Offer a relocation map for explicit confirmation before loading pixels."""
    ok, error, state = validate_project(path, allow_retouch=True)
    if ok or "source file(s) missing:" not in error:
        return ok, error, state

    root = FileDialog.getExistingDirectory(window, trans.t("project_relocate_title"),
                                           os.path.dirname(os.path.abspath(path)))
    if not root:
        return False, "", {}
    ok, error, state = validate_project(path, source_root=root)
    if not ok:
        return ok, error, state
    mapping = list(zip(state["sources"], state["resolved_sources"]))
    box = QMessageBox(window)
    box.setWindowTitle(trans.t("project_relocate_title"))
    box.setText(trans.t("project_relocate_confirm").format(count=len(mapping)))
    descriptions = [f"{before}\n→ {after}" for before, after in mapping]
    box.setInformativeText("\n\n".join(descriptions[:5]))
    box.setDetailedText("\n\n".join(descriptions))
    accept = box.addButton(trans.t("btn_continue"), QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton(trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel)
    style_message_box(box)
    box.exec()
    if box.clickedButton() is not accept:
        return False, "", {}
    apply_source_relocation(state, mapping)
    return True, "", state
