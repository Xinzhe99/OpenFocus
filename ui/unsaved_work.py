"""What quitting or replacing the workspace would lose, and what an export has saved."""
from __future__ import annotations

import os
from typing import Any

from PyQt6.QtWidgets import QMessageBox

from locales import trans
from ui._main_hooks import ask_choice_box
from utils.watermark import record_belongs_to_current_stack

QUIT_ACTION = "msg_discard_unsaved_project_quit"


def stack_edit_state(window) -> tuple:
    """The stack edits that a finished result contains.

    Methods and parameters are left out: they are kept as preferences.
    """
    return (getattr(window, "source_revision", 0), dict(getattr(window, "fusion_masks", None) or {}),
            getattr(window, "alignment_roi", None))


def _stack_key(record) -> Any:
    return record.stack_lineage or record.output_id


def note_exported(manager, record) -> None:
    """Treat the exported result, and the stack edits it was made from, as saved."""
    window = manager.window
    manager.exported_stacks.add((_stack_key(record), record.kind == "aligned"))
    if record.stack_edits is not None and not record.annotations_changed and record.stack_edits == stack_edit_state(window):
        window._stack_edited = False


def unexported_results(window) -> list:
    """Results to ask about before quitting.

    Renders of one stack are alternatives, so exporting one covers the others.
    Aligned frames do not cover a stacked image. A named project is asked about
    as a project, because its results can be rendered again from the file.
    """
    manager = window.output_manager
    protected = manager.protected_records()
    if getattr(window, "project_path", None):
        return protected
    done, asked = manager.exported_stacks, {_stack_key(record) for record in protected}
    pending = [
        record for _row, _item, record in manager._iter_rows()
        if record is not None and not record.exported and not record.protected
        and (key := _stack_key(record)) not in asked and (key, False) not in done
        and not (record.kind == "aligned" and (key, True) in done)
    ]
    stacked = {_stack_key(record) for record in pending if record.kind != "aligned"}
    return protected + [r for r in pending if r.kind != "aligned" or _stack_key(r) not in stacked]


def confirm_quit_without_export(window) -> bool:
    pending = unexported_results(window)
    if not pending:
        return True
    text = (trans.t("quit_unexported_one") if len(pending) == 1
            else trans.t("quit_unexported_many").format(count=len(pending)))
    clicked, (export, leave, _stay) = ask_choice_box(
        window, trans.t("quit_title"), text,
        ((trans.t("btn_export_results"), QMessageBox.ButtonRole.AcceptRole),
         (trans.t("btn_quit_without_exporting"), QMessageBox.ButtonRole.DestructiveRole),
         (trans.t("btn_dont_quit"), QMessageBox.ButtonRole.RejectRole)),
        icon=QMessageBox.Icon.Warning, default_idx=2,
    )
    return window.output_manager.export_records(pending) if clicked is export else clicked is leave


def _changes_at_risk(window, *, quitting: bool) -> bool:
    if not getattr(window, "_project_dirty", False):
        return False
    if getattr(window, "project_path", None):
        return True
    if not getattr(window, "raw_images", None) or not getattr(window, "_stack_edited", True):
        return False
    # Quitting has already asked about this stack's result; do not ask twice.
    return not (quitting and any(record_belongs_to_current_stack(window, r) for r in unexported_results(window)))


def confirm_discard_changes(window, action_key: str) -> bool:
    """Offer to save a project before *action_key* loses changes."""
    quitting = action_key == QUIT_ACTION
    if not _changes_at_risk(window, quitting=quitting):
        return True
    path = getattr(window, "project_path", None)
    reason = (trans.t("unsaved_project_changes").format(name=os.path.basename(path)) if path
              else trans.t("unsaved_stack_changes"))
    clicked, (save, discard, _cancel) = ask_choice_box(
        window, trans.t("quit_title" if quitting else "msg_warning"), f"{reason}\n\n{trans.t(action_key)}",
        ((trans.t("menu_save_project"), QMessageBox.ButtonRole.AcceptRole),
         (trans.t("btn_quit_without_saving" if quitting else "btn_discard_changes"),
          QMessageBox.ButtonRole.DestructiveRole),
         (trans.t("btn_dont_quit" if quitting else "btn_cancel"), QMessageBox.ButtonRole.RejectRole)),
        default_idx=2,
    )
    if clicked is save:
        window.save_project_dialog(save_as=False)
        return not getattr(window, "_project_dirty", False)
    return clicked is discard
