"""Optional account access for the desktop workspace.

The workspace opens for every anonymous user; signing in only unlocks account
and community features. `AccountDialog` opens on demand from the Help menu.
"""
from PyQt6 import sip
from PyQt6.QtCore import QObject


class DesktopAccess(QObject):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._dialog = None

    def admit(self) -> bool:
        """The workspace is always available; sign-in never gates startup."""
        return True

    def workspace_available(self) -> bool:
        return True

    def manage_account(self) -> None:
        """Open the optional sign-in / account dialog from the Help menu."""
        if self._dialog is not None:
            return
        from dialogs.account import AccountDialog
        dialog = self._dialog = AccountDialog(self._window)
        try:
            dialog.exec()
        finally:
            self._dialog = None
            dialog.deleteLater()
        if not sip.isdeleted(self._window):
            self._window._refresh_account_action()
