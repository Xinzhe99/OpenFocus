"""Applying the application appearance replaces the style sheet in place."""



def test_appearance_replaces_an_existing_sheet_without_clearing_it(qapp, monkeypatch):
    import main
    from PyQt6.QtWidgets import QApplication

    original_sheet = qapp.styleSheet()
    original_palette = qapp.palette()
    sheets = []
    real_set = QApplication.setStyleSheet

    def record(app, sheet):
        sheets.append(sheet)
        real_set(app, sheet)

    try:
        qapp.setStyleSheet("QWidget { color: #123456; }")
        expected = qapp.style().standardPalette()
        monkeypatch.setattr(QApplication, "setStyleSheet", record)
        main._apply_application_appearance("dark", 10)
        main._apply_application_appearance("light", 10)
        # Clearing the sheet rebuilt Qt's style sheet style for every new window
        # and left stale objects for a later repolish to crash on.
        assert "" not in sheets
        assert len(sheets) == 2 and all(sheets)
        assert qapp.palette().color(qapp.palette().ColorRole.Base) == expected.color(expected.ColorRole.Base)
    finally:
        monkeypatch.undo()
        qapp.setStyleSheet(original_sheet)
        qapp.setPalette(original_palette)
