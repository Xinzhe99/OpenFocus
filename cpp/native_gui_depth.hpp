#pragma once

#include "openfocus_c_api.h"

#include <QDialog>
#include <QImage>
#include <QObject>
#include <QString>

#include <functional>

class QAction;
class QCheckBox;
class QLabel;
class QMenu;
class QPushButton;
class QWidget;

namespace openfocus::native_gui {

class DepthMapDialog final : public QDialog {
public:
    DepthMapDialog(
        of_session_t* session,
        QWidget* parent,
        std::function<void(bool)> onCaptureChanged);

    void refresh();

private:
    void exportPng();
    void setCapture(bool enabled);

    of_session_t* m_session = nullptr;
    std::function<void(bool)> m_onCaptureChanged;
    QLabel* m_preview = nullptr;
    QLabel* m_info = nullptr;
    QCheckBox* m_capture = nullptr;
    QPushButton* m_export = nullptr;
    QImage m_image;
    bool m_syncing = false;
};

class DepthMapController final : public QObject {
    Q_OBJECT

public:
    DepthMapController(of_session_t* session, QWidget* parent);

    void addToMenu(QMenu* menu);
    void refresh();

private:
    void openDialog();
    void setCapture(bool enabled);

    of_session_t* m_session = nullptr;
    QWidget* m_parent = nullptr;
    QAction* m_captureAction = nullptr;
    DepthMapDialog* m_dialog = nullptr;
};

// Exercises C ABI depth capture, preview, PNG export, unsupported non-B, and
// default-off normal render behavior. Removes pngPath before returning.
bool run_depth_smoke(of_session_t* session, const QString& pngPath, QString* error);

// Smoke entry for the GUI main loop: prints the error and exits with status 2
// when the depth check fails.
bool run_depth_smoke_or_exit(of_session_t* session, const QString& pngPath);

// Creates the View-menu depth controller owned by parent and refreshes any open
// dialog after a completed render.
void install_depth_map_controls(of_session_t* session, QWidget* parent, QMenu* menu);
void refresh_depth_map(QWidget* parent);

}  // namespace openfocus::native_gui
