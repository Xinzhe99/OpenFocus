#pragma once

#include "openfocus_c_api.h"

#include <QJsonObject>
#include <QObject>
#include <QString>

#include <functional>

class QAction;
class QDialog;
class QMenu;
class QWidget;

namespace openfocus::native_gui {

class ToneController final : public QObject {
    Q_OBJECT

public:
    ToneController(of_session_t* session, QWidget* parent);

    void addToMenu(QMenu* menu);
    void refresh();

private:
    void openDialog();
    void resetTones();

    of_session_t* m_session = nullptr;
    QWidget* m_parent = nullptr;
    QDialog* m_dialog = nullptr;
    QAction* m_resetAction = nullptr;
};

// Project/settings persistence helpers for current session tone settings.
void store_tone_project_settings(of_session_t* session, QJsonObject* settings);
bool parse_tone_project_settings(const QJsonObject& settings, of_tone_settings_t* out);
bool restore_tone_project_settings(of_session_t* session, const QJsonObject& settings);
QString tone_preference_string(const of_session_t* session);
void restore_tone_preference(of_session_t* session, const QString& value);

of_tone_settings_t tone_settings_for_snapshot(const of_session_t* session);

// GUI smoke hooks: project roundtrip seed/verify and end-to-end tone preview,
// export parity, and identity reset checks.
bool seed_tone_project_smoke_or_exit(of_session_t* session);
bool verify_tone_project_smoke_or_exit(of_session_t* session);
bool run_tone_project_smoke_or_exit(
    of_session_t* session,
    const std::function<bool()>& save_project,
    const std::function<bool()>& open_project);
bool run_tone_smoke_or_exit(of_session_t* session, const QString& pngPath);

void install_tone_controls(of_session_t* session, QWidget* parent, QMenu* menu);
void refresh_tone_controls(QWidget* parent);

}  // namespace openfocus::native_gui
