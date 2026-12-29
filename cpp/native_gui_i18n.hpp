#pragma once

#include <QString>

class QLabel;
class QMenu;
class QWidget;

namespace openfocus::native_gui {

enum class UiLanguage {
    System = 0,
    English = 1,
    Chinese = 2,
    Japanese = 3,
    Korean = 4,
    French = 5,
    German = 6,
    Spanish = 7,
    Russian = 8,
    Portuguese = 9,
    Italian = 10,
    Dutch = 11,
    Polish = 12,
};

QString translate_text(const QString& english);
void set_localized_text(QLabel* label, const QString& english);
void retranslate_all();
void install_language_controls(QWidget* parent, QMenu* viewMenu, const QString& settingsFile);
void run_i18n_smoke_or_exit(QWidget* window, const QString& tempSettingsFile);

}  // namespace openfocus::native_gui
