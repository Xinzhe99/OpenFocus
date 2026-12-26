#pragma once

#include <QColor>
#include <QPalette>
#include <QString>

class QMenu;
class QSettings;
class QWidget;

namespace openfocus::native_gui {

enum class UiTheme {
    System = 0,
    Light = 1,
    Dark = 2,
    NeutralGray = 3,
};

enum class ResolvedTheme {
    Light = 0,
    Dark = 1,
    NeutralGray = 2,
};

struct ThemeTokens {
    QColor bg;
    QColor surface;
    QColor surfaceSunken;
    QColor surfaceHover;
    QColor surfaceActive;
    QColor border;
    QColor borderStrong;
    QColor borderFocus;
    QColor text;
    QColor textMuted;
    QColor textFaint;
    QColor textOnAccent;
    QColor accent;
    QColor accentHover;
    QColor accentPressed;
    QColor accentSoft;
    QColor accentSoftText;
    QColor link;
    QColor controlBg;
    QColor controlBorder;
    QColor controlDisabled;
    QColor canvas;
    QColor canvasText;
};

UiTheme theme_from_name(const QString& name);
QString theme_to_name(UiTheme selection);
QString resolved_theme_name(ResolvedTheme resolved);
ThemeTokens theme_tokens(ResolvedTheme resolved);
ResolvedTheme resolve_theme(UiTheme selection, const QPalette& systemPalette);
UiTheme read_theme_setting(const QString& settingsFile);
void write_theme_setting(const QString& settingsFile, UiTheme selection);

void install_theme_controls(QWidget* parent, QMenu* menu, const QString& settingsFile);
void restore_theme_preference(QWidget* parent, const QSettings& settings);
void store_theme_preference(const QWidget* parent, QSettings& settings);
void cycle_theme(QWidget* parent);
UiTheme current_theme_selection(const QWidget* parent = nullptr);
ResolvedTheme current_resolved_theme(const QWidget* parent = nullptr);
void set_theme_for_test(QWidget* parent, UiTheme selection);

bool run_theme_smoke_or_exit(QWidget* parent, const QString& tempSettingsFile);

}  // namespace openfocus::native_gui
