#include "native_gui_theme.hpp"

#include "native_gui_canvas.hpp"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QCoreApplication>
#include <QDialog>
#include <QFile>
#include <QLabel>
#include <QMenu>
#include <QObject>
#include <QPointer>
#include <QPushButton>
#include <QSettings>
#include <QSignalBlocker>
#include <QWidget>

#include <cstdio>
#include <cstdlib>
#include <memory>

namespace openfocus::native_gui {

namespace {

constexpr auto kThemeKey = "native-gui/theme";
constexpr auto kLegacyThemeKey = "ui/theme";

QColor rgb(unsigned int value) {
    return QColor((value >> 16) & 0xFFu, (value >> 8) & 0xFFu, value & 0xFFu);
}

ThemeTokens light_tokens() {
    ThemeTokens t;
    t.bg = rgb(0xF5F6F8);
    t.surface = rgb(0xFFFFFF);
    t.surfaceSunken = rgb(0xF9FAFB);
    t.surfaceHover = rgb(0xF3F4F6);
    t.surfaceActive = rgb(0xE9EBEF);
    t.border = rgb(0xE5E7EB);
    t.borderStrong = rgb(0xC9CED6);
    t.borderFocus = rgb(0x2563EB);
    t.text = rgb(0x111827);
    t.textMuted = rgb(0x6B7280);
    t.textFaint = rgb(0x9CA3AF);
    t.textOnAccent = rgb(0xFFFFFF);
    t.accent = rgb(0x2563EB);
    t.accentHover = rgb(0x1D4ED8);
    t.accentPressed = rgb(0x1E40AF);
    t.accentSoft = rgb(0xEFF6FF);
    t.accentSoftText = rgb(0x1D4ED8);
    t.link = rgb(0x0969DA);
    t.controlBg = rgb(0xFFFFFF);
    t.controlBorder = rgb(0xA5ADB8);
    t.controlDisabled = rgb(0xF3F4F6);
    t.canvas = rgb(0xEDEFF2);
    t.canvasText = rgb(0x545C68);
    return t;
}

ThemeTokens dark_tokens() {
    ThemeTokens t;
    t.bg = rgb(0x0F1115);
    t.surface = rgb(0x161A20);
    t.surfaceSunken = rgb(0x12161B);
    t.surfaceHover = rgb(0x1E232B);
    t.surfaceActive = rgb(0x262C35);
    t.border = rgb(0x262C35);
    t.borderStrong = rgb(0x3A424E);
    t.borderFocus = rgb(0x4C8DFF);
    t.text = rgb(0xE6E9EF);
    t.textMuted = rgb(0x9AA4B2);
    t.textFaint = rgb(0x6B7480);
    t.textOnAccent = rgb(0xFFFFFF);
    t.accent = rgb(0x4C8DFF);
    t.accentHover = rgb(0x6BA1FF);
    t.accentPressed = rgb(0x3B7AEB);
    t.accentSoft = rgb(0x16243D);
    t.accentSoftText = rgb(0x8CB8FF);
    t.link = rgb(0x6CB6FF);
    t.controlBg = rgb(0x1B2028);
    t.controlBorder = rgb(0x5C6775);
    t.controlDisabled = rgb(0x1A1E25);
    t.canvas = rgb(0x0B0D10);
    t.canvasText = rgb(0xAEB7C3);
    return t;
}

ThemeTokens gray_tokens() {
    ThemeTokens t;
    t.bg = rgb(0x323232);
    t.surface = rgb(0x3B3B3B);
    t.surfaceSunken = rgb(0x363636);
    t.surfaceHover = rgb(0x464646);
    t.surfaceActive = rgb(0x515151);
    t.border = rgb(0x555555);
    t.borderStrong = rgb(0x8D8D8D);
    t.borderFocus = rgb(0x4C8DFF);
    t.text = rgb(0xF1F1F1);
    t.textMuted = rgb(0xC4C4C4);
    t.textFaint = rgb(0xAFAFAF);
    t.textOnAccent = rgb(0xFFFFFF);
    t.accent = rgb(0x4C8DFF);
    t.accentHover = rgb(0x6BA1FF);
    t.accentPressed = rgb(0x3B7AEB);
    t.accentSoft = rgb(0x3E4A5C);
    t.accentSoftText = rgb(0xC5DBFF);
    t.link = rgb(0x6CB6FF);
    t.controlBg = rgb(0x3F3F3F);
    t.controlBorder = rgb(0x8D8D8D);
    t.controlDisabled = rgb(0x343434);
    t.canvas = rgb(0x606060);
    t.canvasText = rgb(0xE2E2E2);
    return t;
}

QPalette build_palette(const ThemeTokens& t) {
    QPalette pal;
    pal.setColor(QPalette::Window, t.bg);
    pal.setColor(QPalette::WindowText, t.text);
    pal.setColor(QPalette::Base, t.surface);
    pal.setColor(QPalette::AlternateBase, t.surfaceSunken);
    pal.setColor(QPalette::Text, t.text);
    pal.setColor(QPalette::Button, t.surface);
    pal.setColor(QPalette::ButtonText, t.text);
    pal.setColor(QPalette::Highlight, t.accent);
    pal.setColor(QPalette::HighlightedText, t.textOnAccent);
    pal.setColor(QPalette::PlaceholderText, t.textMuted);
    pal.setColor(QPalette::ToolTipBase, t.surface);
    pal.setColor(QPalette::ToolTipText, t.text);
    pal.setColor(QPalette::Link, t.link);
    pal.setColor(QPalette::BrightText, t.textOnAccent);
    pal.setColor(QPalette::Disabled, QPalette::WindowText, t.textFaint);
    pal.setColor(QPalette::Disabled, QPalette::Text, t.textFaint);
    pal.setColor(QPalette::Disabled, QPalette::ButtonText, t.textFaint);
    pal.setColor(QPalette::Disabled, QPalette::Base, t.controlDisabled);
    pal.setColor(QPalette::Disabled, QPalette::Button, t.controlDisabled);
    pal.setColor(QPalette::Disabled, QPalette::Window, t.bg);
    pal.setColor(QPalette::Disabled, QPalette::Highlight, t.accentSoft);
    pal.setColor(QPalette::Disabled, QPalette::HighlightedText, t.textMuted);
    pal.setColor(QPalette::Disabled, QPalette::PlaceholderText, t.textFaint);
    return pal;
}

QString build_stylesheet(const ThemeTokens& t) {
    const QString bg = t.bg.name();
    const QString surface = t.surface.name();
    const QString sunken = t.surfaceSunken.name();
    const QString hover = t.surfaceHover.name();
    const QString active = t.surfaceActive.name();
    const QString border = t.border.name();
    const QString borderStrong = t.borderStrong.name();
    const QString borderFocus = t.borderFocus.name();
    const QString text = t.text.name();
    const QString muted = t.textMuted.name();
    const QString faint = t.textFaint.name();
    const QString onAccent = t.textOnAccent.name();
    const QString accent = t.accent.name();
    const QString accentHover = t.accentHover.name();
    const QString accentPressed = t.accentPressed.name();
    const QString accentSoft = t.accentSoft.name();
    const QString accentSoftText = t.accentSoftText.name();
    const QString controlBg = t.controlBg.name();
    const QString controlBorder = t.controlBorder.name();
    const QString disabledBg = t.controlDisabled.name();
    const QString canvas = t.canvas.name();
    const QString canvasText = t.canvasText.name();

    auto rule = [](const QString& selector, const QString& body) {
        return selector + QStringLiteral(" { ") + body + QStringLiteral(" }\n");
    };
    QString css;
    css += rule(QStringLiteral("QMainWindow, QDialog"),
                QStringLiteral("background-color: %1; color: %2;").arg(bg, text));
    css += rule(QStringLiteral("QLabel"), QStringLiteral("color: %1; background: transparent;").arg(text));
    css += rule(QStringLiteral("QLabel:disabled"), QStringLiteral("color: %1;").arg(faint));
    css += rule(QStringLiteral("QLabel#mutedLabel"), QStringLiteral("color: %1;").arg(muted));
    css += rule(QStringLiteral("QLabel#depthPreview"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid %3;")
                    .arg(canvas, canvasText, border));
    css += rule(QStringLiteral("QMenuBar"),
                QStringLiteral("background-color: %1; color: %2; border-bottom: 1px solid %3;")
                    .arg(bg, text, border));
    css += rule(QStringLiteral("QMenuBar::item"), QStringLiteral("background: transparent; padding: 4px 8px;"));
    css += rule(QStringLiteral("QMenuBar::item:selected"),
                QStringLiteral("background-color: %1; color: %2;").arg(accentSoft, accentSoftText));
    css += rule(QStringLiteral("QMenu"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid %3;")
                    .arg(surface, text, border));
    css += rule(QStringLiteral("QMenu::item"), QStringLiteral("padding: 5px 22px 5px 10px;"));
    css += rule(QStringLiteral("QMenu::item:selected"),
                QStringLiteral("background-color: %1; color: %2;").arg(accentSoft, accentSoftText));
    css += rule(QStringLiteral("QMenu::item:disabled"), QStringLiteral("color: %1;").arg(faint));
    css += rule(QStringLiteral("QMenu::separator"),
                QStringLiteral("height: 1px; background: %1; margin: 4px 8px;").arg(border));
    css += rule(QStringLiteral("QStatusBar"),
                QStringLiteral("background-color: %1; color: %2;").arg(sunken, muted));
    css += rule(QStringLiteral("QListWidget, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid %3; border-radius: 4px; "
                               "padding: 2px 4px; selection-background-color: %4; selection-color: %5;")
                    .arg(controlBg, text, controlBorder, accent, onAccent));
    css += rule(QStringLiteral("QListWidget:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus"),
                QStringLiteral("border-color: %1;").arg(borderFocus));
    css += rule(QStringLiteral("QListWidget::item"), QStringLiteral("padding: 3px 6px; border-radius: 3px;"));
    css += rule(QStringLiteral("QListWidget::item:selected"),
                QStringLiteral("background-color: %1; color: %2;").arg(accentSoft, accentSoftText));
    css += rule(QStringLiteral("QComboBox QAbstractItemView"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid %3; "
                               "selection-background-color: %4; selection-color: %5;")
                    .arg(surface, text, border, accentSoft, accentSoftText));
    css += rule(QStringLiteral("QPushButton"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid %3; border-radius: 4px; "
                               "padding: 5px 10px;").arg(surface, text, controlBorder));
    css += rule(QStringLiteral("QPushButton:hover"),
                QStringLiteral("background-color: %1; border-color: %2;").arg(hover, borderStrong));
    css += rule(QStringLiteral("QPushButton:pressed"), QStringLiteral("background-color: %1;").arg(active));
    css += rule(QStringLiteral("QPushButton:focus"), QStringLiteral("border-color: %1;").arg(borderFocus));
    css += rule(QStringLiteral("QPushButton:disabled"),
                QStringLiteral("background-color: %1; color: %2; border-color: %3;").arg(disabledBg, faint, border));
    css += rule(QStringLiteral("QPushButton#primary"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid transparent; "
                               "border-radius: 4px; font-weight: 600; padding: 6px 12px;")
                    .arg(accent, onAccent));
    css += rule(QStringLiteral("QPushButton#primary:hover"), QStringLiteral("background-color: %1;").arg(accentHover));
    css += rule(QStringLiteral("QPushButton#primary:pressed"), QStringLiteral("background-color: %1;").arg(accentPressed));
    css += rule(QStringLiteral("QPushButton#primary:disabled"),
                QStringLiteral("background-color: %1; color: %2; border-color: %3;").arg(disabledBg, faint, border));
    css += rule(QStringLiteral("QCheckBox, QRadioButton"), QStringLiteral("color: %1; spacing: 6px;").arg(text));
    css += rule(QStringLiteral("QCheckBox:disabled, QRadioButton:disabled"), QStringLiteral("color: %1;").arg(faint));
    css += rule(QStringLiteral("QProgressBar"),
                QStringLiteral("background-color: %1; border: none; border-radius: 3px; color: %2; text-align: center;")
                    .arg(active, text));
    css += rule(QStringLiteral("QProgressBar::chunk"), QStringLiteral("background-color: %1; border-radius: 3px;").arg(accent));
    css += rule(QStringLiteral("QSlider::groove:horizontal"),
                QStringLiteral("background: %1; height: 4px; border-radius: 2px;").arg(active));
    css += rule(QStringLiteral("QSlider::sub-page:horizontal"),
                QStringLiteral("background: %1; height: 4px; border-radius: 2px;").arg(accent));
    css += rule(QStringLiteral("QSlider::handle:horizontal"),
                QStringLiteral("background: %1; border: 1px solid %2; width: 14px; margin: -5px 0; border-radius: 7px;")
                    .arg(surface, controlBorder));
    css += rule(QStringLiteral("QSlider::handle:horizontal:hover"), QStringLiteral("border-color: %1;").arg(accent));
    css += rule(QStringLiteral("QToolTip"),
                QStringLiteral("background-color: %1; color: %2; border: 1px solid %3; padding: 4px;")
                    .arg(surface, text, borderStrong));
    css += rule(QStringLiteral("QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, "
                               "QListWidget:disabled, QLineEdit:disabled"),
                QStringLiteral("background-color: %1; color: %2; border-color: %3;").arg(disabledBg, faint, border));
    return css;
}

QString settings_theme_string(const QString& settingsFile) {
    if (!settingsFile.isEmpty()) {
        QSettings settings(settingsFile, QSettings::IniFormat);
        if (settings.contains(QString::fromLatin1(kThemeKey))) {
            return settings.value(QString::fromLatin1(kThemeKey)).toString();
        }
        if (settings.contains(QString::fromLatin1(kLegacyThemeKey))) {
            return settings.value(QString::fromLatin1(kLegacyThemeKey)).toString();
        }
        return QString();
    }
    QSettings settings;
    if (settings.contains(QString::fromLatin1(kThemeKey))) {
        return settings.value(QString::fromLatin1(kThemeKey)).toString();
    }
    if (settings.contains(QString::fromLatin1(kLegacyThemeKey))) {
        return settings.value(QString::fromLatin1(kLegacyThemeKey)).toString();
    }
    return QString();
}

class ThemeController final : public QObject {
public:
    ThemeController(QWidget* parent, const QString& settingsFile)
        : QObject(parent),
          m_parent(parent),
          m_settingsFile(settingsFile),
          m_systemPalette(QApplication::palette()) {
        m_selection = theme_from_name(settings_theme_string(settingsFile).isEmpty()
            ? QStringLiteral("system") : settings_theme_string(settingsFile));
        m_resolved = resolve_theme(m_selection, m_systemPalette);
    }

    UiTheme selection() const { return m_selection; }
    ResolvedTheme resolved() const { return m_resolved; }
    QPalette systemPalette() const { return m_systemPalette; }

    void addToMenu(QMenu* menu) {
        if (!menu) return;
        QMenu* themeMenu = menu->addMenu(QStringLiteral("Theme"));
        themeMenu->setObjectName(QStringLiteral("nativeGuiThemeMenu"));
        m_menu = themeMenu;
        auto* group = new QActionGroup(themeMenu);
        group->setExclusive(true);
        const struct {
            UiTheme selection;
            const char* label;
        } items[] = {
            {UiTheme::System, "System"},
            {UiTheme::Light, "Light"},
            {UiTheme::Dark, "Dark"},
            {UiTheme::NeutralGray, "Neutral Gray"},
        };
        for (int i = 0; i < 4; ++i) {
            QAction* action = themeMenu->addAction(QString::fromUtf8(items[i].label));
            action->setCheckable(true);
            action->setActionGroup(group);
            action->setData(static_cast<int>(items[i].selection));
            action->setChecked(items[i].selection == m_selection);
            const UiTheme selection = items[i].selection;
            connect(action, &QAction::triggered, themeMenu, [this, selection](bool) {
                apply(selection, true, QString());
            });
            m_actions[i] = action;
        }
        apply(m_selection, false, QString());
    }

    void apply(UiTheme selection, bool persist, const QString& settingsOverride) {
        m_selection = selection;
        m_resolved = resolve_theme(selection, m_systemPalette);
        if (persist) {
            write_theme_setting(settingsOverride.isEmpty() ? m_settingsFile : settingsOverride, selection);
        }
        for (int i = 0; i < 4; ++i) {
            if (!m_actions[i]) continue;
            const QSignalBlocker blocker(m_actions[i]);
            m_actions[i]->setChecked(m_actions[i]->data().toInt() == static_cast<int>(selection));
        }
        const ThemeTokens tokens = theme_tokens(m_resolved);
        const QPalette pal = build_palette(tokens);
        QApplication::setPalette(pal);
        qApp->setStyleSheet(build_stylesheet(tokens));
        const QWidgetList tops = QApplication::topLevelWidgets();
        for (QWidget* top : tops) {
            if (!top) continue;
            const QList<CanvasWidget*> canvases = top->findChildren<CanvasWidget*>();
            for (CanvasWidget* canvas : canvases) {
                if (canvas) canvas->setUiTheme(m_resolved);
            }
            top->update();
        }
        if (m_parent) {
            const QList<CanvasWidget*> canvases = m_parent->findChildren<CanvasWidget*>();
            for (CanvasWidget* canvas : canvases) {
                if (canvas) canvas->setUiTheme(m_resolved);
            }
            m_parent->update();
        }
    }

    void restoreFrom(const QSettings& settings) {
        QString value;
        if (settings.contains(QString::fromLatin1(kThemeKey))) {
            value = settings.value(QString::fromLatin1(kThemeKey)).toString();
        } else if (settings.contains(QString::fromLatin1(kLegacyThemeKey))) {
            value = settings.value(QString::fromLatin1(kLegacyThemeKey)).toString();
        }
        apply(theme_from_name(value.isEmpty() ? QStringLiteral("system") : value), false, QString());
    }

    void storeTo(QSettings& settings) const {
        settings.setValue(QString::fromLatin1(kThemeKey), theme_to_name(m_selection));
    }

    void cycle(bool persist) {
        UiTheme next = UiTheme::Light;
        switch (m_selection) {
            case UiTheme::Light: next = UiTheme::Dark; break;
            case UiTheme::Dark: next = UiTheme::NeutralGray; break;
            case UiTheme::NeutralGray: next = UiTheme::System; break;
            case UiTheme::System: next = UiTheme::Light; break;
        }
        apply(next, persist, QString());
    }

private:
    QWidget* m_parent = nullptr;
    QString m_settingsFile;
    QPalette m_systemPalette;
    UiTheme m_selection = UiTheme::System;
    ResolvedTheme m_resolved = ResolvedTheme::Light;
    QPointer<QMenu> m_menu;
    QPointer<QAction> m_actions[4];
};

QPointer<QObject> g_controller;

ThemeController* active_controller(const QWidget* parent) {
    Q_UNUSED(parent);
    return static_cast<ThemeController*>(g_controller.data());
}

bool run_theme_smoke(QWidget* parent, const QString& tempSettingsFile, QString* error) {
    auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };
    ThemeController* controller = active_controller(parent);
    if (!parent || !controller) return fail(QStringLiteral("theme controls were not installed"));
    const QMenu* themeMenu = parent->findChild<QMenu*>(QStringLiteral("nativeGuiThemeMenu"));
    if (!themeMenu || themeMenu->actions().size() < 4) {
        return fail(QStringLiteral("View Theme submenu is missing or incomplete"));
    }

    QPalette lightSystem;
    lightSystem.setColor(QPalette::Window, QColor(245, 246, 248));
    QPalette darkSystem;
    darkSystem.setColor(QPalette::Window, QColor(15, 17, 21));
    if (resolve_theme(UiTheme::System, lightSystem) != ResolvedTheme::Light
            || resolve_theme(UiTheme::System, darkSystem) != ResolvedTheme::Dark
            || resolve_theme(UiTheme::Light, darkSystem) != ResolvedTheme::Light
            || resolve_theme(UiTheme::Dark, lightSystem) != ResolvedTheme::Dark
            || resolve_theme(UiTheme::NeutralGray, darkSystem) != ResolvedTheme::NeutralGray) {
        return fail(QStringLiteral("theme resolution is incorrect"));
    }

    QFile::remove(tempSettingsFile);
    write_theme_setting(tempSettingsFile, UiTheme::Dark);
    if (read_theme_setting(tempSettingsFile) != UiTheme::Dark) {
        return fail(QStringLiteral("Dark theme setting did not persist to QSettings"));
    }
    write_theme_setting(tempSettingsFile, UiTheme::NeutralGray);
    if (read_theme_setting(tempSettingsFile) != UiTheme::NeutralGray) {
        return fail(QStringLiteral("Neutral Gray theme setting did not persist to QSettings"));
    }
    write_theme_setting(tempSettingsFile, UiTheme::System);
    if (read_theme_setting(tempSettingsFile) != UiTheme::System) {
        return fail(QStringLiteral("System theme setting did not persist to QSettings"));
    }
    {
        QSettings settings(tempSettingsFile, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/theme"), QStringLiteral("klingon"));
        settings.sync();
        if (read_theme_setting(tempSettingsFile) != UiTheme::System) {
            return fail(QStringLiteral("invalid theme setting did not fall back to System"));
        }
        settings.remove(QStringLiteral("native-gui/theme"));
        settings.setValue(QStringLiteral("ui/theme"), QStringLiteral("dark"));
        settings.sync();
        if (read_theme_setting(tempSettingsFile) != UiTheme::Dark) {
            return fail(QStringLiteral("legacy ui/theme setting was not migrated"));
        }
    }
    QFile::remove(tempSettingsFile);

    const UiTheme original = controller->selection();
    auto verify_mode = [&](UiTheme mode, ResolvedTheme expected, QString* modeError) {
        set_theme_for_test(parent, mode);
        if (current_theme_selection(parent) != mode || current_resolved_theme(parent) != expected) {
            *modeError = QStringLiteral("selected/resolved theme mismatch");
            return false;
        }
        const ThemeTokens tokens = theme_tokens(expected);
        if (tokens.accent.blue() <= tokens.accent.red()) {
            *modeError = QStringLiteral("theme accent is not primary blue");
            return false;
        }
        const QPalette appPalette = qApp->palette();
        if (appPalette.color(QPalette::Window) != tokens.bg
                || appPalette.color(QPalette::Text) != tokens.text
                || appPalette.color(QPalette::Highlight) != tokens.accent
                || appPalette.color(QPalette::Disabled, QPalette::Text) != tokens.textFaint
                || appPalette.color(QPalette::Disabled, QPalette::Text) == appPalette.color(QPalette::Text)) {
            *modeError = QStringLiteral("application palette did not change to theme tokens");
            return false;
        }
        if (parent->palette().color(QPalette::Window) != tokens.bg) {
            *modeError = QStringLiteral("window palette did not inherit theme tokens");
            return false;
        }
        if (QDialog* dialog = parent->findChild<QDialog*>()) {
            if (dialog->palette().color(QPalette::Window) != tokens.bg) {
                *modeError = QStringLiteral("dialog palette did not inherit theme tokens");
                return false;
            }
        } else {
            *modeError = QStringLiteral("no dialog was available for palette verification");
            return false;
        }
        CanvasWidget* canvas = parent->findChild<CanvasWidget*>();
        if (!canvas || canvas->uiTheme() != expected) {
            *modeError = QStringLiteral("canvas theme did not update");
            return false;
        }
        const QString css = qApp->styleSheet();
        if (!css.contains(tokens.accent.name()) || !css.contains(tokens.controlDisabled.name())
                || !css.contains(QStringLiteral("QPushButton#primary:disabled"))
                || !css.contains(QStringLiteral("QLabel#mutedLabel"))) {
            *modeError = QStringLiteral("theme stylesheet did not apply accent/disabled/muted tokens");
            return false;
        }
        return true;
    };

    QString modeError;
    if (!verify_mode(UiTheme::Light, ResolvedTheme::Light, &modeError)
            || !verify_mode(UiTheme::Dark, ResolvedTheme::Dark, &modeError)
            || !verify_mode(UiTheme::NeutralGray, ResolvedTheme::NeutralGray, &modeError)) {
        set_theme_for_test(parent, original);
        return fail(modeError);
    }
    const ThemeTokens light = theme_tokens(ResolvedTheme::Light);
    const ThemeTokens dark = theme_tokens(ResolvedTheme::Dark);
    const ThemeTokens gray = theme_tokens(ResolvedTheme::NeutralGray);
    if (light.bg == dark.bg || light.bg == gray.bg || dark.bg == gray.bg
            || light.canvas == dark.canvas || light.canvas == gray.canvas || dark.canvas == gray.canvas) {
        return fail(QStringLiteral("Light/Dark/Neutral Gray tokens are not distinct"));
    }

    {
        QSettings settings(tempSettingsFile, QSettings::IniFormat);
        set_theme_for_test(parent, UiTheme::NeutralGray);
        store_theme_preference(parent, settings);
        settings.sync();
        if (settings.value(QStringLiteral("native-gui/theme")).toString() != QStringLiteral("gray")) {
            set_theme_for_test(parent, original);
            QFile::remove(tempSettingsFile);
            return fail(QStringLiteral("theme preference store did not write native-gui/theme"));
        }
        set_theme_for_test(parent, UiTheme::Light);
        restore_theme_preference(parent, settings);
        if (current_theme_selection(parent) != UiTheme::NeutralGray
                || current_resolved_theme(parent) != ResolvedTheme::NeutralGray) {
            set_theme_for_test(parent, original);
            QFile::remove(tempSettingsFile);
            return fail(QStringLiteral("theme preference restore did not reapply Neutral Gray"));
        }
    }
    QFile::remove(tempSettingsFile);

    set_theme_for_test(parent, UiTheme::System);
    const ResolvedTheme systemResolved = current_resolved_theme(parent);
    const ThemeTokens systemTokens = theme_tokens(systemResolved);
    if (qApp->palette().color(QPalette::Window) != systemTokens.bg) {
        set_theme_for_test(parent, original);
        return fail(QStringLiteral("System theme did not apply resolved palette"));
    }

    set_theme_for_test(parent, original);
    QFile::remove(tempSettingsFile);
    return true;
}

}  // namespace

UiTheme theme_from_name(const QString& name) {
    const QString normalized = name.trimmed().toLower();
    if (normalized == QStringLiteral("light")) return UiTheme::Light;
    if (normalized == QStringLiteral("dark")) return UiTheme::Dark;
    if (normalized == QStringLiteral("gray") || normalized == QStringLiteral("neutral_gray")
            || normalized == QStringLiteral("neutral-gray") || normalized == QStringLiteral("neutral gray")
            || normalized == QStringLiteral("neutralgray")) {
        return UiTheme::NeutralGray;
    }
    return UiTheme::System;
}

QString theme_to_name(UiTheme selection) {
    switch (selection) {
        case UiTheme::Light: return QStringLiteral("light");
        case UiTheme::Dark: return QStringLiteral("dark");
        case UiTheme::NeutralGray: return QStringLiteral("gray");
        case UiTheme::System: break;
    }
    return QStringLiteral("system");
}

QString resolved_theme_name(ResolvedTheme resolved) {
    switch (resolved) {
        case ResolvedTheme::Light: return QStringLiteral("light");
        case ResolvedTheme::NeutralGray: return QStringLiteral("gray");
        case ResolvedTheme::Dark: break;
    }
    return QStringLiteral("dark");
}

ThemeTokens theme_tokens(ResolvedTheme resolved) {
    switch (resolved) {
        case ResolvedTheme::Light: return light_tokens();
        case ResolvedTheme::Dark: return dark_tokens();
        case ResolvedTheme::NeutralGray: return gray_tokens();
    }
    return dark_tokens();
}

ResolvedTheme resolve_theme(UiTheme selection, const QPalette& systemPalette) {
    switch (selection) {
        case UiTheme::Light: return ResolvedTheme::Light;
        case UiTheme::Dark: return ResolvedTheme::Dark;
        case UiTheme::NeutralGray: return ResolvedTheme::NeutralGray;
        case UiTheme::System:
            return systemPalette.color(QPalette::Window).lightness() < 128
                ? ResolvedTheme::Dark : ResolvedTheme::Light;
    }
    return ResolvedTheme::Light;
}

UiTheme read_theme_setting(const QString& settingsFile) {
    const QString value = settings_theme_string(settingsFile);
    return value.trimmed().isEmpty() ? UiTheme::System : theme_from_name(value);
}

void write_theme_setting(const QString& settingsFile, UiTheme selection) {
    std::unique_ptr<QSettings> settings;
    if (!settingsFile.isEmpty()) {
        settings = std::make_unique<QSettings>(settingsFile, QSettings::IniFormat);
    } else {
        settings = std::make_unique<QSettings>();
    }
    settings->setValue(QString::fromLatin1(kThemeKey), theme_to_name(selection));
    settings->sync();
}

void install_theme_controls(QWidget* parent, QMenu* menu, const QString& settingsFile) {
    if (!parent || !menu || !g_controller.isNull()) return;
    auto* controller = new ThemeController(parent, settingsFile);
    g_controller = controller;
    controller->addToMenu(menu);
}

void restore_theme_preference(QWidget* parent, const QSettings& settings) {
    ThemeController* controller = active_controller(parent);
    if (controller) controller->restoreFrom(settings);
}

void store_theme_preference(const QWidget* parent, QSettings& settings) {
    const ThemeController* controller = active_controller(parent);
    if (controller) controller->storeTo(settings);
}

void cycle_theme(QWidget* parent) {
    if (ThemeController* controller = active_controller(parent)) controller->cycle(true);
}

UiTheme current_theme_selection(const QWidget* parent) {
    const ThemeController* controller = active_controller(parent);
    return controller ? controller->selection() : UiTheme::System;
}

ResolvedTheme current_resolved_theme(const QWidget* parent) {
    const ThemeController* controller = active_controller(parent);
    return controller ? controller->resolved() : ResolvedTheme::Light;
}

void set_theme_for_test(QWidget* parent, UiTheme selection) {
    if (ThemeController* controller = active_controller(parent)) {
        controller->apply(selection, false, QString());
    }
}

bool run_theme_smoke_or_exit(QWidget* parent, const QString& tempSettingsFile) {
    QString error;
    const bool ok = run_theme_smoke(parent, tempSettingsFile, &error);
    QFile::remove(tempSettingsFile);
    if (!ok) {
        std::fprintf(stderr, "smoke: theme failed: %s\n", qPrintable(error));
        std::fflush(stderr);
        QCoreApplication::exit(2);
        return false;
    }
    return true;
}

}  // namespace openfocus::native_gui
