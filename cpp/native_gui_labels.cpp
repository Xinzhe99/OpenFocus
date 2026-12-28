#include "native_gui_labels.hpp"

#include "native_gui_annotation.hpp"
#include "native_gui_annotation_macros.hpp"
#include "native_gui_batch.hpp"
#include "native_gui_canvas.hpp"
#include "native_gui_i18n.hpp"
#include "openfocus_c_api.h"

#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDialog>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFontMetricsF>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPainter>
#include <QPlainTextEdit>
#include <QPointer>
#include <QPushButton>
#include <QSet>
#include <QSettings>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace openfocus::native_gui {

namespace {

constexpr int kMaxLabelTextLength = 4096;
constexpr int kMaxLabelFontFamily = 256;
constexpr int kMaxLabels = 256;

void set_error(QString* error, const QString& message) {
    if (error) *error = message;
}

QJsonArray color_json(const QColor& color) {
    return QJsonArray{color.red(), color.green(), color.blue()};
}

QString color_text(const QColor& color) {
    return color.name(QColor::HexRgb);
}

bool parse_color_text(const QString& text, QColor* out) {
    if (!out) return false;
    const QColor color(text.trimmed());
    if (!color.isValid()) return false;
    *out = QColor(color.red(), color.green(), color.blue());
    return true;
}

bool read_json_int(const QJsonObject& object, const QString& key, int fallback,
                   int minimum, int maximum, int* out, QString* error) {
    *out = fallback;
    if (!object.contains(key)) return true;
    const QJsonValue value = object.value(key);
    const double number = value.toDouble();
    if (!value.isDouble() || !std::isfinite(number) || std::floor(number) != number
            || number < static_cast<double>(minimum) || number > static_cast<double>(maximum)) {
        set_error(error, QStringLiteral("Label field '%1' must be an integer in %2..%3.")
                             .arg(key).arg(minimum).arg(maximum));
        return false;
    }
    *out = static_cast<int>(number);
    return true;
}

bool read_json_bool(const QJsonObject& object, const QString& key, bool fallback,
                    bool* out, QString* error) {
    *out = fallback;
    if (!object.contains(key)) return true;
    const QJsonValue value = object.value(key);
    if (!value.isBool()) {
        set_error(error, QStringLiteral("Label field '%1' must be a boolean.").arg(key));
        return false;
    }
    *out = value.toBool();
    return true;
}

bool read_json_string(const QJsonObject& object, const QString& key, const QString& fallback,
                      int maxLength, QString* out, QString* error) {
    *out = fallback;
    if (!object.contains(key)) return true;
    const QJsonValue value = object.value(key);
    if (!value.isString() || value.toString().size() > maxLength) {
        set_error(error, QStringLiteral("Label field '%1' must be a string of at most %2 characters.")
                             .arg(key).arg(maxLength));
        return false;
    }
    *out = value.toString();
    return true;
}

bool read_json_color(const QJsonObject& object, const QString& key, const QColor& fallback,
                     QColor* out, QString* error) {
    *out = fallback;
    if (!object.contains(key)) return true;
    const QJsonValue value = object.value(key);
    if (!value.isArray() || value.toArray().size() != 3) {
        set_error(error, QStringLiteral("Label field '%1' must be an [r,g,b] array.").arg(key));
        return false;
    }
    const QJsonArray array = value.toArray();
    int channels[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        const QJsonValue channel = array.at(i);
        const double number = channel.toDouble();
        if (!channel.isDouble() || !std::isfinite(number) || std::floor(number) != number
                || number < 0.0 || number > 255.0) {
            set_error(error, QStringLiteral("Label field '%1' channels must be integers 0..255.").arg(key));
            return false;
        }
        channels[i] = static_cast<int>(number);
    }
    *out = QColor(channels[0], channels[1], channels[2]);
    return true;
}

bool template_has_context_macro(const QString& text) {
    for (const QString& name : annotation_macro_tokens()) {
        if (name == QStringLiteral("value")) continue;
        if (text.contains(QStringLiteral("{") + name + QStringLiteral("}"))) return true;
    }
    return false;
}

bool validate_template_text(const QString& text, const QString& field, QString* error) {
    if (text.size() > kMaxLabelTextLength) {
        set_error(error, QStringLiteral("Label field '%1' is too long.").arg(field));
        return false;
    }
    for (int i = 0; i < text.size();) {
        const QChar ch = text.at(i);
        if (ch == QLatin1Char('{')) {
            const qsizetype close = text.indexOf(QLatin1Char('}'), i + 1);
            const QString name = close > i ? text.mid(i + 1, close - i - 1) : QString();
            if (close <= i || !annotation_macro_token_exact(name)) {
                set_error(error, QStringLiteral(
                    "Unsupported label macro in '%1'; native labels support literal text, {value}, "
                    "and the bounded EXIF/file macro subset.").arg(field));
                return false;
            }
            i = close + 1;
        } else if (ch == QLatin1Char('}')) {
            set_error(error, QStringLiteral(
                "Unsupported label macro in '%1'; native labels support literal text, {value}, "
                "and the bounded EXIF/file macro subset.").arg(field));
            return false;
        } else {
            ++i;
        }
    }
    return true;
}

bool parse_label_object(const QJsonObject& object, int index, LabelSpec* out,
                        QString* error) {
    static const QStringList kAllowed = {
        QStringLiteral("label_id"), QStringLiteral("enabled"), QStringLiteral("target"),
        QStringLiteral("target_stack"), QStringLiteral("format"), QStringLiteral("starting_value"),
        QStringLiteral("interval"), QStringLiteral("x_location"), QStringLiteral("y_location"),
        QStringLiteral("font_size"), QStringLiteral("font_family"), QStringLiteral("text"),
        QStringLiteral("range"), QStringLiteral("frame_ids"), QStringLiteral("output_id"),
        QStringLiteral("transparent_bg"), QStringLiteral("bg_color"), QStringLiteral("font_color"),
        QStringLiteral("extract_time_from_filename"),
    };
    for (auto it = object.begin(); it != object.end(); ++it) {
        if (!kAllowed.contains(it.key())) {
            set_error(error, QStringLiteral("Unsupported label field: %1").arg(it.key()));
            return false;
        }
    }
    LabelSpec spec;
    QString id;
    if (!read_json_string(object, QStringLiteral("label_id"), QString(), 256, &id, error)) return false;
    if (id.trimmed().isEmpty()) id = QStringLiteral("label-%1").arg(index + 1);
    spec.id = id;
    if (!read_json_bool(object, QStringLiteral("enabled"), true, &spec.enabled, error)) return false;

    const bool hasTargetStack = object.contains(QStringLiteral("target_stack"));
    int targetStack = 1;
    if (hasTargetStack
            && !read_json_int(object, QStringLiteral("target_stack"), 1, 0, 1, &targetStack, error)) {
        return false;
    }
    if (object.contains(QStringLiteral("target"))) {
        const QJsonValue value = object.value(QStringLiteral("target"));
        if (!value.isString()) {
            set_error(error, QStringLiteral("Label field 'target' must be a string."));
            return false;
        }
        const QString target = value.toString().trimmed().toLower();
        if (target == QStringLiteral("input") || target == QStringLiteral("source")) {
            spec.target = LabelTarget::Input;
        } else if (target == QStringLiteral("output") || target == QStringLiteral("result")
                || target == QStringLiteral("fusion")) {
            spec.target = LabelTarget::Output;
        } else {
            set_error(error, QStringLiteral(
                "Unsupported label target '%1'; native GUI supports output and input labels only.")
                .arg(value.toString()));
            return false;
        }
    } else {
        // Preserve legacy native output labels (missing target defaults to output)
        // while mapping Python's target_stack=0 legacy input slot to input.
        spec.target = (hasTargetStack && targetStack == 0) ? LabelTarget::Input : LabelTarget::Output;
    }
    const int expectedStack = spec.target == LabelTarget::Input ? 0 : 1;
    if (hasTargetStack && targetStack != expectedStack) {
        set_error(error, QStringLiteral("Unsupported label target_stack %1 for target '%2'; expected %3.")
                             .arg(targetStack)
                             .arg(spec.target == LabelTarget::Input ? QStringLiteral("input")
                                                                    : QStringLiteral("output"))
                             .arg(expectedStack));
        return false;
    }
    if (!read_json_string(object, QStringLiteral("format"), QStringLiteral("{value}"),
                          kMaxLabelTextLength, &spec.format, error)) return false;
    if (!read_json_string(object, QStringLiteral("text"), QString(), kMaxLabelTextLength,
                          &spec.text, error)) return false;
    if (!validate_template_text(spec.format, QStringLiteral("format"), error)
            || !validate_template_text(spec.text, QStringLiteral("text"), error)) {
        return false;
    }
    if (!read_json_int(object, QStringLiteral("starting_value"), 1, -10000000, 10000000,
                       &spec.startingValue, error)) return false;
    if (!read_json_int(object, QStringLiteral("interval"), 1, -10000000, 10000000,
                       &spec.interval, error)) return false;
    if (!read_json_int(object, QStringLiteral("x_location"), 20, -100000, 100000,
                       &spec.xLocation, error)) return false;
    if (!read_json_int(object, QStringLiteral("y_location"), 80, -100000, 100000,
                       &spec.yLocation, error)) return false;
    if (!read_json_int(object, QStringLiteral("font_size"), 80, 1, 4096,
                       &spec.fontSize, error)) return false;
    if (!read_json_string(object, QStringLiteral("font_family"), QStringLiteral("Arial"),
                          kMaxLabelFontFamily, &spec.fontFamily, error)) return false;
    if (spec.fontFamily.trimmed().isEmpty()) spec.fontFamily = QStringLiteral("Arial");

    if (object.contains(QStringLiteral("range"))) {
        const QJsonValue value = object.value(QStringLiteral("range"));
        if (!value.isString()) {
            set_error(error, QStringLiteral("Label field 'range' must be a string."));
            return false;
        }
        const QString range = value.toString().trimmed();
        if (!range.isEmpty() && range.compare(QStringLiteral("All"), Qt::CaseInsensitive) != 0) {
            set_error(error, QStringLiteral("Unsupported label range '%1'; native GUI supports All only.")
                                 .arg(value.toString()));
            return false;
        }
    }
    if (object.contains(QStringLiteral("frame_ids"))) {
        const QJsonValue value = object.value(QStringLiteral("frame_ids"));
        if (!(value.isNull() || (value.isArray() && value.toArray().isEmpty()))) {
            set_error(error, QStringLiteral("Unsupported label frame_ids; native GUI labels apply to all output frames only."));
            return false;
        }
    }
    if (object.contains(QStringLiteral("output_id"))) {
        const QJsonValue value = object.value(QStringLiteral("output_id"));
        if (!value.isString() || !value.toString().isEmpty()) {
            set_error(error, QStringLiteral("Unsupported label output_id; per-output labels are not supported."));
            return false;
        }
    }
    if (!read_json_bool(object, QStringLiteral("transparent_bg"), true,
                        &spec.transparentBg, error)) return false;
    if (!read_json_color(object, QStringLiteral("bg_color"), QColor(0, 0, 0),
                         &spec.bgColor, error)) return false;
    if (!read_json_color(object, QStringLiteral("font_color"), QColor(255, 255, 255),
                         &spec.fontColor, error)) return false;
    if (!read_json_bool(object, QStringLiteral("extract_time_from_filename"), true,
                        &spec.extractTimeFromFilename, error)) return false;
    *out = spec;
    return true;
}

#ifndef OPENFOCUS_LABELS_PROJECT_ONLY
LabelSpec normalized_spec(const LabelSpec& input, int index) {
    LabelSpec spec = input;
    if (spec.id.trimmed().isEmpty()) spec.id = QStringLiteral("label-%1").arg(index + 1);
    spec.format = spec.format.left(kMaxLabelTextLength);
    spec.text = spec.text.left(kMaxLabelTextLength);
    spec.startingValue = std::clamp(spec.startingValue, -10000000, 10000000);
    spec.interval = std::clamp(spec.interval, -10000000, 10000000);
    spec.xLocation = std::clamp(spec.xLocation, -100000, 100000);
    spec.yLocation = std::clamp(spec.yLocation, -100000, 100000);
    spec.fontSize = std::clamp(spec.fontSize, 1, 4096);
    if (spec.fontFamily.trimmed().isEmpty()) spec.fontFamily = QStringLiteral("Arial");
    if (!spec.bgColor.isValid()) spec.bgColor = QColor(0, 0, 0);
    if (!spec.fontColor.isValid()) spec.fontColor = QColor(255, 255, 255);
    spec.bgColor = QColor(spec.bgColor.red(), spec.bgColor.green(), spec.bgColor.blue());
    spec.fontColor = QColor(spec.fontColor.red(), spec.fontColor.green(), spec.fontColor.blue());
    return spec;
}

LabelsSettings normalized_settings(const LabelsSettings& input) {
    LabelsSettings out;
    for (int i = 0; i < input.labels.size(); ++i) {
        out.labels.append(normalized_spec(input.labels.at(i), i));
    }
    return out;
}

bool target_labels_active(const LabelsSettings& settings, LabelTarget target) {
    for (const LabelSpec& label : normalized_settings(settings).labels) {
        if (label.enabled && label.target == target
                && !label_text_for(label).trimmed().isEmpty()) {
            return true;
        }
    }
    return false;
}

void paint_target_labels_overlay(
    QPainter& painter,
    const QRectF& targetRect,
    const LabelsSettings& settings,
    LabelTarget target,
    int logicalWidth,
    int logicalHeight,
    int frameIndex) {
    if (!target_labels_active(settings, target) || targetRect.width() <= 0.0
            || targetRect.height() <= 0.0) return;
    painter.save();
    if (logicalWidth > 0 && logicalHeight > 0
            && (std::abs(targetRect.width() - logicalWidth) > 0.5
                || std::abs(targetRect.height() - logicalHeight) > 0.5)) {
        painter.setClipRect(targetRect, Qt::IntersectClip);
        painter.translate(targetRect.topLeft());
        painter.scale(targetRect.width() / static_cast<double>(logicalWidth),
                      targetRect.height() / static_cast<double>(logicalHeight));
    } else {
        painter.setClipRect(targetRect, Qt::IntersectClip);
        painter.translate(targetRect.topLeft());
    }
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);
    for (const LabelSpec& label : normalized_settings(settings).labels) {
        if (!label.enabled || label.target != target) continue;
        const QString text = label_text_for(label, frameIndex);
        if (text.isEmpty()) continue;
        QFont font(label.fontFamily);
        font.setPixelSize(std::max(1, label.fontSize));
        const QFontMetricsF metrics(font);
        const QStringList lines = text.split(QLatin1Char('\n'));
        double textWidth = 0.0;
        for (const QString& line : lines) textWidth = std::max(textWidth, metrics.horizontalAdvance(line));
        const double lineHeight = metrics.height();
        const double textHeight = std::max(1.0, lineHeight * lines.size());
        const double x = static_cast<double>(label.xLocation);
        const double top = static_cast<double>(label.yLocation) - textHeight;
        if (!label.transparentBg) {
            const double pad = std::max(3.0, static_cast<double>(label.fontSize) / 10.0);
            painter.fillRect(QRectF(x - pad, top - pad, textWidth + pad * 2.0, textHeight + pad * 2.0),
                             label.bgColor);
        }
        painter.setFont(font);
        painter.setPen(label.fontColor);
        for (int i = 0; i < lines.size(); ++i) {
            const double baseline = top + i * lineHeight + metrics.ascent();
            painter.drawText(QPointF(x, baseline), lines.at(i));
        }
    }
    painter.restore();
}

void apply_to_canvas(QWidget* parent, const LabelsSettings& settings) {
    if (!parent) return;
    if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
        canvas->setLabelsSettings(settings);
        canvas->update();
    }
}

class LabelDialog final : public QDialog {
public:
    using PreviewCallback = std::function<void(const LabelsSettings&)>;
    using ApplyCallback = std::function<void(const LabelsSettings&)>;

    explicit LabelDialog(QWidget* parent) : QDialog(parent) {
        setWindowTitle(translate_text(QStringLiteral("Labels")));
        setModal(false);
        setMinimumWidth(540);
        auto* layout = new QVBoxLayout(this);
        m_list = new QListWidget(this);
        m_list->setObjectName(QStringLiteral("labelsList"));
        m_list->setMinimumHeight(130);
        layout->addWidget(m_list);
        auto* listButtons = new QHBoxLayout();
        m_add = new QPushButton(translate_text(QStringLiteral("Add")), this);
        m_add->setObjectName(QStringLiteral("labelsAdd"));
        connect(m_add, &QPushButton::clicked, this, [this]() { addLabel(); });
        listButtons->addWidget(m_add);
        m_remove = new QPushButton(translate_text(QStringLiteral("Remove")), this);
        m_remove->setObjectName(QStringLiteral("labelsRemove"));
        connect(m_remove, &QPushButton::clicked, this, [this]() { removeLabel(); });
        listButtons->addWidget(m_remove);
        listButtons->addStretch(1);
        layout->addLayout(listButtons);

        auto* form = new QFormLayout();
        m_enabled = new QCheckBox(translate_text(QStringLiteral("Enabled")), this);
        form->addRow(QString(), m_enabled);
        m_target = new QComboBox(this);
        m_target->setObjectName(QStringLiteral("labelsTarget"));
        m_target->addItem(translate_text(QStringLiteral("Output")));
        m_target->addItem(translate_text(QStringLiteral("Input")));
        form->addRow(translate_text(QStringLiteral("Target")), m_target);
        m_format = new QPlainTextEdit(this);
        m_format->setObjectName(QStringLiteral("labelsFormat"));
        m_format->setMaximumHeight(64);
        m_format->setToolTip(translate_text(QStringLiteral("Label text with optional {value} placeholder.")));
        form->addRow(translate_text(QStringLiteral("Format")), m_format);
        m_text = new QPlainTextEdit(this);
        m_text->setObjectName(QStringLiteral("labelsText"));
        m_text->setMaximumHeight(48);
        m_text->setToolTip(translate_text(QStringLiteral("Fallback literal text when Format is empty.")));
        form->addRow(translate_text(QStringLiteral("Text")), m_text);
        m_starting = spin(-10000000, 10000000, 1, translate_text(QStringLiteral("Starting value")));
        m_interval = spin(-10000000, 10000000, 1, translate_text(QStringLiteral("Interval")));
        m_x = spin(-100000, 100000, 20, translate_text(QStringLiteral("X")));
        m_y = spin(-100000, 100000, 80, translate_text(QStringLiteral("Y")));
        m_fontSize = spin(1, 4096, 80, translate_text(QStringLiteral("Font size (px)")));
        m_fontFamily = new QLineEdit(this);
        m_fontFamily->setObjectName(QStringLiteral("labelsFontFamily"));
        m_fontFamily->setText(QStringLiteral("Arial"));
        form->addRow(translate_text(QStringLiteral("Font family")), m_fontFamily);
        m_fontColor = new QLineEdit(this);
        m_fontColor->setObjectName(QStringLiteral("labelsFontColor"));
        m_fontColor->setText(QStringLiteral("#ffffff"));
        form->addRow(translate_text(QStringLiteral("Font color")), m_fontColor);
        m_transparent = new QCheckBox(translate_text(QStringLiteral("Transparent background")), this);
        form->addRow(QString(), m_transparent);
        m_bgColor = new QLineEdit(this);
        m_bgColor->setObjectName(QStringLiteral("labelsBgColor"));
        m_bgColor->setText(QStringLiteral("#000000"));
        form->addRow(translate_text(QStringLiteral("Background color")), m_bgColor);
        layout->addLayout(form);
        m_status = new QLabel(this);
        layout->addWidget(m_status);

        auto* buttons = new QHBoxLayout();
        auto* reset = new QPushButton(translate_text(QStringLiteral("Reset")), this);
        connect(reset, &QPushButton::clicked, this, [this]() {
            m_working.labels.clear();
            rebuildList(-1);
            setFieldsEnabled(false);
            emitPreview();
        });
        buttons->addWidget(reset);
        buttons->addStretch(1);
        auto* cancel = new QPushButton(translate_text(QStringLiteral("Cancel")), this);
        connect(cancel, &QPushButton::clicked, this, [this]() { reject(); });
        buttons->addWidget(cancel);
        m_apply = new QPushButton(translate_text(QStringLiteral("Apply")), this);
        m_apply->setObjectName(QStringLiteral("primary"));
        connect(m_apply, &QPushButton::clicked, this, [this]() {
            if (!m_valid) return;
            if (m_applyCallback) m_applyCallback(normalized_settings(m_working));
            accept();
        });
        buttons->addWidget(m_apply);
        layout->addLayout(buttons);

        connect(m_list, &QListWidget::currentRowChanged, this, [this](int row) {
            if (m_loading || row < 0) return;
            loadFields(row);
        });
        connect(m_enabled, &QCheckBox::toggled, this, [this](bool) { commitFields(); });
        connect(m_target, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { commitFields(); });
        connect(m_format, &QPlainTextEdit::textChanged, this, [this]() { commitFields(); });
        connect(m_text, &QPlainTextEdit::textChanged, this, [this]() { commitFields(); });
        for (QSpinBox* spinBox : {m_starting, m_interval, m_x, m_y, m_fontSize}) {
            connect(spinBox, QOverload<int>::of(&QSpinBox::valueChanged), this,
                    [this](int) { commitFields(); });
        }
        connect(m_fontFamily, &QLineEdit::textChanged, this, [this](const QString&) { commitFields(); });
        connect(m_fontColor, &QLineEdit::textChanged, this, [this](const QString&) { commitFields(); });
        connect(m_bgColor, &QLineEdit::textChanged, this, [this](const QString&) { commitFields(); });
        connect(m_transparent, &QCheckBox::toggled, this, [this](bool) { commitFields(); });
    }

    void setCallbacks(PreviewCallback onPreview, ApplyCallback onApply) {
        m_onPreview = std::move(onPreview);
        m_applyCallback = std::move(onApply);
    }

    void syncFrom(const LabelsSettings& applied) {
        m_working = normalized_settings(applied);
        rebuildList(0);
    }

private:
    QSpinBox* spin(int minimum, int maximum, int value, const QString& tip) {
        auto* box = new QSpinBox(this);
        box->setRange(minimum, maximum);
        box->setValue(value);
        box->setToolTip(tip);
        return box;
    }

    void setFieldsEnabled(bool enabled) {
        for (QWidget* widget : {static_cast<QWidget*>(m_enabled), static_cast<QWidget*>(m_target),
                                static_cast<QWidget*>(m_format),
                                static_cast<QWidget*>(m_text), static_cast<QWidget*>(m_starting),
                                static_cast<QWidget*>(m_interval), static_cast<QWidget*>(m_x),
                                static_cast<QWidget*>(m_y), static_cast<QWidget*>(m_fontSize),
                                static_cast<QWidget*>(m_fontFamily), static_cast<QWidget*>(m_fontColor),
                                static_cast<QWidget*>(m_transparent), static_cast<QWidget*>(m_bgColor)}) {
            widget->setEnabled(enabled);
        }
        m_remove->setEnabled(enabled && !m_working.labels.isEmpty());
        m_add->setEnabled(m_working.labels.size() < kMaxLabels);
    }

    void setFieldsValid(bool valid) {
        m_valid = valid;
        if (m_apply) m_apply->setEnabled(valid);
    }

    QString summary(const LabelSpec& spec) const {
        QString text = label_text_for(spec).simplified();
        if (text.isEmpty()) text = QStringLiteral("(empty)");
        const QString target = spec.target == LabelTarget::Input
            ? translate_text(QStringLiteral("Input"))
            : translate_text(QStringLiteral("Output"));
        return QStringLiteral("%1 %2 %3")
            .arg(spec.enabled ? QStringLiteral("[x]") : QStringLiteral("[ ]"), target, text);
    }

    void rebuildList(int selectRow) {
        m_loading = true;
        m_list->clear();
        for (const LabelSpec& spec : m_working.labels) {
            auto* item = new QListWidgetItem(summary(spec), m_list);
            item->setData(Qt::UserRole, spec.id);
        }
        if (!m_working.labels.isEmpty()) {
            const int row = std::clamp(selectRow, 0, static_cast<int>(m_working.labels.size()) - 1);
            m_list->setCurrentRow(row);
            loadFields(row);
        } else {
            setFieldsEnabled(false);
            setFieldsValid(true);
            m_status->clear();
        }
        m_loading = false;
    }

    void loadFields(int row) {
        if (row < 0 || row >= m_working.labels.size()) return;
        const bool previous = m_loading;
        m_loading = true;
        const LabelSpec& spec = m_working.labels.at(row);
        const QSignalBlocker b1(m_enabled), b2(m_target), b3(m_format), b4(m_text), b5(m_starting),
            b6(m_interval), b7(m_x), b8(m_y), b9(m_fontSize), b10(m_fontFamily),
            b11(m_fontColor), b12(m_transparent), b13(m_bgColor);
        m_enabled->setChecked(spec.enabled);
        m_target->setCurrentIndex(spec.target == LabelTarget::Input ? 1 : 0);
        m_format->setPlainText(spec.format);
        m_text->setPlainText(spec.text);
        m_starting->setValue(spec.startingValue);
        m_interval->setValue(spec.interval);
        m_x->setValue(spec.xLocation);
        m_y->setValue(spec.yLocation);
        m_fontSize->setValue(spec.fontSize);
        m_fontFamily->setText(spec.fontFamily);
        m_fontColor->setText(color_text(spec.fontColor));
        m_transparent->setChecked(spec.transparentBg);
        m_bgColor->setText(color_text(spec.bgColor));
        setFieldsEnabled(true);
        setFieldsValid(true);
        m_status->clear();
        m_loading = previous;
    }

    void commitFields() {
        if (m_loading) return;
        const int row = m_list->currentRow();
        if (row < 0 || row >= m_working.labels.size()) return;
        LabelSpec spec = m_working.labels.at(row);
        spec.enabled = m_enabled->isChecked();
        spec.target = m_target->currentIndex() == 1 ? LabelTarget::Input : LabelTarget::Output;
        spec.format = m_format->toPlainText();
        spec.text = m_text->toPlainText();
        spec.startingValue = m_starting->value();
        spec.interval = m_interval->value();
        spec.xLocation = m_x->value();
        spec.yLocation = m_y->value();
        spec.fontSize = m_fontSize->value();
        spec.fontFamily = m_fontFamily->text();
        QColor fontColor;
        QColor bgColor;
        if (!parse_color_text(m_fontColor->text(), &fontColor)) {
            m_status->setText(translate_text(QStringLiteral("Invalid font color; use #rrggbb.")));
            setFieldsValid(false);
            return;
        }
        if (!parse_color_text(m_bgColor->text(), &bgColor)) {
            m_status->setText(translate_text(QStringLiteral("Invalid background color; use #rrggbb.")));
            setFieldsValid(false);
            return;
        }
        QString error;
        if (!validate_template_text(spec.format, QStringLiteral("format"), &error)
                || !validate_template_text(spec.text, QStringLiteral("text"), &error)) {
            m_status->setText(error);
            setFieldsValid(false);
            return;
        }
        if (spec.fontFamily.size() > kMaxLabelFontFamily) {
            m_status->setText(QStringLiteral("Label field 'font_family' must be a string of at most %1 characters.")
                                  .arg(kMaxLabelFontFamily));
            setFieldsValid(false);
            return;
        }
        spec.fontColor = fontColor;
        spec.bgColor = bgColor;
        spec.transparentBg = m_transparent->isChecked();
        m_working.labels[row] = normalized_spec(spec, row);
        const bool previous = m_loading;
        m_loading = true;
        if (QListWidgetItem* item = m_list->item(row)) item->setText(summary(m_working.labels.at(row)));
        m_loading = previous;
        setFieldsValid(true);
        m_status->clear();
        emitPreview();
    }

    void emitPreview() {
        if (m_onPreview) m_onPreview(normalized_settings(m_working));
    }

    void addLabel() {
        if (m_working.labels.size() >= kMaxLabels) return;
        QString id = QStringLiteral("label-%1").arg(m_nextId++);
        while (std::any_of(m_working.labels.cbegin(), m_working.labels.cend(),
                           [&](const LabelSpec& s) { return s.id == id; })) {
            id = QStringLiteral("label-%1").arg(m_nextId++);
        }
        LabelSpec spec;
        spec.id = id;
        spec.startingValue = static_cast<int>(m_working.labels.size()) + 1;
        m_working.labels.append(spec);
        rebuildList(static_cast<int>(m_working.labels.size()) - 1);
        emitPreview();
    }

    void removeLabel() {
        const int row = m_list->currentRow();
        if (row < 0 || row >= m_working.labels.size()) return;
        m_working.labels.removeAt(row);
        rebuildList(std::min(row, static_cast<int>(m_working.labels.size()) - 1));
        emitPreview();
    }

    LabelsSettings m_working;
    QListWidget* m_list = nullptr;
    QPushButton* m_add = nullptr;
    QPushButton* m_remove = nullptr;
    QCheckBox* m_enabled = nullptr;
    QComboBox* m_target = nullptr;
    QPlainTextEdit* m_format = nullptr;
    QPlainTextEdit* m_text = nullptr;
    QSpinBox* m_starting = nullptr;
    QSpinBox* m_interval = nullptr;
    QSpinBox* m_x = nullptr;
    QSpinBox* m_y = nullptr;
    QSpinBox* m_fontSize = nullptr;
    QLineEdit* m_fontFamily = nullptr;
    QLineEdit* m_fontColor = nullptr;
    QCheckBox* m_transparent = nullptr;
    QLineEdit* m_bgColor = nullptr;
    QLabel* m_status = nullptr;
    QPushButton* m_apply = nullptr;
    PreviewCallback m_onPreview;
    ApplyCallback m_applyCallback;
    bool m_loading = false;
    bool m_valid = true;
    int m_nextId = 1;
};

class LabelController final : public QObject {
public:
    LabelController(QWidget* parent) : QObject(parent), m_parent(parent) {}

    void addToMenu(QMenu* menu) {
        if (!menu) return;
        auto* labelsAction = new QAction(translate_text(QStringLiteral("Labels...")), this);
        labelsAction->setObjectName(QStringLiteral("renderLabelsAction"));
        labelsAction->setToolTip(translate_text(QStringLiteral(
            "Add, edit, remove, enable, and style output and source-frame input text labels.")));
        connect(labelsAction, &QAction::triggered, this, [this]() { openDialog(); });
        menu->addAction(labelsAction);
        m_resetAction = new QAction(translate_text(QStringLiteral("Reset Labels")), this);
        connect(m_resetAction, &QAction::triggered, this, [this]() {
            setSettings(default_labels_settings());
        });
        menu->addAction(m_resetAction);
        updateResetAction();
    }

    LabelsSettings settings() const { return m_applied; }

    void setSettings(const LabelsSettings& settings) {
        m_applied = normalized_settings(settings);
        apply_to_canvas(m_parent, m_applied);
        updateResetAction();
    }

    void openDialog() {
        if (!m_dialog) {
            auto* dialog = new LabelDialog(m_parent);
            dialog->setCallbacks(
                [this](const LabelsSettings& value) { apply_to_canvas(m_parent, normalized_settings(value)); },
                [this](const LabelsSettings& value) { setSettings(value); });
            connect(dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
            connect(dialog, &QDialog::rejected, this, [this]() {
                apply_to_canvas(m_parent, m_applied);
            });
            m_dialog = dialog;
        }
        auto* dialog = static_cast<LabelDialog*>(m_dialog.data());
        dialog->syncFrom(m_applied);
        dialog->show();
        dialog->raise();
        dialog->activateWindow();
    }

private:
    void updateResetAction() {
        if (m_resetAction) {
            m_resetAction->setEnabled(!same_labels_settings(m_applied, default_labels_settings()));
        }
    }

    QWidget* m_parent = nullptr;
    LabelsSettings m_applied;
    QPointer<QDialog> m_dialog;
    QAction* m_resetAction = nullptr;
};

QPointer<LabelController> g_label_controller;

LabelController* active_controller() {
    return static_cast<LabelController*>(g_label_controller.data());
}

bool restore_labels_json(QWidget* parent, const QJsonObject& labels, QString* error) {
    LabelsSettings parsed;
    if (!parse_labels_project_json(labels, &parsed, error)) return false;
    set_labels_settings(parent, parsed);
    return true;
}

}  // namespace

LabelsSettings default_labels_settings() { return LabelsSettings{}; }

LabelsSettings normalized_labels_settings(const LabelsSettings& settings) {
    return normalized_settings(settings);
}

bool same_labels_settings(const LabelsSettings& a, const LabelsSettings& b) {
    const LabelsSettings left = normalized_settings(a);
    const LabelsSettings right = normalized_settings(b);
    if (left.labels.size() != right.labels.size()) return false;
    for (int i = 0; i < left.labels.size(); ++i) {
        const LabelSpec& l = left.labels.at(i);
        const LabelSpec& r = right.labels.at(i);
        if (l.id != r.id || l.enabled != r.enabled || l.target != r.target
                || l.format != r.format || l.text != r.text
                || l.startingValue != r.startingValue || l.interval != r.interval
                || l.xLocation != r.xLocation || l.yLocation != r.yLocation
                || l.fontSize != r.fontSize || l.fontFamily != r.fontFamily
                || l.transparentBg != r.transparentBg || l.bgColor != r.bgColor
                || l.fontColor != r.fontColor
                || l.extractTimeFromFilename != r.extractTimeFromFilename) {
            return false;
        }
    }
    return true;
}

QString label_text_for(const LabelSpec& label, int frameIndex) {
    QString fmt = label.format.trimmed();
    if (fmt.isEmpty()) fmt = label.text.trimmed();
    if (fmt.isEmpty()) return QString();
    const qint64 value = static_cast<qint64>(label.startingValue)
        + static_cast<qint64>(frameIndex) * static_cast<qint64>(label.interval);
    fmt.replace(QStringLiteral("{value}"), QString::number(value));
    return fmt.trimmed();
}

LabelsSettings resolved_labels_settings(const LabelsSettings& settings,
                                        const AnnotationMacroContext& context) {
    bool hasMacros = false;
    for (const LabelSpec& spec : settings.labels) {
        if (template_has_context_macro(spec.format) || template_has_context_macro(spec.text)) {
            hasMacros = true;
            break;
        }
    }
    if (!hasMacros) return settings;
    LabelsSettings resolved = settings;
    for (LabelSpec& spec : resolved.labels) {
        if (template_has_context_macro(spec.format)) {
            spec.format = annotation_expand_macro_text(spec.format, context, true,
                                                      spec.extractTimeFromFilename);
        }
        if (template_has_context_macro(spec.text)) {
            spec.text = annotation_expand_macro_text(spec.text, context, true,
                                                     spec.extractTimeFromFilename);
        }
    }
    return resolved;
}

LabelsSettings labels_resolved_snapshot(const QWidget* parent) {
    return resolved_labels_settings(labels_snapshot(parent), annotation_macro_context(parent));
}

bool labels_active(const LabelsSettings& settings) {
    return target_labels_active(settings, LabelTarget::Output);
}

bool input_labels_active(const LabelsSettings& settings) {
    return target_labels_active(settings, LabelTarget::Input);
}

QJsonObject labels_settings_to_project_json(const LabelsSettings& settings) {
    QJsonArray items;
    const LabelsSettings normalized = normalized_settings(settings);
    for (const LabelSpec& spec : normalized.labels) {
        const bool inputTarget = spec.target == LabelTarget::Input;
        items.append(QJsonObject{
            {QStringLiteral("label_id"), spec.id},
            {QStringLiteral("enabled"), spec.enabled},
            {QStringLiteral("target"), inputTarget ? QStringLiteral("input")
                                                   : QStringLiteral("output")},
            {QStringLiteral("target_stack"), inputTarget ? 0 : 1},
            {QStringLiteral("format"), spec.format},
            {QStringLiteral("starting_value"), spec.startingValue},
            {QStringLiteral("interval"), spec.interval},
            {QStringLiteral("x_location"), spec.xLocation},
            {QStringLiteral("y_location"), spec.yLocation},
            {QStringLiteral("font_size"), spec.fontSize},
            {QStringLiteral("font_family"), spec.fontFamily},
            {QStringLiteral("text"), spec.text},
            {QStringLiteral("range"), QStringLiteral("All")},
            {QStringLiteral("frame_ids"), QJsonValue::Null},
            {QStringLiteral("output_id"), QString()},
            {QStringLiteral("transparent_bg"), spec.transparentBg},
            {QStringLiteral("bg_color"), color_json(spec.bgColor)},
            {QStringLiteral("font_color"), color_json(spec.fontColor)},
            {QStringLiteral("extract_time_from_filename"), spec.extractTimeFromFilename},
        });
    }
    return QJsonObject{
        {QStringLiteral("version"), 2},
        {QStringLiteral("labels_v2"), items},
    };
}

#endif  // OPENFOCUS_LABELS_PROJECT_ONLY
#ifdef OPENFOCUS_LABELS_PROJECT_ONLY
}  // namespace
#endif

bool parse_labels_project_json(const QJsonObject& labels, LabelsSettings* out, QString* error) {
    if (error) error->clear();
    if (!out) return false;
    LabelsSettings parsed;
    for (auto it = labels.begin(); it != labels.end(); ++it) {
        if (it.key() != QStringLiteral("version") && it.key() != QStringLiteral("labels_v2")) {
            set_error(error, QStringLiteral("Unsupported label project field: %1").arg(it.key()));
            return false;
        }
    }
    if (labels.contains(QStringLiteral("version"))) {
        const QJsonValue version = labels.value(QStringLiteral("version"));
        const double number = version.toDouble();
        if (!version.isDouble() || !std::isfinite(number) || std::floor(number) != number
                || (number != 1.0 && number != 2.0)) {
            set_error(error, QStringLiteral("Unsupported labels_v2 project version."));
            return false;
        }
    }
    if (labels.contains(QStringLiteral("labels_v2"))) {
        const QJsonValue itemsValue = labels.value(QStringLiteral("labels_v2"));
        if (!itemsValue.isArray()) {
            set_error(error, QStringLiteral("Project labels_v2 must be an array."));
            return false;
        }
        const QJsonArray items = itemsValue.toArray();
        if (items.size() > kMaxLabels) {
            set_error(error, QStringLiteral("Project labels_v2 exceeds the maximum of %1 labels.").arg(kMaxLabels));
            return false;
        }
        QSet<QString> ids;
        for (int i = 0; i < items.size(); ++i) {
            if (!items.at(i).isObject()) {
                set_error(error, QStringLiteral("Project label %1 must be an object.").arg(i));
                return false;
            }
            LabelSpec spec;
            QString labelError;
            if (!parse_label_object(items.at(i).toObject(), i, &spec, &labelError)) {
                set_error(error, QStringLiteral("Label %1: %2").arg(i).arg(labelError));
                return false;
            }
            if (ids.contains(spec.id)) {
                set_error(error, QStringLiteral("Duplicate label_id: %1").arg(spec.id));
                return false;
            }
            ids.insert(spec.id);
            parsed.labels.append(spec);
        }
    }
    *out = parsed;
    return true;
}

bool validate_labels_project_guard(const QJsonObject& root, QString* error) {
    if (error) error->clear();
    if (!root.contains(QStringLiteral("labels"))) return true;
    const QJsonValue labelsValue = root.value(QStringLiteral("labels"));
    if (!labelsValue.isObject()) {
        set_error(error, QStringLiteral("Native GUI does not support non-object project labels."));
        return false;
    }
    LabelsSettings parsed;
    QString parseError;
    if (!parse_labels_project_json(labelsValue.toObject(), &parsed, &parseError)) {
        set_error(error, QStringLiteral("Native GUI does not support this label project configuration: ")
                             + parseError);
        return false;
    }
    return true;
}

#ifndef OPENFOCUS_LABELS_PROJECT_ONLY
void install_labels_controls(QWidget* parent, QMenu* menu) {
    if (!parent || !menu || !g_label_controller.isNull()) return;
    auto* controller = new LabelController(parent);
    controller->addToMenu(menu);
    g_label_controller = controller;
}

LabelsSettings labels_snapshot(const QWidget* parent) {
    Q_UNUSED(parent);
    const LabelController* controller = active_controller();
    return controller ? controller->settings() : default_labels_settings();
}

void set_labels_settings(QWidget* parent, const LabelsSettings& settings) {
    if (LabelController* controller = active_controller()) {
        controller->setSettings(settings);
    } else {
        apply_to_canvas(parent, normalized_settings(settings));
    }
}

QString labels_preference_string(const QWidget* parent) {
    return QString::fromUtf8(
        QJsonDocument(labels_settings_to_project_json(labels_snapshot(parent)))
            .toJson(QJsonDocument::Compact));
}

void restore_labels_preference(QWidget* parent, const QString& value) {
    if (value.trimmed().isEmpty()) return;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(value.toUtf8(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) return;
    LabelsSettings parsed;
    if (!parse_labels_project_json(doc.object(), &parsed)) return;
    set_labels_settings(parent, parsed);
}

QJsonObject labels_project_json(const QWidget* parent) {
    return labels_settings_to_project_json(labels_snapshot(parent));
}

bool restore_labels_project_settings(QWidget* parent, const QJsonObject& labels, QString* error) {
    LabelsSettings parsed;
    if (!parse_labels_project_json(labels, &parsed, error)) return false;
    set_labels_settings(parent, parsed);
    return true;
}


void paint_labels_overlay(
    QPainter& painter,
    const QRectF& targetRect,
    const LabelsSettings& settings,
    int logicalWidth,
    int logicalHeight) {
    paint_target_labels_overlay(painter, targetRect, settings, LabelTarget::Output,
                                logicalWidth, logicalHeight, 0);
}

void paint_input_labels_overlay(
    QPainter& painter,
    const QRectF& targetRect,
    const LabelsSettings& settings,
    int logicalWidth,
    int logicalHeight,
    int frameIndex) {
    paint_target_labels_overlay(painter, targetRect, settings, LabelTarget::Input,
                                logicalWidth, logicalHeight, frameIndex);
}

QImage apply_labels_overlay(QImage image, const LabelsSettings& settings) {
    if (image.isNull() || !labels_active(settings)) return image;
    if (image.format() != QImage::Format_ARGB32) {
        image = image.convertToFormat(QImage::Format_ARGB32);
    }
    image.detach();
    QPainter painter(&image);
    paint_labels_overlay(painter, QRectF(image.rect()), settings, image.width(), image.height());
    painter.end();
    return image;
}

bool run_labels_smoke_or_exit(
    QWidget* parent,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath) {
    LabelController* controller = active_controller();
    if (!controller || !exportFn) {
        std::fprintf(stderr, "smoke: labels controls were not installed\n");
        QCoreApplication::exit(2);
        return false;
    }
    const LabelsSettings original = controller->settings();
    auto fail = [&](const QString& message) {
        controller->setSettings(original);
        std::fprintf(stderr, "smoke: labels failed: %s\n", message.toUtf8().constData());
        QCoreApplication::exit(2);
        return false;
    };
    auto read_bytes = [](const QString& path) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) return QByteArray();
        return file.readAll();
    };
    auto image_differs = [](const QImage& a, const QImage& b) {
        if (a.isNull() || b.isNull() || a.size() != b.size()) return false;
        const QImage left = a.convertToFormat(QImage::Format_ARGB32);
        const QImage right = b.convertToFormat(QImage::Format_ARGB32);
        for (int y = 0; y < left.height(); ++y) {
            for (int x = 0; x < left.width(); ++x) {
                if (left.pixel(x, y) != right.pixel(x, y)) return true;
            }
        }
        return false;
    };
    const QStringList suffixes = {QStringLiteral("png"), QStringLiteral("tif")};
    auto cleanup = [&]() {
        for (const QString& suffix : suffixes) {
            QFile::remove(basePath + QStringLiteral(".off.") + suffix);
            QFile::remove(basePath + QStringLiteral(".on.") + suffix);
            QFile::remove(basePath + QStringLiteral(".off2.") + suffix);
            QFile::remove(basePath + QStringLiteral(".input.") + suffix);
            QFile::remove(basePath + QStringLiteral(".both.") + suffix);
        }
        QFile::remove(basePath + QStringLiteral(".macro.png"));
        QFile::remove(basePath + QStringLiteral(".macro-literal.png"));
        QFile::remove(basePath + QStringLiteral(".ini"));
    };
    cleanup();
    controller->setSettings(default_labels_settings());
    QList<QByteArray> baselineBytes;
    for (const QString& suffix : suffixes) {
        const QString path = basePath + QStringLiteral(".off.") + suffix;
        if (!exportFn(path)) return fail(QStringLiteral("baseline export failed"));
        const QByteArray bytes = read_bytes(path);
        if (bytes.isEmpty()) return fail(QStringLiteral("baseline export produced empty bytes"));
        baselineBytes.append(bytes);
    }

    LabelSpec label;
    label.id = QStringLiteral("smoke-label");
    label.enabled = true;
    label.format = QStringLiteral("Spec {value} µm");
    label.startingValue = 42;
    label.interval = 1;
    label.xLocation = 10;
    label.yLocation = 42;
    label.fontSize = 24;
    label.fontFamily = QStringLiteral("Arial");
    label.transparentBg = false;
    label.bgColor = QColor(8, 20, 35);
    label.fontColor = QColor(250, 210, 40);
    label.extractTimeFromFilename = false;
    LabelsSettings test;
    test.labels.append(label);
    set_labels_settings(parent, test);
    if (!same_labels_settings(labels_snapshot(parent), normalized_labels_settings(test))) {
        return fail(QStringLiteral("label settings did not roundtrip"));
    }
    QList<QByteArray> outputOnBytes;
    for (int i = 0; i < suffixes.size(); ++i) {
        const QString suffix = suffixes.at(i);
        const QString onPath = basePath + QStringLiteral(".on.") + suffix;
        set_labels_settings(parent, test);
        if (!exportFn(onPath)) return fail(QStringLiteral("labelled export failed for ") + suffix);
        const QByteArray onBytes = read_bytes(onPath);
        if (onBytes.isEmpty() || onBytes == baselineBytes.at(i)) {
            return fail(QStringLiteral("label did not change output bytes for ") + suffix);
        }
        outputOnBytes.append(onBytes);
        if (suffix == QStringLiteral("png")) {
            const QImage offImage = QImageReader(basePath + QStringLiteral(".off.png")).read();
            const QImage onImage = QImageReader(onPath).read();
            if (offImage.isNull() || onImage.isNull() || !image_differs(offImage, onImage)) {
                return fail(QStringLiteral("label did not visibly change output pixels"));
            }
        }
        set_labels_settings(parent, default_labels_settings());
        const QString off2Path = basePath + QStringLiteral(".off2.") + suffix;
        if (!exportFn(off2Path)) return fail(QStringLiteral("disabled label export failed"));
        if (read_bytes(off2Path) != baselineBytes.at(i)) {
            return fail(QStringLiteral("disabling labels did not restore exact baseline bytes"));
        }
    }

    set_labels_settings(parent, test);
    const QString iniPath = basePath + QStringLiteral(".ini");
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/labels"), labels_preference_string(parent));
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_labels_settings(parent, default_labels_settings());
        restore_labels_preference(parent, settings.value(QStringLiteral("native-gui/labels")).toString());
        if (!same_labels_settings(labels_snapshot(parent), normalized_labels_settings(test))) {
            return fail(QStringLiteral("label preference did not roundtrip through QSettings"));
        }
    }

    set_labels_settings(parent, test);
    const QJsonObject projectLabels = labels_project_json(parent);
    set_labels_settings(parent, default_labels_settings());
    QString projectError;
    if (!restore_labels_project_settings(parent, projectLabels, &projectError)
            || !same_labels_settings(labels_snapshot(parent), normalized_labels_settings(test))) {
        return fail(QStringLiteral("label project JSON did not roundtrip"));
    }
    const BatchJob snapshot = batch_job_snapshot(
        QStringList() << QStringLiteral("input.tif"), 0, 90, false, 0, 0, 0, 0,
        of_fuse_options_t{}, of_tone_settings_t{}, AnnotationSettings{}, ScaleBarSettings{},
        BrushSettings{}, QList<int>(), test);
    if (!same_labels_settings(snapshot.labels, normalized_labels_settings(test))) {
        return fail(QStringLiteral("label batch snapshot did not roundtrip"));
    }

    LabelSpec inputLabel;
    inputLabel.id = QStringLiteral("smoke-input-label");
    inputLabel.target = LabelTarget::Input;
    inputLabel.enabled = true;
    inputLabel.format = QStringLiteral("Input {value}");
    inputLabel.startingValue = 7;
    inputLabel.interval = 2;
    inputLabel.xLocation = 10;
    inputLabel.yLocation = 42;
    inputLabel.fontSize = 24;
    inputLabel.fontFamily = QStringLiteral("Arial");
    inputLabel.transparentBg = false;
    inputLabel.bgColor = QColor(8, 20, 35);
    inputLabel.fontColor = QColor(250, 210, 40);
    inputLabel.extractTimeFromFilename = false;
    LabelsSettings inputTest;
    inputTest.labels.append(inputLabel);
    set_labels_settings(parent, inputTest);
    if (!same_labels_settings(labels_snapshot(parent), normalized_labels_settings(inputTest))) {
        return fail(QStringLiteral("input label settings did not roundtrip"));
    }
    const QJsonObject inputProject = labels_project_json(parent);
    {
        const QJsonArray items = inputProject.value(QStringLiteral("labels_v2")).toArray();
        const QJsonObject item = items.isEmpty() ? QJsonObject() : items.at(0).toObject();
        if (items.size() != 1
                || item.value(QStringLiteral("target")).toString() != QStringLiteral("input")
                || item.value(QStringLiteral("target_stack")).toInt(-1) != 0) {
            return fail(QStringLiteral("input label project JSON target mismatch"));
        }
    }
    set_labels_settings(parent, default_labels_settings());
    if (!restore_labels_project_settings(parent, inputProject, &projectError)
            || !same_labels_settings(labels_snapshot(parent), normalized_labels_settings(inputTest))) {
        return fail(QStringLiteral("input label project JSON did not roundtrip"));
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_labels_settings(parent, inputTest);
        settings.setValue(QStringLiteral("native-gui/labels"), labels_preference_string(parent));
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_labels_settings(parent, default_labels_settings());
        restore_labels_preference(parent, settings.value(QStringLiteral("native-gui/labels")).toString());
        if (!same_labels_settings(labels_snapshot(parent), normalized_labels_settings(inputTest))) {
            return fail(QStringLiteral("input label preference did not roundtrip through QSettings"));
        }
    }
    for (int i = 0; i < suffixes.size(); ++i) {
        const QString suffix = suffixes.at(i);
        set_labels_settings(parent, inputTest);
        const QString inputPath = basePath + QStringLiteral(".input.") + suffix;
        if (!exportFn(inputPath)) return fail(QStringLiteral("input-label export failed for ") + suffix);
        if (read_bytes(inputPath) != baselineBytes.at(i)) {
            return fail(QStringLiteral("input label changed output bytes for ") + suffix);
        }
    }
    LabelsSettings both = test;
    both.labels.append(inputLabel);
    for (int i = 0; i < suffixes.size(); ++i) {
        const QString suffix = suffixes.at(i);
        set_labels_settings(parent, both);
        const QString bothPath = basePath + QStringLiteral(".both.") + suffix;
        if (!exportFn(bothPath)) return fail(QStringLiteral("combined label export failed for ") + suffix);
        if (read_bytes(bothPath) != outputOnBytes.at(i)) {
            return fail(QStringLiteral("input label changed combined output bytes for ") + suffix);
        }
    }
    const BatchJob bothSnapshot = batch_job_snapshot(
        QStringList() << QStringLiteral("input.tif"), 0, 90, false, 0, 0, 0, 0,
        of_fuse_options_t{}, of_tone_settings_t{}, AnnotationSettings{}, ScaleBarSettings{},
        BrushSettings{}, QList<int>(), both);
    if (!same_labels_settings(bothSnapshot.labels, normalized_labels_settings(both))) {
        return fail(QStringLiteral("combined label batch snapshot did not roundtrip"));
    }
    CanvasWidget* canvas = parent ? parent->findChild<CanvasWidget*>() : nullptr;
    if (!canvas) return fail(QStringLiteral("source preview canvas is unavailable"));
    set_labels_settings(parent, default_labels_settings());
    const QImage sourceOff = canvas->renderSourcePreviewSnapshot(320, 200);
    if (sourceOff.isNull()) return fail(QStringLiteral("source preview snapshot failed"));
    set_labels_settings(parent, inputTest);
    const QImage sourceInput = canvas->renderSourcePreviewSnapshot(320, 200);
    if (!image_differs(sourceOff, sourceInput)) {
        return fail(QStringLiteral("input label did not visibly change source preview pixels"));
    }
    set_labels_settings(parent, test);
    const QImage sourceOutputOnly = canvas->renderSourcePreviewSnapshot(320, 200);
    if (image_differs(sourceOff, sourceOutputOnly)) {
        return fail(QStringLiteral("output label leaked into the source preview"));
    }
    {
        QJsonObject root = inputProject;
        QJsonArray items = root.value(QStringLiteral("labels_v2")).toArray();
        QJsonObject item = items.at(0).toObject();
        item.insert(QStringLiteral("target_stack"), 1);
        items[0] = item;
        root.insert(QStringLiteral("labels_v2"), items);
        LabelsSettings parsed;
        QString inputError;
        if (parse_labels_project_json(root, &parsed, &inputError) || inputError.isEmpty()) {
            return fail(QStringLiteral("conflicting input label target_stack was accepted"));
        }
        QJsonObject whole{{QStringLiteral("labels"), root}};
        QString guardError;
        if (validate_labels_project_guard(whole, &guardError) || guardError.isEmpty()) {
            return fail(QStringLiteral("input label project guard accepted conflicting target_stack"));
        }
    }
    set_labels_settings(parent, test);

    AnnotationMacroContext synthetic;
    synthetic.filename = QStringLiteral("IMG_20260102_030405.tif");
    synthetic.method = QStringLiteral("OpenFocus B");
    synthetic.date = QStringLiteral("2024-05-06 07:08:09");
    synthetic.time = QStringLiteral("07:08:09");
    synthetic.timeMs = QStringLiteral("07:08:09.123");
    synthetic.datetime = QStringLiteral("2024-05-06 07:08:09");
    synthetic.camera = QStringLiteral("TestCam Model 5");
    synthetic.lens = QStringLiteral("Lens 50mm");
    synthetic.aperture = QStringLiteral("f/2.8");
    synthetic.shutter = QStringLiteral("1/125s");
    synthetic.iso = QStringLiteral("ISO 100");
    synthetic.focalLength = QStringLiteral("50mm");
    synthetic.frames = 3;
    LabelSpec tokenLabel = label;
    tokenLabel.format = QStringLiteral(
        "{filename}|{date}|{date_compact}|{time}|{time_short}|{time_ms}|{datetime}|"
        "{camera}|{lens}|{aperture}|{shutter}|{iso}|{focal_length}|{method}|{frames}|{value}");
    LabelsSettings tokenTest;
    tokenTest.labels.append(tokenLabel);
    const LabelsSettings resolvedTokens = resolved_labels_settings(tokenTest, synthetic);
    const QString expectedTokens = QStringLiteral(
        "IMG_20260102_030405.tif|2024-05-06 07:08:09|20240506|07:08:09|07:08|"
        "07:08:09.123|2024-05-06 07:08:09|TestCam Model 5|Lens 50mm|f/2.8|1/125s|"
        "ISO 100|50mm|OpenFocus B|3|{value}");
    QString expectedValueTokens = expectedTokens;
    expectedValueTokens.replace(QStringLiteral("{value}"), QStringLiteral("42"));
    if (resolvedTokens.labels.size() != 1
            || resolvedTokens.labels.at(0).format != expectedTokens
            || label_text_for(resolvedTokens.labels.at(0), 0) != expectedValueTokens) {
        return fail(QStringLiteral("label macro expansion mismatch"));
    }
    if (!same_labels_settings(resolved_labels_settings(test, synthetic),
                              normalized_labels_settings(test))) {
        return fail(QStringLiteral("non-macro label setting changed"));
    }
    {
        LabelsSettings optOut;
        LabelSpec withFilenameTime = tokenLabel;
        withFilenameTime.extractTimeFromFilename = true;
        withFilenameTime.format = QStringLiteral("{date}|{time}|{time_ms}|{datetime}");
        optOut.labels.append(withFilenameTime);
        LabelSpec withoutFilenameTime = withFilenameTime;
        withoutFilenameTime.extractTimeFromFilename = false;
        optOut.labels.append(withoutFilenameTime);
        const AnnotationMacroContext mixed = [&]() {
            AnnotationMacroContext value = synthetic;
            value.filenameDate = QStringLiteral("2026-01-02");
            value.filenameTime = QStringLiteral("03:04:05");
            value.filenameTimeMs = QStringLiteral("03:04:05.123");
            value.filenameDatetime = QStringLiteral("2026-01-02 03:04:05");
            return value;
        }();
        const LabelsSettings resolvedOptOut = resolved_labels_settings(optOut, mixed);
        if (resolvedOptOut.labels.size() != 2
                || resolvedOptOut.labels.at(0).format
                    != QStringLiteral("2024-05-06 07:08:09|03:04:05|03:04:05.123|2026-01-02 03:04:05")
                || resolvedOptOut.labels.at(1).format
                    != QStringLiteral("2024-05-06 07:08:09|07:08:09|07:08:09.123|2024-05-06 07:08:09")) {
            return fail(QStringLiteral("label extract_time_from_filename opt-out mismatch"));
        }
        struct TimestampCase {
            const char* filename;
            const char* date;
            const char* time;
            const char* timeMs;
            const char* datetime;
        };
        const TimestampCase cases[] = {
            {"2026-12-03_133634.tif", "2026-12-03", "13:36:34", "13:36:34", "2026-12-03 13:36:34"},
            {"20261203_13-36-34.tif", "2026-12-03", "13:36:34", "13:36:34", "2026-12-03 13:36:34"},
            {"20261203T13-36-34.tif", "2026-12-03", "13:36:34", "13:36:34", "2026-12-03 13:36:34"},
            {"2026-12-03_133634_343.tif", "2026-12-03", "13:36:34", "13:36:34.343", "2026-12-03 13:36:34"},
            {"IMG_20261203_133634.jpg", "2026-12-03", "13:36:34", "13:36:34", "2026-12-03 13:36:34"},
            {"2026-12-03_13-36.34.tif", "2026-12-03", "", "", ""},
            {"2026-12_03_13-36-34.tif", "", "12:03:13", "12:03:13", ""},
            {"2025-02-29_10-00-00.tif", "", "", "", ""},
        };
        for (const TimestampCase& entry : cases) {
            const AnnotationMacroContext context = annotation_macro_context_for_files(
                QStringList() << QString::fromLatin1(entry.filename), 1, 1);
            if (context.filenameDate != QString::fromLatin1(entry.date)
                    || context.filenameTime != QString::fromLatin1(entry.time)
                    || context.filenameTimeMs != QString::fromLatin1(entry.timeMs)
                    || context.filenameDatetime != QString::fromLatin1(entry.datetime)) {
                return fail(QStringLiteral("filename timestamp layout mismatch for ")
                            + QString::fromLatin1(entry.filename));
            }
        }
    }
    {
        QJsonObject root = projectLabels;
        QJsonArray items = root.value(QStringLiteral("labels_v2")).toArray();
        QJsonObject item = items.at(0).toObject();
        item.insert(QStringLiteral("format"), tokenLabel.format);
        items[0] = item;
        root.insert(QStringLiteral("labels_v2"), items);
        LabelsSettings parsed;
        QString parseError;
        QJsonObject whole{{QStringLiteral("labels"), root}};
        QString guardError;
        if (!parse_labels_project_json(root, &parsed, &parseError)
                || !validate_labels_project_guard(whole, &guardError)) {
            return fail(QStringLiteral("supported label macros were rejected"));
        }
    }
    const AnnotationMacroContext liveMacroContext = annotation_macro_context(parent);
    if (liveMacroContext.filename.isEmpty() || liveMacroContext.frames <= 0) {
        return fail(QStringLiteral("label macro stack context unavailable"));
    }
    LabelSpec macroLabel = label;
    macroLabel.format = QStringLiteral("{filename} F{frames} {method} V{value}");
    LabelsSettings macroTest;
    macroTest.labels.append(macroLabel);
    set_labels_settings(parent, macroTest);
    {
        const QJsonObject rawMacroProject = labels_project_json(parent);
        const QJsonArray items = rawMacroProject.value(QStringLiteral("labels_v2")).toArray();
        if (items.size() != 1
                || items.at(0).toObject().value(QStringLiteral("format")).toString()
                    != macroLabel.format) {
            return fail(QStringLiteral("macro label project did not preserve raw template"));
        }
        QString restoreError;
        set_labels_settings(parent, default_labels_settings());
        if (!restore_labels_project_settings(parent, rawMacroProject, &restoreError)
                || !same_labels_settings(labels_snapshot(parent), normalized_labels_settings(macroTest))) {
            return fail(QStringLiteral("macro label project did not roundtrip raw template"));
        }
    }
    set_labels_settings(parent, macroTest);
    const LabelsSettings resolvedMacro =
        resolved_labels_settings(labels_snapshot(parent), liveMacroContext);
    if (resolvedMacro.labels.size() != 1
            || resolvedMacro.labels.at(0).format == macroLabel.format
            || !resolvedMacro.labels.at(0).format.contains(
                QStringLiteral("F%1").arg(liveMacroContext.frames))
            || !resolvedMacro.labels.at(0).format.contains(QStringLiteral("{value}"))) {
        return fail(QStringLiteral("output label macro did not resolve from current stack"));
    }
    const QString macroPng = basePath + QStringLiteral(".macro.png");
    const QString macroLiteralPng = basePath + QStringLiteral(".macro-literal.png");
    if (!exportFn(macroPng)) return fail(QStringLiteral("macro label export failed"));
    const QByteArray macroBytes = read_bytes(macroPng);
    if (macroBytes.isEmpty() || macroBytes == baselineBytes.at(0)) {
        return fail(QStringLiteral("macro label did not change output bytes"));
    }
    LabelSpec literalMacroLabel = macroLabel;
    literalMacroLabel.format = label_text_for(resolvedMacro.labels.at(0), 0);
    LabelsSettings literalMacroTest;
    literalMacroTest.labels.append(literalMacroLabel);
    set_labels_settings(parent, literalMacroTest);
    if (!exportFn(macroLiteralPng)
            || read_bytes(macroLiteralPng) != macroBytes) {
        return fail(QStringLiteral("macro label export did not match literal expanded text"));
    }
    LabelSpec inputMacroLabel = inputLabel;
    inputMacroLabel.format = QStringLiteral("In {filename} F{frames} #{value}");
    LabelsSettings inputMacroTest;
    inputMacroTest.labels.append(inputMacroLabel);
    set_labels_settings(parent, inputMacroTest);
    const LabelsSettings resolvedInputMacro =
        resolved_labels_settings(labels_snapshot(parent), liveMacroContext);
    const QString expectedInputMacro = QStringLiteral("In %1 F%2 #9")
        .arg(QFileInfo(liveMacroContext.filename).fileName()).arg(liveMacroContext.frames);
    if (resolvedInputMacro.labels.size() != 1
            || label_text_for(resolvedInputMacro.labels.at(0), 1) != expectedInputMacro) {
        return fail(QStringLiteral("input label macro did not resolve from current stack"));
    }
    if (!image_differs(sourceOff, canvas->renderSourcePreviewSnapshot(320, 200))) {
        return fail(QStringLiteral("input macro label did not change source preview"));
    }
    set_labels_settings(parent, test);

    auto rejected = [&](const QString& field, const QJsonValue& value) {
        QJsonObject root = projectLabels;
        QJsonArray items = root.value(QStringLiteral("labels_v2")).toArray();
        QJsonObject item = items.at(0).toObject();
        if (field == QStringLiteral("__unknown")) item.insert(QStringLiteral("unknown_field"), value);
        else item.insert(field, value);
        items[0] = item;
        root.insert(QStringLiteral("labels_v2"), items);
        LabelsSettings parsed;
        QString error;
        if (parse_labels_project_json(root, &parsed, &error) || error.isEmpty()) return false;
        QJsonObject whole{{QStringLiteral("labels"), root}};
        QString guardError;
        return !validate_labels_project_guard(whole, &guardError) && !guardError.isEmpty()
            && !restore_labels_project_settings(parent, root, &error)
            && same_labels_settings(labels_snapshot(parent), normalized_labels_settings(test));
    };
    if (!rejected(QStringLiteral("target"), QStringLiteral("registered"))
            || !rejected(QStringLiteral("format"), QStringLiteral("{FILENAME}"))
            || !rejected(QStringLiteral("format"), QStringLiteral("{filename} {FILENAME}"))
            || !rejected(QStringLiteral("format"), QStringLiteral("{bogus}"))
            || !rejected(QStringLiteral("format"), QStringLiteral("{filename"))
            || !rejected(QStringLiteral("text"), QStringLiteral("}"))
            || !rejected(QStringLiteral("frame_ids"), QJsonArray{QStringLiteral("a::b")})
            || !rejected(QStringLiteral("font_color"), QJsonArray{0, 300, 0})
            || !rejected(QStringLiteral("__unknown"), true)) {
        return fail(QStringLiteral("unsupported label project configuration was accepted"));
    }
    {
        LabelDialog dialog(parent);
        LabelSpec dialogLabel = label;
        dialogLabel.format = QStringLiteral("Spec {value}");
        LabelsSettings dialogSettings;
        dialogSettings.labels.append(dialogLabel);
        dialog.syncFrom(dialogSettings);
        bool applied = false;
        LabelsSettings appliedSettings;
        dialog.setCallbacks({}, [&](const LabelsSettings& value) {
            applied = true;
            appliedSettings = value;
        });
        auto* formatEdit = dialog.findChild<QPlainTextEdit*>(QStringLiteral("labelsFormat"));
        auto* fontEdit = dialog.findChild<QLineEdit*>(QStringLiteral("labelsFontFamily"));
        auto* applyButton = dialog.findChild<QPushButton*>(QStringLiteral("primary"));
        if (!formatEdit || !fontEdit || !applyButton) {
            return fail(QStringLiteral("label dialog controls unavailable"));
        }
        formatEdit->setPlainText(QStringLiteral("{FILENAME}"));
        applyButton->click();
        if (applied || applyButton->isEnabled()) {
            return fail(QStringLiteral("invalid label macro edit was applied"));
        }
        formatEdit->setPlainText(QStringLiteral("Spec {value}"));
        fontEdit->setText(QString(kMaxLabelFontFamily + 1, QLatin1Char('A')));
        applyButton->click();
        if (applied || applyButton->isEnabled()) {
            return fail(QStringLiteral("overlong label font family edit was applied"));
        }
        fontEdit->setText(QStringLiteral("Arial"));
        if (!applyButton->isEnabled()) {
            return fail(QStringLiteral("valid label dialog edit did not re-enable Apply"));
        }
        applyButton->click();
        if (!applied || appliedSettings.labels.size() != 1
                || appliedSettings.labels.at(0).format != QStringLiteral("Spec {value}")) {
            return fail(QStringLiteral("valid label dialog edit did not apply"));
        }
    }

    set_labels_settings(parent, original);
    cleanup();
    return true;
}
#endif  // OPENFOCUS_LABELS_PROJECT_ONLY

}  // namespace openfocus::native_gui
