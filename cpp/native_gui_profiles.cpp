#include "native_gui_profiles.hpp"

#include "native_gui_support.hpp"

#include <QAction>
#include <QComboBox>
#include <QCoreApplication>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFile>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>

namespace openfocus::native_gui {

namespace {

constexpr const char* kProfilesKey = "native-gui/profiles";
constexpr int kMaxProfileNameLength = 64;

struct ProfileLimits {
    int methodMax = 2;
    int radiusMin = 1;
    int radiusMax = 50;
    int featherMin = 0;
    int featherMax = 10;
    double smoothingMin = 0.0;
    double smoothingMax = 34.0;
    int alignMax = 2;
    int exposureMax = 2;
    int threadsMin = 0;
    int threadsMax = 64;
    int formatMax = 4;
    int qualityMin = 1;
    int qualityMax = 100;
};

std::unique_ptr<QSettings> profileSettings(const QString& settingsFile) {
    if (!settingsFile.isEmpty()) {
        return std::make_unique<QSettings>(settingsFile, QSettings::IniFormat);
    }
    return std::make_unique<QSettings>();
}

void set_error(QString* error, const QString& text) {
    if (error) *error = text;
}

QString format_label(int format) {
    switch (format) {
        case 0: return QString("TIFF");
        case 1: return QString("PNG");
        case 2: return QString("JPEG");
        case 3: return QString("BMP");
        case 4: return QString("WebP");
        default: return QString("format %1").arg(format);
    }
}

QString profile_tooltip(const ProfileValues& values) {
    const QString method = fusion_method_name(values.method);
    const QString align = alignment_method_name(values.align);
    static const QStringList kExposure = {QString("off"), QString("scalar"), QString("RGB")};
    const QString exposure = values.exposure >= 0 && values.exposure < kExposure.size()
        ? kExposure.at(values.exposure) : QString::number(values.exposure);
    return QString("Method %1 · radius %2 · feather %3 · smoothing %4 · align %5 · exposure %6 · "
                   "threads %7 · %8 q%9")
        .arg(method.isEmpty() ? QString("?") : method)
        .arg(values.radius).arg(values.feather).arg(values.smoothing, 0, 'f', 1)
        .arg(align).arg(exposure).arg(values.threads)
        .arg(format_label(values.format)).arg(values.quality);
}

bool read_json_int(const QJsonObject& object, const char* key, int* out) {
    const QJsonValue value = object.value(QString::fromLatin1(key));
    if (!value.isDouble()) return false;
    const double real = value.toDouble();
    if (!std::isfinite(real) || std::floor(real) != real
            || real < static_cast<double>(std::numeric_limits<int>::min())
            || real > static_cast<double>(std::numeric_limits<int>::max())) {
        return false;
    }
    *out = static_cast<int>(real);
    return true;
}

bool read_json_double(const QJsonObject& object, const char* key, double* out) {
    const QJsonValue value = object.value(QString::fromLatin1(key));
    if (!value.isDouble()) return false;
    const double real = value.toDouble();
    if (!std::isfinite(real)) return false;
    *out = real;
    return true;
}

ProfileLimits limits_from_controls(const ProfileControls& controls) {
    ProfileLimits limits;
    if (controls.method) limits.methodMax = std::max(0, controls.method->count() - 1);
    if (controls.radius) {
        limits.radiusMin = controls.radius->minimum();
        limits.radiusMax = controls.radius->maximum();
    }
    if (controls.feather) {
        limits.featherMin = controls.feather->minimum();
        limits.featherMax = controls.feather->maximum();
    }
    if (controls.smoothing) {
        limits.smoothingMin = controls.smoothing->minimum();
        limits.smoothingMax = controls.smoothing->maximum();
    }
    if (controls.align) limits.alignMax = std::max(0, controls.align->count() - 1);
    if (controls.exposure) limits.exposureMax = std::max(0, controls.exposure->count() - 1);
    if (controls.threads) {
        limits.threadsMin = controls.threads->minimum();
        limits.threadsMax = controls.threads->maximum();
    }
    if (controls.format) limits.formatMax = std::max(0, controls.format->count() - 1);
    if (controls.quality) {
        limits.qualityMin = controls.quality->minimum();
        limits.qualityMax = controls.quality->maximum();
    }
    return limits;
}

bool validate_values(const ProfileValues& values, const ProfileLimits& limits, QString* error) {
    auto invalid = [&](const QString& text) {
        set_error(error, text);
        return false;
    };
    if (values.method < 0 || values.method > limits.methodMax) {
        return invalid(QString("Profile fusion method is out of range."));
    }
    if (values.radius < limits.radiusMin || values.radius > limits.radiusMax) {
        return invalid(QString("Profile radius is out of range."));
    }
    if (values.feather < limits.featherMin || values.feather > limits.featherMax) {
        return invalid(QString("Profile feather is out of range."));
    }
    if (!std::isfinite(values.smoothing)
            || values.smoothing < limits.smoothingMin || values.smoothing > limits.smoothingMax) {
        return invalid(QString("Profile smoothing is out of range."));
    }
    if (values.align < 0 || values.align > limits.alignMax) {
        return invalid(QString("Profile alignment is out of range."));
    }
    if (values.exposure < 0 || values.exposure > limits.exposureMax) {
        return invalid(QString("Profile exposure matching is out of range."));
    }
    if (values.threads < limits.threadsMin || values.threads > limits.threadsMax) {
        return invalid(QString("Profile thread count is out of range."));
    }
    if (values.format < 0 || values.format > limits.formatMax) {
        return invalid(QString("Profile export format is out of range."));
    }
    if (values.quality < limits.qualityMin || values.quality > limits.qualityMax) {
        return invalid(QString("Profile encoder quality is out of range."));
    }
    return true;
}

ProfileValues values_from_controls(const ProfileControls& controls) {
    ProfileValues values;
    if (controls.method) values.method = controls.method->currentIndex();
    if (controls.radius) values.radius = controls.radius->value();
    if (controls.feather) values.feather = controls.feather->value();
    if (controls.smoothing) values.smoothing = controls.smoothing->value();
    if (controls.align) values.align = controls.align->currentIndex();
    if (controls.exposure) values.exposure = controls.exposure->currentIndex();
    if (controls.threads) values.threads = controls.threads->value();
    if (controls.format) values.format = controls.format->currentIndex();
    if (controls.quality) values.quality = controls.quality->value();
    return values;
}

void values_to_controls(const ProfileControls& controls, const ProfileValues& values) {
    if (controls.method) controls.method->setCurrentIndex(values.method);
    if (controls.radius) controls.radius->setValue(values.radius);
    if (controls.feather) controls.feather->setValue(values.feather);
    if (controls.smoothing) controls.smoothing->setValue(values.smoothing);
    if (controls.align) controls.align->setCurrentIndex(values.align);
    if (controls.exposure) controls.exposure->setCurrentIndex(values.exposure);
    if (controls.threads) controls.threads->setValue(values.threads);
    if (controls.format) controls.format->setCurrentIndex(values.format);
    if (controls.quality) controls.quality->setValue(values.quality);
}

bool same_values(const ProfileValues& left, const ProfileValues& right) {
    return left.method == right.method && left.radius == right.radius
        && left.feather == right.feather && left.smoothing == right.smoothing
        && left.align == right.align && left.exposure == right.exposure
        && left.threads == right.threads && left.format == right.format
        && left.quality == right.quality;
}

}  // namespace

ProfileController::ProfileController(
    const QString& settingsFile, const ProfileControls& controls, QWidget* parentWindow)
    : QObject(parentWindow),
      m_settingsFile(settingsFile),
      m_controls(controls),
      m_parentWindow(parentWindow) {
    loadFromSettings();
}

ProfileController::~ProfileController() {
    if (m_dialog) delete m_dialog;
}

QString ProfileController::validateName(const QString& raw, const QStringList& existing) {
    const QString name = raw.trimmed();
    if (name.isEmpty()) return QString("Profile name must not be empty.");
    if (name.size() > kMaxProfileNameLength) {
        return QString("Profile name must be %1 characters or fewer.").arg(kMaxProfileNameLength);
    }
    for (const QChar ch : name) {
        const ushort code = ch.unicode();
        if (code < 0x20 || code == 0x7F || ch == QChar('/') || ch == QChar('\\')) {
            return QString("Profile name contains invalid characters.");
        }
    }
    for (const QString& value : existing) {
        if (QString::compare(value, name, Qt::CaseInsensitive) == 0) {
            return QString("A profile named \"%1\" already exists.").arg(name);
        }
    }
    return QString();
}

void ProfileController::addToMenu(QMenu* menu) {
    if (!menu) return;
    QAction* action = menu->addAction(QString("Parameter &Profiles..."));
    action->setToolTip("Save, apply, and delete named fusion and export parameter profiles.");
    connect(action, &QAction::triggered, this, [this]() { openDialog(); });
}

void ProfileController::openDialog() {
    if (!m_parentWindow) return;
    loadFromSettings();
    ensureDialog();
    refreshDialog();
    if (!m_dialog) return;
    m_dialog->show();
    m_dialog->raise();
    m_dialog->activateWindow();
}

void ProfileController::ensureDialog() {
    if (m_dialog || !m_parentWindow) return;
    m_dialog = new QDialog(m_parentWindow);
    m_dialog->setWindowTitle(QString("Parameter Profiles"));
    m_dialog->resize(460, 320);
    connect(m_dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
    auto* layout = new QVBoxLayout(m_dialog);
    layout->setContentsMargins(10, 10, 10, 10);
    layout->setSpacing(8);
    m_list = new QListWidget(m_dialog);
    layout->addWidget(m_list, 1);
    connect(m_list, &QListWidget::currentRowChanged, this, [this](int) { updateDialogButtons(); });
    connect(m_list, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem*) { applySelectedProfile(); });
    m_countLabel = new QLabel(m_dialog);
    m_countLabel->setObjectName(QString("mutedLabel"));
    layout->addWidget(m_countLabel);
    auto* buttons = new QHBoxLayout();
    QPushButton* saveButton = new QPushButton(QString("Save Current..."), m_dialog);
    saveButton->setToolTip("Save the current fusion, alignment, exposure, thread, export format, and quality settings as a named profile.");
    connect(saveButton, &QPushButton::clicked, this, [this]() { promptSaveProfile(); });
    buttons->addWidget(saveButton);
    m_applyButton = new QPushButton(QString("Apply"), m_dialog);
    m_applyButton->setToolTip("Apply the selected profile to the current controls.");
    connect(m_applyButton, &QPushButton::clicked, this, [this]() { applySelectedProfile(); });
    buttons->addWidget(m_applyButton);
    m_deleteButton = new QPushButton(QString("Delete"), m_dialog);
    m_deleteButton->setToolTip("Delete the selected profile.");
    connect(m_deleteButton, &QPushButton::clicked, this, [this]() { deleteSelectedProfile(); });
    buttons->addWidget(m_deleteButton);
    auto* closeButton = new QPushButton(QString("Close"), m_dialog);
    connect(closeButton, &QPushButton::clicked, m_dialog, [this]() {
        if (m_dialog) m_dialog->hide();
    });
    buttons->addWidget(closeButton);
    layout->addLayout(buttons);
    refreshDialog();
}

void ProfileController::refreshDialog() {
    if (!m_dialog || !m_list) return;
    const QString selected = selectedName();
    m_list->clear();
    for (const Entry& entry : m_entries) {
        auto* item = new QListWidgetItem(entry.name, m_list);
        item->setToolTip(translate_text(profile_tooltip(entry.values)));
    }
    for (int i = 0; i < m_list->count(); ++i) {
        if (QString::compare(m_list->item(i)->text(), selected, Qt::CaseInsensitive) == 0) {
            m_list->setCurrentRow(i);
            break;
        }
    }
    if (m_countLabel) {
        set_localized_text(m_countLabel, m_entries.isEmpty()
            ? QString("No saved profiles")
            : (m_entries.size() == 1 ? QString("1 saved profile")
                                     : QString("%1 saved profiles").arg(m_entries.size())));
    }
    updateDialogButtons();
}

void ProfileController::updateDialogButtons() {
    const bool hasSelection = m_list && m_list->currentRow() >= 0;
    if (m_applyButton) m_applyButton->setEnabled(hasSelection);
    if (m_deleteButton) m_deleteButton->setEnabled(hasSelection);
}

QString ProfileController::selectedName() const {
    if (!m_list || !m_list->currentItem()) return QString();
    return m_list->currentItem()->text();
}

void ProfileController::promptSaveProfile() {
    if (!m_dialog) return;
    bool ok = false;
    const QString input = QInputDialog::getText(m_dialog,
        translate_text(QString("Save Parameter Profile")),
        translate_text(QString("Profile name:")), QLineEdit::Normal, QString(), &ok);
    if (!ok) return;
    QString error;
    if (!saveProfile(input, &error)) {
        QMessageBox::warning(m_dialog, translate_text(QString("Parameter Profiles")), translate_text(error));
        return;
    }
    const QString saved = input.trimmed();
    for (int i = 0; i < m_list->count(); ++i) {
        if (QString::compare(m_list->item(i)->text(), saved, Qt::CaseInsensitive) == 0) {
            m_list->setCurrentRow(i);
            break;
        }
    }
}

void ProfileController::applySelectedProfile() {
    const QString name = selectedName();
    if (name.isEmpty()) return;
    QString error;
    if (!applyProfile(name, &error)) {
        QMessageBox::warning(m_dialog, translate_text(QString("Parameter Profiles")), translate_text(error));
    }
}

void ProfileController::deleteSelectedProfile() {
    const QString name = selectedName();
    if (name.isEmpty() || !m_dialog) return;
    if (QMessageBox::question(m_dialog, translate_text(QString("Delete Parameter Profile")),
            translate_text(QString("Delete profile \"%1\"?").arg(name))) != QMessageBox::Yes) {
        return;
    }
    QString error;
    if (!deleteProfile(name, &error)) {
        QMessageBox::warning(m_dialog, translate_text(QString("Parameter Profiles")), translate_text(error));
    }
}

void ProfileController::sortEntries() {
    std::sort(m_entries.begin(), m_entries.end(), [](const Entry& left, const Entry& right) {
        const int cmp = QString::compare(left.name, right.name, Qt::CaseInsensitive);
        return cmp != 0 ? cmp < 0 : left.name < right.name;
    });
}

ProfileController::Entry* ProfileController::findEntry(const QString& name) {
    const QString key = name.trimmed();
    for (Entry& entry : m_entries) {
        if (QString::compare(entry.name, key, Qt::CaseInsensitive) == 0) return &entry;
    }
    return nullptr;
}

const ProfileController::Entry* ProfileController::findEntry(const QString& name) const {
    const QString key = name.trimmed();
    for (const Entry& entry : m_entries) {
        if (QString::compare(entry.name, key, Qt::CaseInsensitive) == 0) return &entry;
    }
    return nullptr;
}

QStringList ProfileController::profileNames() const {
    QStringList names;
    names.reserve(m_entries.size());
    for (const Entry& entry : m_entries) names << entry.name;
    return names;
}

int ProfileController::profileCount() const { return static_cast<int>(m_entries.size()); }

bool ProfileController::hasProfile(const QString& name) const { return findEntry(name) != nullptr; }

ProfileValues ProfileController::captureCurrent() const {
    return values_from_controls(m_controls);
}

void ProfileController::loadFromSettings() {
    m_entries.clear();
    auto settings = profileSettings(m_settingsFile);
    const QString payload = settings->value(QString::fromLatin1(kProfilesKey)).toString();
    if (payload.isEmpty()) return;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(payload.toUtf8(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isArray()) return;
    const ProfileLimits limits = limits_from_controls(m_controls);
    for (const QJsonValue& value : doc.array()) {
        if (!value.isObject()) continue;
        const QJsonObject object = value.toObject();
        const QString rawName = object.value(QString("name")).toString();
        if (!validateName(rawName, profileNames()).isEmpty()) continue;
        ProfileValues parsed;
        if (!read_json_int(object, "method", &parsed.method)
                || !read_json_int(object, "radius", &parsed.radius)
                || !read_json_int(object, "feather", &parsed.feather)
                || !read_json_double(object, "smoothing", &parsed.smoothing)
                || !read_json_int(object, "align", &parsed.align)
                || !read_json_int(object, "exposure", &parsed.exposure)
                || !read_json_int(object, "threads", &parsed.threads)
                || !read_json_int(object, "format", &parsed.format)
                || !read_json_int(object, "quality", &parsed.quality)) {
            continue;
        }
        if (!validate_values(parsed, limits, nullptr)) continue;
        m_entries.append(Entry{rawName.trimmed(), parsed});
    }
    sortEntries();
}

bool ProfileController::writeToSettings(QString* error) {
    auto settings = profileSettings(m_settingsFile);
    if (m_entries.isEmpty()) {
        settings->remove(QString::fromLatin1(kProfilesKey));
    } else {
        QJsonArray array;
        for (const Entry& entry : m_entries) {
            QJsonObject object;
            object.insert(QString("name"), entry.name);
            object.insert(QString("method"), entry.values.method);
            object.insert(QString("radius"), entry.values.radius);
            object.insert(QString("feather"), entry.values.feather);
            object.insert(QString("smoothing"), entry.values.smoothing);
            object.insert(QString("align"), entry.values.align);
            object.insert(QString("exposure"), entry.values.exposure);
            object.insert(QString("threads"), entry.values.threads);
            object.insert(QString("format"), entry.values.format);
            object.insert(QString("quality"), entry.values.quality);
            array.append(object);
        }
        settings->setValue(QString::fromLatin1(kProfilesKey),
            QString::fromUtf8(QJsonDocument(array).toJson(QJsonDocument::Compact)));
    }
    settings->sync();
    if (settings->status() != QSettings::NoError) {
        set_error(error, QString("Could not write parameter profiles to settings."));
        return false;
    }
    return true;
}

bool ProfileController::reloadProfiles(QString* error) {
    if (error) error->clear();
    loadFromSettings();
    refreshDialog();
    return true;
}

bool ProfileController::saveProfile(const QString& rawName, QString* error) {
    if (error) error->clear();
    const QString name = rawName.trimmed();
    const QString nameError = validateName(name, profileNames());
    if (!nameError.isEmpty()) {
        set_error(error, nameError);
        return false;
    }
    ProfileValues values = captureCurrent();
    if (!validate_values(values, limits_from_controls(m_controls), error)) return false;
    m_entries.append(Entry{name, values});
    sortEntries();
    QString writeError;
    if (!writeToSettings(&writeError)) {
        for (int i = m_entries.size() - 1; i >= 0; --i) {
            if (QString::compare(m_entries.at(i).name, name, Qt::CaseInsensitive) == 0) {
                m_entries.removeAt(i);
                break;
            }
        }
        set_error(error, writeError);
        refreshDialog();
        return false;
    }
    refreshDialog();
    return true;
}

bool ProfileController::applyProfile(const QString& name, QString* error) {
    if (error) error->clear();
    const Entry* entry = findEntry(name);
    if (!entry) {
        set_error(error, QString("Profile not found: %1").arg(name));
        return false;
    }
    if (!validate_values(entry->values, limits_from_controls(m_controls), error)) return false;
    values_to_controls(m_controls, entry->values);
    return true;
}

bool ProfileController::deleteProfile(const QString& name, QString* error) {
    if (error) error->clear();
    Entry* entry = findEntry(name);
    if (!entry) {
        set_error(error, QString("Profile not found: %1").arg(name));
        return false;
    }
    const Entry removed = *entry;
    for (int i = 0; i < m_entries.size(); ++i) {
        if (QString::compare(m_entries.at(i).name, removed.name, Qt::CaseInsensitive) == 0) {
            m_entries.removeAt(i);
            break;
        }
    }
    QString writeError;
    if (!writeToSettings(&writeError)) {
        m_entries.append(removed);
        sortEntries();
        set_error(error, writeError);
        refreshDialog();
        return false;
    }
    refreshDialog();
    return true;
}

bool run_profiles_smoke(const ProfileControls& controls, const QString& settingsFile, QString* error) {
    auto fail = [&](const QString& text) {
        if (error) *error = text;
        return false;
    };
    if (settingsFile.isEmpty()) return fail(QString("profile smoke needs a settings file"));
    if (!controls.method || !controls.radius || !controls.feather || !controls.smoothing
            || !controls.align || !controls.exposure || !controls.threads || !controls.format
            || !controls.quality) {
        return fail(QString("profile smoke controls are incomplete"));
    }
    QFile::remove(settingsFile);
    ProfileController initial(settingsFile, controls, nullptr);
    const ProfileValues original = initial.captureCurrent();
    auto cleanup = [&]() {
        values_to_controls(controls, original);
        QFile::remove(settingsFile);
    };

    ProfileValues target;
    target.method = 2;
    target.radius = 19;
    target.feather = 5;
    target.smoothing = 8.5;
    target.align = 2;
    target.exposure = 2;
    target.threads = 3;
    target.format = controls.format->count() > 1 ? 1 : 0;
    target.quality = 77;
    values_to_controls(controls, target);

    const QString name = QString("Smoke Profile");
    QString message;
    if (!initial.saveProfile(name, &message)) {
        cleanup();
        return fail(QString("save profile failed: %1").arg(message));
    }
    if (initial.profileCount() != 1) {
        cleanup();
        return fail(QString("profile was not saved once"));
    }
    if (initial.saveProfile(QString(), &message)
            || initial.saveProfile(QString(kMaxProfileNameLength + 1, QChar('x')), &message)
            || initial.saveProfile(QString("bad/name"), &message)
            || initial.saveProfile(name, &message)) {
        cleanup();
        return fail(QString("invalid or duplicate profile name was accepted"));
    }
    if (initial.profileCount() != 1) {
        cleanup();
        return fail(QString("invalid name changed saved profiles"));
    }

    const ProfileValues defaults;
    values_to_controls(controls, defaults);
    ProfileController restarted(settingsFile, controls, nullptr);
    if (!restarted.hasProfile(name)) {
        cleanup();
        return fail(QString("profile did not persist across controller reload"));
    }
    if (!restarted.applyProfile(name, &message)) {
        cleanup();
        return fail(QString("apply profile failed: %1").arg(message));
    }
    if (!same_values(restarted.captureCurrent(), target)) {
        cleanup();
        return fail(QString("applied profile values did not match saved controls"));
    }
    if (!restarted.deleteProfile(name, &message)) {
        cleanup();
        return fail(QString("delete profile failed: %1").arg(message));
    }
    ProfileController afterDelete(settingsFile, controls, nullptr);
    if (afterDelete.hasProfile(name) || afterDelete.profileCount() != 0) {
        cleanup();
        return fail(QString("deleted profile persisted"));
    }

    {
        QSettings settings(settingsFile, QSettings::IniFormat);
        settings.setValue(QString::fromLatin1(kProfilesKey), QString(
            "[{\"name\":\"Bad Range\",\"method\":1,\"radius\":999,\"feather\":3,"
            "\"smoothing\":4.0,\"align\":0,\"exposure\":0,\"threads\":0,"
            "\"format\":0,\"quality\":90}]"));
        settings.sync();
    }
    ProfileController invalidRange(settingsFile, controls, nullptr);
    if (invalidRange.profileCount() != 0) {
        cleanup();
        return fail(QString("out-of-range profile was accepted"));
    }

    cleanup();
    return true;
}

bool run_profiles_smoke_or_exit(const ProfileControls& controls, const QString& settingsFile) {
    QString error;
    if (run_profiles_smoke(controls, settingsFile, &error)) {
        return true;
    }
    std::fprintf(stderr, "smoke: settings profiles failed%s%s\n",
                 error.isEmpty() ? "" : ": ", qPrintable(error));
    QCoreApplication::exit(2);
    return false;
}

}  // namespace openfocus::native_gui
