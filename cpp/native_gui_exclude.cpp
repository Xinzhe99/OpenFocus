#include "native_gui_exclude.hpp"

#include "native_gui_annotation.hpp"
#include "native_gui_batch.hpp"
#include "native_gui_brush.hpp"
#include "native_gui_i18n.hpp"
#include "native_gui_rasters.hpp"
#include "native_gui_scalebar.hpp"
#include "openfocus_c_api.h"

#include <QAction>
#include <QCoreApplication>
#include <QDialog>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QListWidget>
#include <QListWidgetItem>
#include <QMenu>
#include <QMessageBox>
#include <QObject>
#include <QPointer>
#include <QPushButton>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace openfocus::native_gui {

namespace {

bool g_exclude_smoke_failed = false;

bool is_ascii_digit(char ch) noexcept { return ch >= '0' && ch <= '9'; }

char lower_ascii_char(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

std::string lower_ascii(std::string text) {
    for (char& ch : text) ch = lower_ascii_char(ch);
    return text;
}

bool natural_less(const std::string& a, const std::string& b) noexcept {
    size_t ia = 0u, ib = 0u;
    const size_t na = a.size(), nb = b.size();
    while (ia < na && ib < nb) {
        if (is_ascii_digit(a[ia]) && is_ascii_digit(b[ib])) {
            const size_t startA = ia, startB = ib;
            while (ia < na && is_ascii_digit(a[ia])) ++ia;
            while (ib < nb && is_ascii_digit(b[ib])) ++ib;
            size_t nzA = startA, nzB = startB;
            while (nzA < ia && a[nzA] == '0') ++nzA;
            while (nzB < ib && b[nzB] == '0') ++nzB;
            const size_t lenA = ia - nzA, lenB = ib - nzB;
            if (lenA != lenB) return lenA < lenB;
            for (size_t k = 0u; k < lenA; ++k) {
                if (a[nzA + k] != b[nzB + k]) return a[nzA + k] < b[nzB + k];
            }
            const size_t rawA = ia - startA, rawB = ib - startB;
            if (rawA != rawB) return rawA < rawB;
        } else {
            const unsigned char ca = static_cast<unsigned char>(lower_ascii_char(a[ia]));
            const unsigned char cb = static_cast<unsigned char>(lower_ascii_char(b[ib]));
            if (ca != cb) return ca < cb;
            ++ia;
            ++ib;
        }
    }
    if (ia != na || ib != nb) return ia == na;
    return a < b;
}

QString path_from_u8(const std::string& text) {
    return QString::fromUtf8(text.data(), static_cast<qsizetype>(text.size()));
}

void set_error(QString* error, const QString& message) {
    if (error) *error = message;
}

void smoke_fail(const QString& message) {
    g_exclude_smoke_failed = true;
    std::fprintf(stderr, "smoke: exclude failed: %s\n", qPrintable(message));
    QCoreApplication::exit(2);
}

QByteArray read_file_bytes(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return file.readAll();
}

bool image_differs(const QImage& a, const QImage& b) {
    if (a.isNull() || b.isNull() || a.size() != b.size()) return true;
    const QImage left = a.convertToFormat(QImage::Format_ARGB32);
    const QImage right = b.convertToFormat(QImage::Format_ARGB32);
    if (left.isNull() || right.isNull() || left.size() != right.size()) return true;
    for (int y = 0; y < left.height(); ++y) {
        for (int x = 0; x < left.width(); ++x) {
            if (left.pixel(x, y) != right.pixel(x, y)) return true;
        }
    }
    return false;
}

}  // namespace

bool resolve_stack_frames(const QStringList& inputs, QStringList* originalPaths, QString* error) {
    if (!originalPaths) return false;
    originalPaths->clear();
    for (const QString& input : inputs) {
        if (input.isEmpty()) {
            set_error(error, QStringLiteral("Stack path is empty."));
            return false;
        }
        const QByteArray utf8 = input.toUtf8();
        const std::filesystem::path path = std::filesystem::u8path(utf8.constData());
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec) && !ec) {
            std::vector<std::pair<std::string, std::string>> entries;
            std::filesystem::directory_iterator it(path, ec);
            if (ec) {
                set_error(error, QStringLiteral("Could not read stack directory: %1").arg(input));
                return false;
            }
            for (const auto& entry : it) {
                std::error_code entryEc;
                if (!entry.is_regular_file(entryEc) || entryEc) continue;
                const std::filesystem::path entryPath = entry.path();
                const std::string name = entryPath.filename().u8string();
                if (name.empty() || name[0] == '.') continue;
                if (!is_supported_stack_extension(entryPath)) continue;
                entries.emplace_back(name, entryPath.u8string());
            }
            if (entries.empty()) {
                set_error(error, QStringLiteral("The selected folder contains no TIFF or raster frames."));
                return false;
            }
            std::sort(entries.begin(), entries.end(),
                [](const auto& lhs, const auto& rhs) {
                    if (lhs.first != rhs.first) return natural_less(lhs.first, rhs.first);
                    return lhs.second < rhs.second;
                });
            for (const auto& entry : entries) originalPaths->append(path_from_u8(entry.second));
        } else {
            originalPaths->append(input);
        }
    }
    if (originalPaths->isEmpty()) {
        set_error(error, QStringLiteral("No TIFF or raster frames were provided."));
        return false;
    }
    return true;
}

bool expand_stack_pages(
        const QStringList& resolvedPaths,
        QStringList* framePaths,
        QList<int>* framePages,
        QString* error) {
    if (!framePaths || !framePages) return false;
    framePaths->clear();
    framePages->clear();
    for (const QString& path : resolvedPaths) {
        if (!is_tiff_stack_path(path)) {
            framePaths->append(path);
            framePages->append(0);
            continue;
        }
        const QByteArray utf8 = QFileInfo(path).absoluteFilePath().toUtf8();
        int32_t count = 0;
        if (of_tiff_source_pages(utf8.constData(), nullptr, 0, &count) != OF_STATUS_OK) {
            const char* msg = of_last_error_message();
            set_error(error, QStringLiteral("Could not inspect TIFF pages of '%1': %2")
                .arg(path).arg(QString::fromUtf8(msg ? msg : "unsupported TIFF")));
            return false;
        }
        if (count <= 0) {
            set_error(error, QStringLiteral("TIFF '%1' contains no readable source pages.").arg(path));
            return false;
        }
        QList<int> pages;
        pages.resize(count);
        int32_t filled = 0;
        if (of_tiff_source_pages(utf8.constData(), pages.data(), count, &filled) != OF_STATUS_OK
                || filled != count) {
            const char* msg = of_last_error_message();
            set_error(error, QStringLiteral("Could not enumerate TIFF pages of '%1': %2")
                .arg(path).arg(QString::fromUtf8(msg ? msg : "unsupported TIFF")));
            return false;
        }
        if (framePaths->size() + count > 65536) {
            set_error(error, QStringLiteral("Stack exceeds the maximum of 65536 frames."));
            return false;
        }
        for (int page : pages) {
            framePaths->append(path);
            framePages->append(page);
        }
    }
    return true;
}

bool normalize_excluded_frames(
        const QList<int>& excluded,
        int frameCount,
        QList<int>* normalized,
        QString* error) {
    if (!normalized) return false;
    normalized->clear();
    if (frameCount <= 0) {
        set_error(error, QStringLiteral("The stack contains no frames."));
        return false;
    }
    std::vector<int> sorted;
    sorted.reserve(static_cast<size_t>(excluded.size()));
    for (int index : excluded) {
        if (index < 0 || index >= frameCount) {
            set_error(error, QStringLiteral("Excluded frame index is out of range."));
            return false;
        }
        sorted.push_back(index);
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    if (static_cast<int>(sorted.size()) >= frameCount) {
        set_error(error, QStringLiteral("At least one frame must remain included."));
        return false;
    }
    for (int index : sorted) normalized->append(index);
    return true;
}

bool parse_excluded_frames(
        const QJsonValue& value,
        int frameCount,
        QList<int>* excluded,
        QString* error) {
    if (!excluded) return false;
    excluded->clear();
    if (value.isUndefined()) return true;
    if (!value.isArray()) {
        set_error(error, QStringLiteral("Excluded frames must be a JSON array of frame indices."));
        return false;
    }
    QList<int> raw;
    const QJsonArray array = value.toArray();
    raw.reserve(static_cast<qsizetype>(array.size()));
    for (const QJsonValue& item : array) {
        if (!item.isDouble()) {
            set_error(error, QStringLiteral("Excluded frame indices must be integers."));
            return false;
        }
        const double number = item.toDouble();
        if (!std::isfinite(number) || std::floor(number) != number
                || number < -2147483648.0 || number > 2147483647.0) {
            set_error(error, QStringLiteral("Excluded frame indices must be integers."));
            return false;
        }
        raw.append(static_cast<int>(number));
    }
    return normalize_excluded_frames(raw, frameCount, excluded, error);
}

void store_excluded_frames(QJsonObject* settings, const QList<int>& excluded) {
    if (!settings) return;
    std::vector<int> sorted;
    sorted.reserve(static_cast<size_t>(excluded.size()));
    for (int index : excluded) sorted.push_back(index);
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    QJsonArray array;
    for (int index : sorted) array.append(index);
    settings->insert(QStringLiteral("excluded_frames"), array);
}

bool included_paths_for_exclusions(
        const QStringList& originalPaths,
        const QList<int>& excluded,
        QStringList* includedPaths,
        QString* error) {
    if (!includedPaths) return false;
    includedPaths->clear();
    QList<int> normalized;
    if (!normalize_excluded_frames(
            excluded, static_cast<int>(originalPaths.size()), &normalized, error)) {
        return false;
    }
    for (int index = 0; index < originalPaths.size(); ++index) {
        if (!is_excluded_frame(normalized, index)) includedPaths->append(originalPaths.at(index));
    }
    if (includedPaths->isEmpty()) {
        set_error(error, QStringLiteral("At least one frame must remain included."));
        return false;
    }
    return true;
}

bool is_excluded_frame(const QList<int>& excluded, int originalIndex) {
    return std::binary_search(excluded.cbegin(), excluded.cend(), originalIndex);
}

int included_index_for_original(const QList<int>& excluded, int originalIndex) {
    if (originalIndex < 0 || is_excluded_frame(excluded, originalIndex)) return -1;
    int before = 0;
    for (int index : excluded) {
        if (index < originalIndex) ++before;
    }
    return originalIndex - before;
}

int first_included_original_index(const QStringList& originalPaths, const QList<int>& excluded) {
    for (int index = 0; index < originalPaths.size(); ++index) {
        if (!is_excluded_frame(excluded, index)) return index;
    }
    return -1;
}

bool toggle_excluded_frame(
        const QList<int>& excluded,
        int originalIndex,
        int frameCount,
        QList<int>* updated,
        QString* error) {
    if (!updated) return false;
    if (originalIndex < 0 || originalIndex >= frameCount) {
        set_error(error, QStringLiteral("Select a frame to toggle exclusion."));
        return false;
    }
    QList<int> next = excluded;
    if (next.contains(originalIndex)) next.removeAll(originalIndex);
    else next.append(originalIndex);
    return normalize_excluded_frames(next, frameCount, updated, error);
}

class ExcludeDialog final : public QDialog {
public:
    using ApplyCallback = std::function<bool(const QList<int>&)>;

    explicit ExcludeDialog(QWidget* parent) : QDialog(parent) {
        setWindowTitle(QStringLiteral("Excluded Frames"));
        setModal(false);
        setMinimumWidth(480);
        setMinimumHeight(320);
        auto* layout = new QVBoxLayout(this);
        auto* hint = new QLabel(this);
        hint->setObjectName(QStringLiteral("mutedLabel"));
        hint->setWordWrap(true);
        set_localized_text(hint, QStringLiteral(
            "Check the source frames to exclude from fusion, rendering, previews, batch jobs, and exports. At least one frame must remain included."));
        layout->addWidget(hint);
        m_list = new QListWidget(this);
        m_list->setObjectName(QStringLiteral("excludedFrameList"));
        layout->addWidget(m_list, 1);
        auto* buttons = new QHBoxLayout();
        m_reset = new QPushButton(QStringLiteral("Reset"), this);
        m_reset->setToolTip(QStringLiteral("Clear all exclusion checkmarks."));
        connect(m_reset, &QPushButton::clicked, this, [this]() {
            m_syncing = true;
            for (int i = 0; i < m_list->count(); ++i) {
                m_list->item(i)->setCheckState(Qt::Unchecked);
            }
            m_syncing = false;
            updateButtons();
        });
        buttons->addWidget(m_reset);
        buttons->addStretch(1);
        auto* cancel = new QPushButton(QStringLiteral("Cancel"), this);
        connect(cancel, &QPushButton::clicked, this, [this]() { QDialog::reject(); });
        buttons->addWidget(cancel);
        m_apply = new QPushButton(QStringLiteral("Apply"), this);
        m_apply->setObjectName(QStringLiteral("primary"));
        connect(m_apply, &QPushButton::clicked, this, [this]() { applyClicked(); });
        buttons->addWidget(m_apply);
        layout->addLayout(buttons);
        connect(m_list, &QListWidget::itemChanged, this, [this](QListWidgetItem*) {
            if (!m_syncing) updateButtons();
        });
    }

    void setApplyCallback(ApplyCallback callback) { m_callback = std::move(callback); }

    void setStack(const QStringList& paths, const QList<int>& excluded) {
        m_syncing = true;
        m_paths = paths;
        m_list->clear();
        for (int index = 0; index < paths.size(); ++index) {
            auto* item = new QListWidgetItem(
                QStringLiteral("#%1  %2").arg(index + 1).arg(QFileInfo(paths.at(index)).fileName()),
                m_list);
            item->setFlags(item->flags() | Qt::ItemIsUserCheckable);
            item->setCheckState(is_excluded_frame(excluded, index) ? Qt::Checked : Qt::Unchecked);
            m_list->addItem(item);
        }
        m_syncing = false;
        updateButtons();
    }

private:
    void updateButtons() {
        int included = 0;
        bool anyExcluded = false;
        for (int i = 0; i < m_list->count(); ++i) {
            if (m_list->item(i)->checkState() == Qt::Checked) anyExcluded = true;
            else ++included;
        }
        if (m_apply) m_apply->setEnabled(!m_paths.isEmpty() && included > 0);
        if (m_reset) m_reset->setEnabled(anyExcluded);
    }

    void applyClicked() {
        QList<int> chosen;
        for (int i = 0; i < m_list->count(); ++i) {
            if (m_list->item(i)->checkState() == Qt::Checked) chosen.append(i);
        }
        QList<int> normalized;
        QString error;
        if (!normalize_excluded_frames(chosen, static_cast<int>(m_paths.size()),
                &normalized, &error)) {
            QMessageBox::warning(this, translate_text(QStringLiteral("Excluded Frames")),
                                 translate_text(error));
            return;
        }
        if (m_callback && !m_callback(normalized)) return;
        accept();
    }

    QListWidget* m_list = nullptr;
    QPushButton* m_reset = nullptr;
    QPushButton* m_apply = nullptr;
    QStringList m_paths;
    ApplyCallback m_callback;
    bool m_syncing = false;
};

namespace {

QPointer<QObject> g_exclude_controller;

class ExcludeController final : public QObject {
public:
    using ApplyCallback = std::function<bool(const QList<int>&)>;
    using CurrentCallback = std::function<int()>;

    ExcludeController(
            QWidget* parent,
            ApplyCallback applyExcluded,
            CurrentCallback currentFrame)
        : QObject(parent), m_parent(parent),
          m_applyExcluded(std::move(applyExcluded)), m_currentFrame(std::move(currentFrame)) {
        g_exclude_controller = this;
    }

    ~ExcludeController() override {
        if (g_exclude_controller == this) g_exclude_controller = nullptr;
    }

    void addToMenu(QMenu* menu) {
        if (!menu) return;
        m_openAction = new QAction(QStringLiteral("Excluded Frames..."), this);
        m_openAction->setToolTip(QStringLiteral(
            "Choose source frames to exclude from fusion, previews, batch jobs, and exports."));
        connect(m_openAction, &QAction::triggered, this, [this]() { openDialog(); });
        menu->addAction(m_openAction);
        m_toggleAction = new QAction(QStringLiteral("Toggle Current Frame Exclusion"), this);
        m_toggleAction->setToolTip(QStringLiteral(
            "Exclude or include the currently selected source frame while keeping at least one frame included."));
        connect(m_toggleAction, &QAction::triggered, this, [this]() { toggleCurrent(); });
        menu->addAction(m_toggleAction);
        updateActions();
    }

    void setStack(const QStringList& paths, const QList<int>& excluded) {
        m_paths = paths;
        QList<int> normalized;
        QString error;
        if (!paths.isEmpty()
                && normalize_excluded_frames(excluded, static_cast<int>(paths.size()),
                                             &normalized, &error)) {
            m_excluded = normalized;
        } else {
            m_excluded = excluded;
            std::sort(m_excluded.begin(), m_excluded.end());
        }
        updateActions();
        if (m_dialog && m_dialog->isVisible()) {
            static_cast<ExcludeDialog*>(m_dialog.data())->setStack(m_paths, m_excluded);
        }
    }

    QStringList originalPaths() const { return m_paths; }
    QList<int> excluded() const { return m_excluded; }

private:
    void updateActions() {
        const bool hasStack = !m_paths.isEmpty();
        if (m_openAction) m_openAction->setEnabled(hasStack);
        if (m_toggleAction) m_toggleAction->setEnabled(hasStack);
    }

    void openDialog() {
        if (m_paths.isEmpty()) {
            showWarning(QStringLiteral("Open a stack before editing excluded frames."));
            return;
        }
        if (!m_dialog) {
            auto* dialog = new ExcludeDialog(m_parent);
            dialog->setApplyCallback(m_applyExcluded);
            connect(dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
            m_dialog = dialog;
        }
        auto* dialog = static_cast<ExcludeDialog*>(m_dialog.data());
        dialog->setStack(m_paths, m_excluded);
        dialog->show();
        dialog->raise();
        dialog->activateWindow();
    }

    void toggleCurrent() {
        const int current = m_currentFrame ? m_currentFrame() : -1;
        QList<int> updated;
        QString error;
        if (!toggle_excluded_frame(m_excluded, current, static_cast<int>(m_paths.size()),
                                   &updated, &error)) {
            showWarning(error);
            return;
        }
        if (m_applyExcluded && !m_applyExcluded(updated)) return;
        m_excluded = updated;
        if (m_dialog && m_dialog->isVisible()) {
            static_cast<ExcludeDialog*>(m_dialog.data())->setStack(m_paths, m_excluded);
        }
    }

    void showWarning(const QString& message) const {
        QMessageBox::warning(m_parent, translate_text(QStringLiteral("Excluded Frames")),
                             translate_text(message));
    }

    QWidget* m_parent = nullptr;
    ApplyCallback m_applyExcluded;
    CurrentCallback m_currentFrame;
    QAction* m_openAction = nullptr;
    QAction* m_toggleAction = nullptr;
    QPointer<QDialog> m_dialog;
    QStringList m_paths;
    QList<int> m_excluded;
};

ExcludeController* active_controller(const QWidget* parent) {
    Q_UNUSED(parent);
    return static_cast<ExcludeController*>(g_exclude_controller.data());
}

}  // namespace

void install_exclude_controls(
        QWidget* parent,
        QMenu* menu,
        std::function<bool(const QList<int>&)> applyExcluded,
        std::function<int()> currentFrame) {
    if (!parent || !menu || !g_exclude_controller.isNull()) return;
    auto* controller = new ExcludeController(
        parent, std::move(applyExcluded), std::move(currentFrame));
    controller->addToMenu(menu);
}

void set_exclude_stack(
        QWidget* parent,
        const QStringList& originalPaths,
        const QList<int>& excluded) {
    Q_UNUSED(parent);
    if (ExcludeController* controller = active_controller(parent)) {
        controller->setStack(originalPaths, excluded);
    }
}

QStringList exclude_original_paths(const QWidget* parent) {
    const ExcludeController* controller = active_controller(parent);
    return controller ? controller->originalPaths() : QStringList();
}

QList<int> exclude_snapshot(const QWidget* parent) {
    const ExcludeController* controller = active_controller(parent);
    return controller ? controller->excluded() : QList<int>();
}

void run_exclude_smoke_impl(
        QWidget* parent,
        const std::function<bool(const QList<int>&)>& applyExcluded,
        const std::function<bool()>& renderStack,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const std::function<bool(const QString&)>& saveProject,
        const std::function<bool(const QString&)>& openProject) {
    auto fail = [](const QString& message) { smoke_fail(message); };
    ExcludeController* controller = active_controller(parent);
    if (!parent || !controller || !applyExcluded || !renderStack || !exportFn) {
        fail(QStringLiteral("excluded-frame controls were not installed"));
        return;
    }
    const QStringList originalPaths = controller->originalPaths();
    const QList<int> originalExcluded = controller->excluded();
    const int frameCount = static_cast<int>(originalPaths.size());
    if (frameCount < 2) {
        fail(QStringLiteral("exclude smoke requires at least two source frames"));
        return;
    }
    const QStringList tags = {QStringLiteral("full"), QStringLiteral("excluded"),
                              QStringLiteral("restored"), QStringLiteral("project"),
                              QStringLiteral("batch")};
    auto cleanup = [&]() {
        for (const QString& tag : tags) {
            QFile::remove(basePath + QStringLiteral(".") + tag + QStringLiteral(".png"));
        }
        QFile::remove(basePath + QStringLiteral(".ofproj"));
        QFile::remove(basePath + QStringLiteral(".batchbad.ofproj"));
    };
    auto restoreOriginal = [&]() {
        applyExcluded(originalExcluded);
        if (!originalExcluded.isEmpty()) return;
        renderStack();
    };
    cleanup();

    QList<int> normalized;
    QString error;
    if (!normalize_excluded_frames(QList<int>(), frameCount, &normalized, &error)
            || !normalized.isEmpty()) {
        fail(QStringLiteral("empty exclusion list was rejected"));
        return;
    }
    QList<int> allExcluded;
    for (int i = 0; i < frameCount; ++i) allExcluded.append(i);
    if (normalize_excluded_frames(allExcluded, frameCount, &normalized, &error)) {
        fail(QStringLiteral("all-excluded list was accepted"));
        return;
    }
    if (normalize_excluded_frames(QList<int>() << -1, frameCount, &normalized, &error)) {
        fail(QStringLiteral("negative excluded index was accepted"));
        return;
    }
    if (normalize_excluded_frames(QList<int>() << frameCount, frameCount, &normalized, &error)) {
        fail(QStringLiteral("out-of-range excluded index was accepted"));
        return;
    }
    QList<int> singleOut;
    if (toggle_excluded_frame(allExcluded.mid(0, frameCount - 1), frameCount - 1, frameCount,
                              &singleOut, &error)) {
        fail(QStringLiteral("toggle guard accepted excluding all frames"));
        return;
    }
    QJsonObject settings;
    const QList<int> serializedInput = frameCount >= 3
        ? (QList<int>() << 1 << 0 << 1) : (QList<int>() << 0 << 0);
    const QList<int> serializedExpected = frameCount >= 3
        ? (QList<int>() << 0 << 1) : (QList<int>() << 0);
    store_excluded_frames(&settings, serializedInput);
    const QJsonArray stored = settings.value(QStringLiteral("excluded_frames")).toArray();
    if (stored.size() != serializedExpected.size()
            || stored.at(0).toInt(-1) != serializedExpected.at(0)
            || (stored.size() > 1 && stored.at(1).toInt(-1) != serializedExpected.at(1))) {
        fail(QStringLiteral("excluded frames serialization did not sort/deduplicate"));
        return;
    }
    if (!parse_excluded_frames(settings.value(QStringLiteral("excluded_frames")),
            frameCount, &singleOut, &error) || singleOut != serializedExpected) {
        fail(QStringLiteral("excluded frames roundtrip failed"));
        return;
    }
    if (!parse_excluded_frames(QJsonValue(QJsonValue::Undefined), frameCount, &singleOut, &error)
            || !singleOut.isEmpty()) {
        fail(QStringLiteral("missing excluded frames should normalize to empty"));
        return;
    }
    const QList<QJsonValue> malformed = {
        QJsonValue(QStringLiteral("bad")),
        QJsonValue(QJsonArray{QJsonValue(QStringLiteral("1"))}),
        QJsonValue(QJsonArray{QJsonValue(1.5)}),
        QJsonValue(QJsonArray{QJsonValue(-1)}),
        QJsonValue(QJsonArray{QJsonValue(frameCount)}),
    };
    for (const QJsonValue& value : malformed) {
        if (parse_excluded_frames(value, frameCount, &singleOut, &error)) {
            fail(QStringLiteral("malformed or out-of-range excluded frames were accepted"));
            return;
        }
    }
    QJsonArray allArray;
    for (int i = 0; i < frameCount; ++i) allArray.append(i);
    if (parse_excluded_frames(allArray, frameCount, &singleOut, &error)) {
        fail(QStringLiteral("project excluded frames accepted all frames"));
        return;
    }

    if (!applyExcluded(QList<int>())) {
        fail(QStringLiteral("failed to restore full stack inclusion"));
        return;
    }
    if (!renderStack()) {
        fail(QStringLiteral("baseline render failed"));
        return;
    }
    const QString fullPath = basePath + QStringLiteral(".full.png");
    if (!exportFn(fullPath)) {
        fail(QStringLiteral("baseline export failed"));
        restoreOriginal();
        return;
    }
    const QByteArray fullBytes = read_file_bytes(fullPath);
    if (fullBytes.isEmpty()) {
        fail(QStringLiteral("baseline export produced empty bytes"));
        restoreOriginal();
        return;
    }
    QImageReader fullReader(fullPath);
    const QImage fullImage = fullReader.read();
    if (fullImage.isNull()) {
        fail(QStringLiteral("baseline export did not decode"));
        restoreOriginal();
        return;
    }

    const int excludedIndex = frameCount - 1;
    const QList<int> excludedList = QList<int>() << excludedIndex;
    if (!applyExcluded(excludedList)) {
        fail(QStringLiteral("applying excluded frame failed"));
        restoreOriginal();
        return;
    }
    if (exclude_original_paths(parent) != originalPaths
            || exclude_snapshot(parent) != excludedList) {
        fail(QStringLiteral("excluded frame state did not preserve original paths/order"));
        restoreOriginal();
        return;
    }
    if (frameCount >= 3) {
        QStringList included;
        if (!included_paths_for_exclusions(originalPaths, excludedList, &included, &error)
                || included.size() != frameCount - 1 || included.last() != originalPaths.at(frameCount - 2)
                || included.first() != originalPaths.first()) {
            fail(QStringLiteral("included path filtering mismatch"));
            restoreOriginal();
            return;
        }
        if (!renderStack()) {
            fail(QStringLiteral("render with excluded frame failed"));
            restoreOriginal();
            return;
        }
        const QString excludedPath = basePath + QStringLiteral(".excluded.png");
        if (!exportFn(excludedPath)) {
            fail(QStringLiteral("export with excluded frame failed"));
            restoreOriginal();
            return;
        }
        const QByteArray excludedBytes = read_file_bytes(excludedPath);
        if (excludedBytes.isEmpty() || excludedBytes == fullBytes) {
            fail(QStringLiteral("excluding a frame did not change fused output"));
            restoreOriginal();
            return;
        }
        QImageReader excludedReader(excludedPath);
        const QImage excludedImage = excludedReader.read();
        if (excludedImage.isNull() || excludedImage.size() != fullImage.size()
                || !image_differs(fullImage, excludedImage)) {
            fail(QStringLiteral("excluding a frame did not change fused pixels"));
            restoreOriginal();
            return;
        }
        if (!applyExcluded(QList<int>())) {
            fail(QStringLiteral("re-inclusion failed"));
            restoreOriginal();
            return;
        }
        if (!renderStack()) {
            fail(QStringLiteral("render after restoring inclusion failed"));
            restoreOriginal();
            return;
        }
        const QString restoredPath = basePath + QStringLiteral(".restored.png");
        if (!exportFn(restoredPath)) {
            fail(QStringLiteral("export after restoring inclusion failed"));
            restoreOriginal();
            return;
        }
        const QByteArray restoredBytes = read_file_bytes(restoredPath);
        if (restoredBytes != fullBytes) {
            fail(QStringLiteral("re-including the frame did not restore baseline output bytes"));
            restoreOriginal();
            return;
        }

        of_fuse_options_t batchFuse{};
        if (of_fuse_options_init_defaults(&batchFuse) != OF_STATUS_OK) {
            fail(QStringLiteral("batch fuse defaults failed"));
            restoreOriginal();
            return;
        }
        batchFuse.align_mode = OF_ALIGN_OPENFOCUS;
        const QString batchPath = basePath + QStringLiteral(".batch.png");
        BatchJob job = batch_job_snapshot(
            originalPaths, 1, 90, false, 0, 0, 0, 0, batchFuse, of_tone_settings_t{},
            default_annotation_settings(), default_scalebar_settings(),
            default_brush_settings(), excludedList);
        job.outputPath = batchPath;
        if (job.excludedFrames != excludedList) {
            fail(QStringLiteral("batch snapshot did not carry excluded frames"));
            restoreOriginal();
            return;
        }
        int batchState = -1;
        QString batchMessage;
        BatchWorker worker(QList<BatchJob>() << job);
        QObject::connect(&worker, &BatchWorker::jobFinished, parent,
                         [&batchState, &batchMessage](int, int state, const QString& message, double) {
                             batchState = state;
                             batchMessage = message;
                         });
        worker.start();
        QElapsedTimer batchTimer;
        batchTimer.start();
        while (worker.isRunning() && batchTimer.elapsed() < 30000) QCoreApplication::processEvents();
        worker.wait(1000);
        if (worker.isRunning()) {
            worker.requestCancel();
            worker.wait(30000);
        }
        QCoreApplication::processEvents();
        if (batchState != static_cast<int>(BatchJobState::Completed)
                || !QFileInfo::exists(batchPath)) {
            fail(QStringLiteral("batch excluded-frame export failed: ") + batchMessage);
            restoreOriginal();
            return;
        }
        QImageReader batchReader(batchPath);
        const QImage batchImage = batchReader.read();
        if (batchImage.isNull() || batchImage.size() != fullImage.size()
                || image_differs(batchImage, excludedImage)
                || !image_differs(batchImage, fullImage)) {
            fail(QStringLiteral("batch excluded-frame pixels did not match excluded output"));
            restoreOriginal();
            return;
        }
    }

    if (saveProject && openProject) {
        const QString projectPath = basePath + QStringLiteral(".ofproj");
        if (!applyExcluded(excludedList) || !saveProject(projectPath)) {
            fail(QStringLiteral("saving project with excluded frames failed"));
            restoreOriginal();
            return;
        }
        QFile projectFile(projectPath);
        if (!projectFile.open(QIODevice::ReadOnly)) {
            fail(QStringLiteral("saved project could not be read"));
            restoreOriginal();
            return;
        }
        QJsonParseError parseError{};
        const QJsonDocument doc = QJsonDocument::fromJson(projectFile.readAll(), &parseError);
        projectFile.close();
        const QJsonObject root = doc.object();
        const QJsonObject projectSettings = root.value(QStringLiteral("settings")).toObject();
        QList<int> parsedExcluded;
        if (parseError.error != QJsonParseError::NoError
                || !parse_excluded_frames(projectSettings.value(QStringLiteral("excluded_frames")),
                    frameCount, &parsedExcluded, &error)
                || parsedExcluded != excludedList) {
            fail(QStringLiteral("project excluded_frames did not serialize"));
            restoreOriginal();
            return;
        }
        if (!openProject(projectPath)) {
            fail(QStringLiteral("opening project with excluded frames failed"));
            restoreOriginal();
            return;
        }
        if (exclude_original_paths(parent) != originalPaths
                || exclude_snapshot(parent) != excludedList) {
            fail(QStringLiteral("project excluded frames did not map to original stack indices"));
            restoreOriginal();
            return;
        }
        if (frameCount >= 3) {
            if (!renderStack()) {
                fail(QStringLiteral("render after project excluded-frame load failed"));
                restoreOriginal();
                return;
            }
            const QString projectPng = basePath + QStringLiteral(".project.png");
            if (!exportFn(projectPng)) {
                fail(QStringLiteral("export after project excluded-frame load failed"));
                restoreOriginal();
                return;
            }
            const QByteArray projectBytes = read_file_bytes(projectPng);
            const QByteArray excludedBytes = read_file_bytes(basePath + QStringLiteral(".excluded.png"));
            if (projectBytes.isEmpty() || projectBytes != excludedBytes) {
                fail(QStringLiteral("project excluded-frame output did not match excluded output"));
                restoreOriginal();
                return;
            }
        }
    }

    if (!applyExcluded(originalExcluded)) {
        fail(QStringLiteral("failed to restore original exclusions"));
        return;
    }
    if (!renderStack()) {
        fail(QStringLiteral("final full-stack render failed"));
        cleanup();
        return;
    }
    cleanup();
}

bool run_exclude_smoke_or_exit(
        QWidget* parent,
        const std::function<bool(const QList<int>&)>& applyExcluded,
        const std::function<bool()>& renderStack,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const std::function<bool(const QString&)>& saveProject,
        const std::function<bool(const QString&)>& openProject) {
    g_exclude_smoke_failed = false;
    run_exclude_smoke_impl(parent, applyExcluded, renderStack, exportFn, basePath,
                           saveProject, openProject);
    return !g_exclude_smoke_failed;
}

}  // namespace openfocus::native_gui
