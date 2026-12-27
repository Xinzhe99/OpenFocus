#include "native_gui_outputs.hpp"

#include "native_gui_annotation.hpp"
#include "native_gui_labels.hpp"
#include "native_gui_brush.hpp"
#include "native_gui_canvas.hpp"
#include "native_gui_control.hpp"
#include "native_gui_i18n.hpp"
#include "native_gui_scalebar.hpp"

#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImageReader>
#include <QImageWriter>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMessageBox>
#include <QPushButton>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSlider>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace openfocus::native_gui {

namespace {

constexpr int kMaxLabelChars = 120;

QByteArray readBytes(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return file.readAll();
}

qint64 imageBytes(const QImage& image) {
    if (image.isNull()) return 0;
    return static_cast<qint64>(image.bytesPerLine()) * static_cast<qint64>(image.height());
}

bool samePixels(const QString& firstPath, const QString& secondPath) {
    QImageReader a(firstPath);
    QImageReader b(secondPath);
    const QImage first = a.read().convertToFormat(QImage::Format_ARGB32);
    const QImage second = b.read().convertToFormat(QImage::Format_ARGB32);
    return !first.isNull() && !second.isNull() && first == second;
}

bool cropStoredImage(QImage* image, bool cropActive, int cropX, int cropY, int cropW, int cropH,
                     QString* error) {
    if (!image || image->isNull()) return false;
    if (!cropActive || cropW <= 0 || cropH <= 0) return true;
    const QRect requested(cropX, cropY, cropW, cropH);
    const QRect clipped = requested.intersected(image->rect());
    if (clipped.width() <= 0 || clipped.height() <= 0) {
        if (error) *error = QStringLiteral("Could not render the full-resolution output image.");
        return false;
    }
    *image = image->copy(clipped);
    return !image->isNull();
}

QImage composeOverlays(QWidget* parent, QImage image) {
    if (!parent || image.isNull()) return image;
    const BrushSettings brush = brush_snapshot(parent);
    if (brush_active(brush)) image = apply_brush_overlay(std::move(image), brush);
    const LabelsSettings labels = labels_resolved_snapshot(parent);
    if (labels_active(labels)) image = apply_labels_overlay(std::move(image), labels);
    const AnnotationSettings annotation = annotation_resolved_snapshot(parent);
    if (annotation_active(annotation)) image = apply_annotation_overlay(std::move(image), annotation);
    const ScaleBarSettings scalebar = scalebar_snapshot(parent);
    if (scalebar_active(scalebar)) image = apply_scalebar_overlay(std::move(image), scalebar);
    return image;
}

bool overlaysActive(const QWidget* parent) {
    return parent && (brush_is_active(parent) || labels_active(labels_resolved_snapshot(parent))
        || annotation_is_active(parent) || scalebar_is_active(parent));
}

QString normalizeFormat(QString effective) {
    effective = effective.trimmed().toLower();
    if (effective == QStringLiteral("jpg") || effective == QStringLiteral("jpeg")) {
        return QStringLiteral("jpeg");
    }
    if (effective == QStringLiteral("tiff")) return QStringLiteral("tif");
    if (effective == QStringLiteral("tif") || effective == QStringLiteral("png")
            || effective == QStringLiteral("bmp") || effective == QStringLiteral("webp")
            || effective == QStringLiteral("psd")) {
        return effective;
    }
    return {};
}

bool writeQtImage(QImage image, const QString& absolute, const QString& format, int quality,
                  QString* error) {
    const QByteArray formatUtf8 = format.toUtf8();
    if (!QImageWriter::supportedImageFormats().contains(formatUtf8)) {
        if (error) *error = QStringLiteral("Image format is not supported in this build: %1").arg(format);
        return false;
    }
    QSaveFile file(absolute);
    if (!file.open(QIODevice::WriteOnly)) {
        if (error) *error = file.errorString();
        return false;
    }
    QImageWriter writer(&file, formatUtf8);
    writer.setQuality(std::clamp(quality, 1, 100));
    if (!writer.write(image)) {
        file.cancelWriting();
        if (error) *error = writer.errorString();
        return false;
    }
    if (!file.commit()) {
        if (error) *error = file.errorString();
        return false;
    }
    return true;
}

}  // namespace

class OutputsDialog final : public QDialog {
public:
    explicit OutputsDialog(OutputController* controller, QWidget* parent = nullptr)
        : QDialog(parent), m_controller(controller) {
        setWindowTitle(QStringLiteral("Outputs"));
        setModal(false);
        resize(560, 500);
        auto* layout = new QVBoxLayout(this);
        m_summary = new QLabel(this);
        m_summary->setObjectName(QStringLiteral("mutedLabel"));
        layout->addWidget(m_summary);
        m_list = new QListWidget(this);
        m_list->setSelectionMode(QAbstractItemView::SingleSelection);
        layout->addWidget(m_list, 1);
        auto* actions = new QHBoxLayout();
        m_rename = new QPushButton(QStringLiteral("Rename..."), this);
        m_remove = new QPushButton(QStringLiteral("Remove"), this);
        actions->addWidget(m_rename);
        actions->addWidget(m_remove);
        actions->addStretch(1);
        layout->addLayout(actions);
        auto* exports = new QHBoxLayout();
        m_exportSelected = new QPushButton(QStringLiteral("Export Selected..."), this);
        m_exportAll = new QPushButton(QStringLiteral("Export All..."), this);
        exports->addWidget(m_exportSelected);
        exports->addWidget(m_exportAll);
        exports->addStretch(1);
        layout->addLayout(exports);
        auto* compare = new QGroupBox(QStringLiteral("Compare outputs (wipe)"), this);
        auto* form = new QFormLayout(compare);
        m_compare = new QCheckBox(QStringLiteral("Wipe compare outputs"), compare);
        form->addRow(m_compare);
        m_target = new QComboBox(compare);
        form->addRow(QStringLiteral("Compare with"), m_target);
        m_orientation = new QComboBox(compare);
        m_orientation->addItems(QStringList() << QStringLiteral("Vertical") << QStringLiteral("Horizontal"));
        form->addRow(QStringLiteral("Orientation"), m_orientation);
        m_split = new QSlider(Qt::Horizontal, compare);
        m_split->setRange(0, 100);
        m_split->setValue(50);
        form->addRow(QStringLiteral("Split"), m_split);
        m_splitLabel = new QLabel(compare);
        m_splitLabel->setObjectName(QStringLiteral("mutedLabel"));
        form->addRow(QString(), m_splitLabel);
        layout->addWidget(compare);
        auto* hint = new QLabel(QStringLiteral(
            "Stored outputs keep the toned pixels from when they were rendered; overlays and brush apply at display and export."), this);
        hint->setWordWrap(true);
        hint->setObjectName(QStringLiteral("mutedLabel"));
        layout->addWidget(hint);
        auto* closeRow = new QHBoxLayout();
        closeRow->addStretch(1);
        auto* closeButton = new QPushButton(QStringLiteral("Close"), this);
        closeRow->addWidget(closeButton);
        layout->addLayout(closeRow);

        connect(m_list, &QListWidget::currentRowChanged, this, [this](int row) {
            if (m_refreshing || row < 0) return;
            if (!m_controller->selectOutputAt(row)) return;
            updateSummary();
            updateTargets();
            if (m_compare->isChecked()) applyComparison();
        });
        connect(m_rename, &QPushButton::clicked, this, [this]() {
            const auto infos = m_controller->outputInfos();
            const int row = m_controller->selectedIndex();
            if (row < 0 || row >= static_cast<int>(infos.size())) return;
            bool ok = false;
            const QString text = QInputDialog::getText(
                this, translate_text(QStringLiteral("Rename Output")),
                translate_text(QStringLiteral("Output name:")), QLineEdit::Normal,
                infos[static_cast<size_t>(row)].label, &ok);
            if (ok && !text.trimmed().isEmpty()) m_controller->renameSelected(text);
            refresh();
        });
        connect(m_remove, &QPushButton::clicked, this, [this]() {
            m_controller->removeSelected();
            refresh();
        });
        connect(m_exportSelected, &QPushButton::clicked, this, [this]() {
            m_controller->exportSelectedInteractive();
        });
        connect(m_exportAll, &QPushButton::clicked, this, [this]() {
            m_controller->exportAllInteractive();
        });
        connect(closeButton, &QPushButton::clicked, this, &QDialog::close);
        connect(m_compare, &QCheckBox::toggled, this, [this]() { applyComparison(); });
        connect(m_target, &QComboBox::currentIndexChanged, this, [this]() {
            if (!m_refreshing) applyComparison();
        });
        connect(m_orientation, &QComboBox::currentIndexChanged, this, [this]() {
            if (!m_refreshing) applyComparison();
        });
        connect(m_split, &QSlider::valueChanged, this, [this](int value) {
            m_splitLabel->setText(translate_text(QStringLiteral("Split %1%")).arg(value));
            if (!m_refreshing) applyComparison();
        });
    }

    void refresh() {
        m_refreshing = true;
        const auto infos = m_controller->outputInfos();
        m_list->clear();
        for (const OutputInfo& info : infos) {
            auto* item = new QListWidgetItem(
                QStringLiteral("%1 — %2×%3 · %4").arg(info.label).arg(info.width).arg(info.height)
                    .arg(info.timestamp.toString(QStringLiteral("HH:mm:ss"))),
                m_list);
            item->setData(Qt::UserRole, info.id);
            item->setToolTip(info.settings);
        }
        const int selected = m_controller->selectedIndex();
        if (selected >= 0 && selected < m_list->count()) m_list->setCurrentRow(selected);
        updateSummary();
        updateTargets();
        const bool active = m_controller->comparisonActive();
        const QSignalBlocker compareBlock(m_compare);
        m_compare->setChecked(active);
        m_compare->setEnabled(infos.size() >= 2);
        {
            const QSignalBlocker targetBlock(m_target);
            const int secondId = m_controller->comparisonSecondId();
            int targetRow = secondId > 0 ? m_target->findData(secondId) : -1;
            if (targetRow < 0 && m_target->count() > 0) targetRow = 0;
            if (targetRow >= 0) m_target->setCurrentIndex(targetRow);
        }
        {
            const QSignalBlocker orientationBlock(m_orientation);
            m_orientation->setCurrentIndex(m_controller->comparisonOrientation() == 1 ? 1 : 0);
        }
        {
            const QSignalBlocker splitBlock(m_split);
            m_split->setValue(static_cast<int>(std::lround(m_controller->comparisonSplit() * 100.0)));
        }
        m_splitLabel->setText(translate_text(QStringLiteral("Split %1%")).arg(m_split->value()));
        m_rename->setEnabled(selected >= 0);
        m_remove->setEnabled(infos.size() >= 2 && selected >= 0);
        m_exportSelected->setEnabled(selected >= 0);
        m_exportAll->setEnabled(!infos.empty());
        m_refreshing = false;
    }

private:
    void updateSummary() {
        const auto infos = m_controller->outputInfos();
        const int selected = m_controller->selectedIndex();
        const QString selectedText = selected >= 0 && selected < static_cast<int>(infos.size())
            ? QStringLiteral("#%1").arg(infos[static_cast<size_t>(selected)].id) : QStringLiteral("—");
        const double mib = static_cast<double>(m_controller->totalBytes()) / (1024.0 * 1024.0);
        m_summary->setText(translate_text(
            QStringLiteral("Outputs: %1/%2 · selected %3 · %4 MiB"))
            .arg(static_cast<int>(infos.size())).arg(OutputController::kMaxOutputs).arg(selectedText)
            .arg(mib, 0, 'f', 1));
    }

    void updateTargets() {
        const QSignalBlocker blocker(m_target);
        const int selected = m_controller->selectedIndex();
        const int previousId = m_target->currentData().toInt();
        const auto infos = m_controller->outputInfos();
        m_target->clear();
        for (int i = 0; i < static_cast<int>(infos.size()); ++i) {
            if (i == selected) continue;
            m_target->addItem(infos[static_cast<size_t>(i)].label, infos[static_cast<size_t>(i)].id);
        }
        if (previousId > 0) {
            const int row = m_target->findData(previousId);
            if (row >= 0) m_target->setCurrentIndex(row);
        }
        m_target->setEnabled(infos.size() >= 2);
    }

    void applyComparison() {
        if (m_refreshing) return;
        const int first = m_controller->selectedIndex();
        const int secondId = m_target->currentData().toInt();
        const auto infos = m_controller->outputInfos();
        int second = -1;
        for (int i = 0; i < static_cast<int>(infos.size()); ++i) {
            if (infos[static_cast<size_t>(i)].id == secondId) { second = i; break; }
        }
        const bool enabled = m_compare->isChecked() && first >= 0 && second >= 0 && first != second;
        m_controller->setComparison(first, second, enabled, m_orientation->currentIndex(),
                                    m_split->value() / 100.0);
    }

    OutputController* m_controller = nullptr;
    QListWidget* m_list = nullptr;
    QLabel* m_summary = nullptr;
    QPushButton* m_rename = nullptr;
    QPushButton* m_remove = nullptr;
    QPushButton* m_exportSelected = nullptr;
    QPushButton* m_exportAll = nullptr;
    QCheckBox* m_compare = nullptr;
    QComboBox* m_target = nullptr;
    QComboBox* m_orientation = nullptr;
    QSlider* m_split = nullptr;
    QLabel* m_splitLabel = nullptr;
    bool m_refreshing = false;
};

OutputController::OutputController(of_session_t* session, CanvasWidget* canvas, QWidget* parent,
                                   Callbacks callbacks)
    : QObject(parent), m_session(session), m_canvas(canvas), m_parent(parent),
      m_callbacks(std::move(callbacks)) {
    if (m_session) {
        if (of_fuse_options_init_defaults(&m_pendingOpts) != OF_STATUS_OK) m_pendingOpts = of_fuse_options_t{};
    }
}

OutputController::~OutputController() = default;

void OutputController::addToMenu(QMenu* menu) {
    if (!menu) return;
    QAction* action = new QAction(QStringLiteral("Outputs..."), menu);
    action->setToolTip(QStringLiteral("Manage retained outputs, export, and compare outputs."));
    QObject::connect(action, &QAction::triggered, this, [this]() { showDialog(); });
    menu->addAction(action);
}

void OutputController::exportSelectedInteractive() {
    if (!m_callbacks.exportSelectedInteractive) return;
    if (selectedIndex() < 0) return;
    m_callbacks.exportSelectedInteractive();
}

void OutputController::exportAllInteractive() {
    if (!m_callbacks.exportAllInteractive) return;
    const QString folder = QFileDialog::getExistingDirectory(
        m_parent, translate_text(QStringLiteral("Export All Outputs")), QDir::homePath());
    if (folder.isEmpty()) return;
    QString error;
    if (!m_callbacks.exportAllInteractive(folder, &error)) {
        if (m_parent) {
            QMessageBox::warning(m_parent, translate_text(QStringLiteral("Export failed")),
                                 translate_text(error));
        }
    }
}

void OutputController::showDialog() {
    if (!m_dialog) {
        m_dialog = new OutputsDialog(this, m_parent);
        QObject::connect(m_dialog, &QObject::destroyed, this, [this]() {
            m_dialog = nullptr;
        });
        m_dialog->refresh();
    }
    m_dialog->refresh();
    m_dialog->show();
    m_dialog->raise();
    m_dialog->activateWindow();
}

int OutputController::outputCount() const { return static_cast<int>(m_outputs.size()); }

int OutputController::indexForId(int id) const {
    for (int i = 0; i < static_cast<int>(m_outputs.size()); ++i) {
        if (m_outputs[static_cast<size_t>(i)].id == id) return i;
    }
    return -1;
}

int OutputController::selectedIndexInternal() const {
    const int index = indexForId(m_selectedId);
    if (index >= 0) return index;
    return m_outputs.empty() ? -1 : 0;
}

int OutputController::selectedIndex() const { return selectedIndexInternal(); }

OutputController::Entry* OutputController::selectedEntry() {
    const int index = selectedIndexInternal();
    return index >= 0 ? &m_outputs[static_cast<size_t>(index)] : nullptr;
}

const OutputController::Entry* OutputController::selectedEntry() const {
    const int index = selectedIndexInternal();
    return index >= 0 ? &m_outputs[static_cast<size_t>(index)] : nullptr;
}

OutputController::Entry* OutputController::entryForId(int id) {
    const int index = indexForId(id);
    return index >= 0 ? &m_outputs[static_cast<size_t>(index)] : nullptr;
}

const OutputController::Entry* OutputController::entryForId(int id) const {
    const int index = indexForId(id);
    return index >= 0 ? &m_outputs[static_cast<size_t>(index)] : nullptr;
}

qint64 OutputController::totalBytes() const {
    qint64 total = 0;
    for (const Entry& entry : m_outputs) total += imageBytes(entry.image);
    return total;
}

std::vector<OutputInfo> OutputController::outputInfos() const {
    std::vector<OutputInfo> infos;
    infos.reserve(m_outputs.size());
    for (const Entry& entry : m_outputs) {
        OutputInfo info;
        info.id = entry.id;
        info.label = entry.label;
        info.method = entry.method;
        info.settings = entry.settings;
        info.width = entry.width;
        info.height = entry.height;
        info.bitsPerSample = entry.bitsPerSample;
        info.timestamp = entry.timestamp;
        infos.push_back(std::move(info));
    }
    return infos;
}

int OutputController::selectedBits(of_session_t* session) {
    if (!session || of_session_frame_count(session) <= 0) return 8;
    of_tiff_info_t info{};
    if (of_session_frame_info(session, 0, &info) != OF_STATUS_OK) return 8;
    return info.bits_per_sample > 8 ? 16 : 8;
}

QString OutputController::formatFromIndex(int index) {
    switch (index) {
        case 1: return QStringLiteral("png");
        case 2: return QStringLiteral("jpg");
        case 3: return QStringLiteral("bmp");
        case 4: return QStringLiteral("webp");
        case 5: return QStringLiteral("psd");
        default: return QStringLiteral("tif");
    }
}

QString OutputController::extensionFromIndex(int index) {
    switch (index) {
        case 1: return QStringLiteral("png");
        case 2: return QStringLiteral("jpg");
        case 3: return QStringLiteral("bmp");
        case 4: return QStringLiteral("webp");
        case 5: return QStringLiteral("psd");
        default: return QStringLiteral("tif");
    }
}

QString OutputController::buildLabel(const of_fuse_options_t& opts, int id) const {
    QString method = QStringLiteral("openfocus_b");
    switch (opts.method) {
        case 0: method = QStringLiteral("openfocus_a"); break;
        case 2: method = QStringLiteral("openfocus_c"); break;
        default: break;
    }
    QString label = QStringLiteral("#%1 · %2 · r%3 f%4 s%5")
        .arg(id).arg(method).arg(opts.radius).arg(opts.feather).arg(opts.smoothing, 0, 'f', 1);
    QStringList extras;
    if (opts.flags != 0) extras << QStringLiteral("exposure");
    if (opts.align_mode == 1) extras << QStringLiteral("ecc");
    else if (opts.align_mode == 2) extras << QStringLiteral("openfocus");
    if (opts.reverse_order != 0) extras << QStringLiteral("reverse");
    if (opts.base_frame_correct != 0) extras << QStringLiteral("base");
    if (opts.sharpen_output != 0) extras << QStringLiteral("sharpen %1%").arg(opts.sharpen_strength);
    if (!extras.isEmpty()) label += QStringLiteral(" · ") + extras.join(QStringLiteral(", "));
    return label;
}

void OutputController::beginRender(const of_fuse_options_t& opts) {
    m_pendingOpts = opts;
    m_pendingValid = true;
    m_liveId = -1;
    applyCanvas();
}

bool OutputController::recordCompleted(int width, int height) {
    if (!m_session) return false;
    if (width <= 0 || height <= 0) {
        if (m_canvas) {
            width = m_canvas->outputWidth();
            height = m_canvas->outputHeight();
        }
    }
    if (width <= 0 || height <= 0) return false;
    QString captureError;
    QImage image = session_output_image(m_session, width, height, false, 0, 0, 0, 0, &captureError);
    if (image.isNull()) return false;
    of_fuse_options_t opts = m_pendingOpts;
    if (!m_pendingValid) of_fuse_options_init_defaults(&opts);
    Entry entry;
    entry.id = m_nextId++;
    entry.label = buildLabel(opts, entry.id);
    entry.method = opts.method == 0 ? QStringLiteral("openfocus_a")
        : opts.method == 2 ? QStringLiteral("openfocus_c") : QStringLiteral("openfocus_b");
    entry.settings = entry.label;
    entry.width = width;
    entry.height = height;
    entry.bitsPerSample = selectedBits(m_session);
    entry.timestamp = QDateTime::currentDateTime();
    entry.image = std::move(image);
    m_outputs.push_back(std::move(entry));
    m_selectedId = m_outputs.back().id;
    m_liveId = m_selectedId;
    m_pendingValid = false;
    m_compareEnabled = false;
    m_compareFirstId = -1;
    m_compareSecondId = -1;
    enforceLimits();
    applyCanvas();
    refreshDialog();
    return true;
}

void OutputController::removeOldest() {
    if (m_outputs.empty()) return;
    const int removedId = m_outputs.front().id;
    m_outputs.erase(m_outputs.begin());
    if (removedId == m_liveId) m_liveId = -1;
    if (removedId == m_selectedId) {
        m_selectedId = m_outputs.empty() ? -1 : m_outputs.front().id;
    }
    if (removedId == m_compareFirstId || removedId == m_compareSecondId) {
        m_compareEnabled = false;
        m_compareFirstId = -1;
        m_compareSecondId = -1;
    }
}

void OutputController::enforceLimits() {
    while (static_cast<int>(m_outputs.size()) > kMaxOutputs) removeOldest();
    while (m_outputs.size() > 1 && totalBytes() > kMaxBytes) removeOldest();
}

bool OutputController::refreshLiveEntry() {
    Entry* entry = entryForId(m_liveId);
    if (!entry || !m_session) return entry != nullptr;
    QString error;
    const QImage image = session_output_image(m_session, entry->width, entry->height, false,
                                               0, 0, 0, 0, &error);
    if (!image.isNull()) entry->image = image;
    return !entry->image.isNull();
}

void OutputController::applyCanvas() {
    if (!m_canvas) return;
    if (m_compareEnabled) {
        const int firstIndex = indexForId(m_compareFirstId);
        const int secondIndex = indexForId(m_compareSecondId);
        if (firstIndex >= 0 && secondIndex >= 0 && firstIndex != secondIndex) {
            bool refreshed = false;
            if (!refreshed && m_compareFirstId == m_liveId) refreshed = refreshLiveEntry();
            if (!refreshed && m_compareSecondId == m_liveId) refreshed = refreshLiveEntry();
            const Entry& first = m_outputs[static_cast<size_t>(firstIndex)];
            const Entry& second = m_outputs[static_cast<size_t>(secondIndex)];
            if (!first.image.isNull() && !second.image.isNull()) {
                m_canvas->setOutputComparison(first.image, second.image, true,
                                              m_compareOrientation, m_compareSplit);
                return;
            }
        }
        m_compareEnabled = false;
    }
    m_canvas->setOutputComparison(QImage(), QImage(), false, m_compareOrientation, m_compareSplit);
    const Entry* entry = selectedEntry();
    if (entry && entry->id != m_liveId && !entry->image.isNull()) {
        m_canvas->setStoredOutput(entry->image);
    } else {
        m_canvas->setStoredOutput(QImage());
    }
}

bool OutputController::selectOutputAt(int index) {
    if (index < 0 || index >= static_cast<int>(m_outputs.size())) return false;
    m_selectedId = m_outputs[static_cast<size_t>(index)].id;
    applyCanvas();
    refreshDialog();
    return true;
}

bool OutputController::removeOutputAt(int index, bool force, bool* protectedOut, QString* error) {
    (void)force;
    if (protectedOut) *protectedOut = false;
    if (error) error->clear();
    if (index < 0 || index >= static_cast<int>(m_outputs.size())) {
        if (error) *error = QStringLiteral("No output at index %1").arg(index);
        return false;
    }
    if (m_outputs.size() <= 1) {
        if (error) *error = QStringLiteral("Cannot delete the last stored output.");
        return false;
    }
    const int removedId = m_outputs[static_cast<size_t>(index)].id;
    m_outputs.erase(m_outputs.begin() + index);
    if (removedId == m_liveId) m_liveId = -1;
    if (removedId == m_compareFirstId || removedId == m_compareSecondId) {
        m_compareEnabled = false;
        m_compareFirstId = -1;
        m_compareSecondId = -1;
    }
    const int fallback = std::min(index, static_cast<int>(m_outputs.size()) - 1);
    m_selectedId = m_outputs[static_cast<size_t>(fallback)].id;
    applyCanvas();
    refreshDialog();
    if (m_callbacks.setStatus) m_callbacks.setStatus(QStringLiteral("Output removed"));
    return true;
}

bool OutputController::removeSelected() {
    return removeOutputAt(selectedIndexInternal(), false, nullptr, nullptr);
}

bool OutputController::renameSelected(const QString& label) {
    Entry* entry = selectedEntry();
    if (!entry) return false;
    const QString trimmed = label.trimmed().left(kMaxLabelChars);
    if (trimmed.isEmpty()) return false;
    entry->label = trimmed;
    refreshDialog();
    if (m_callbacks.setStatus) m_callbacks.setStatus(QStringLiteral("Output renamed"));
    return true;
}

bool OutputController::setComparison(int firstIndex, int secondIndex, bool enabled,
                                     int orientation, double split) {
    m_compareOrientation = orientation == 1 ? 1 : 0;
    m_compareSplit = std::clamp(split, 0.0, 1.0);
    if (!enabled || firstIndex < 0 || secondIndex < 0
            || firstIndex >= static_cast<int>(m_outputs.size())
            || secondIndex >= static_cast<int>(m_outputs.size())
            || firstIndex == secondIndex) {
        m_compareEnabled = false;
        m_compareFirstId = -1;
        m_compareSecondId = -1;
    } else {
        m_compareFirstId = m_outputs[static_cast<size_t>(firstIndex)].id;
        m_compareSecondId = m_outputs[static_cast<size_t>(secondIndex)].id;
        m_compareEnabled = true;
    }
    applyCanvas();
    return true;
}

bool OutputController::comparisonActive() const { return m_compareEnabled; }
int OutputController::comparisonFirstId() const { return m_compareFirstId; }
int OutputController::comparisonSecondId() const { return m_compareSecondId; }
int OutputController::comparisonOrientation() const { return m_compareOrientation; }
double OutputController::comparisonSplit() const { return m_compareSplit; }

void OutputController::refreshDialog() {
    if (m_dialog) m_dialog->refresh();
}

void OutputController::setStatus(const QString& text) const {
    if (m_callbacks.setStatus) m_callbacks.setStatus(text);
}

void OutputController::clear() {
    m_outputs.clear();
    m_selectedId = -1;
    m_liveId = -1;
    m_compareEnabled = false;
    m_compareFirstId = -1;
    m_compareSecondId = -1;
    m_pendingValid = false;
    if (m_canvas) {
        m_canvas->setOutputComparison(QImage(), QImage(), false, m_compareOrientation, m_compareSplit);
        m_canvas->setStoredOutput(QImage());
    }
    refreshDialog();
}

void OutputController::fillControlSnapshot(ControlSnapshot* snapshot) const {
    if (!snapshot) return;
    snapshot->outputs.clear();
    for (const Entry& entry : m_outputs) {
        ControlOutputInfo info;
        info.id = entry.id;
        info.label = entry.label;
        info.method = entry.method;
        info.width = entry.width;
        info.height = entry.height;
        info.bits_per_sample = entry.bitsPerSample;
        snapshot->outputs.push_back(std::move(info));
    }
    snapshot->selectedOutput = selectedIndexInternal();
}

bool OutputController::entryImageForExport(const Entry& entry, bool cropActive, int cropX, int cropY,
                                          int cropW, int cropH, QImage* image, QString* error) {
    if (!image) return false;
    if (entry.id == m_liveId && m_session) {
        const bool cropped = cropActive && cropW > 0 && cropH > 0;
        *image = session_output_image(m_session, entry.width, entry.height, cropped,
                                      cropX, cropY, cropW, cropH, error);
        if (image->isNull()) {
            if (error && error->isEmpty()) {
                *error = QStringLiteral("Could not render the full-resolution output image.");
            }
            return false;
        }
        return true;
    }
    *image = entry.image;
    if (image->isNull()) {
        if (error) *error = QStringLiteral("Could not render the full-resolution output image.");
        return false;
    }
    return cropStoredImage(image, cropActive, cropX, cropY, cropW, cropH, error);
}

bool OutputController::exportEntryImage(const Entry& entry, const QString& path, const QString& format,
                                        int quality, bool cropActive, int cropX, int cropY, int cropW,
                                        int cropH, QString* error) {
    QImage image;
    if (!entryImageForExport(entry, cropActive, cropX, cropY, cropW, cropH, &image, error)) return false;
    image = composeOverlays(m_parent, std::move(image));
    if (image.isNull()) {
        if (error) *error = QStringLiteral("Could not render the full-resolution output image.");
        return false;
    }
    if (!write_annotated_image(image, path, format, quality,
                               session_output_calibration_um(m_session))) {
        if (error) *error = QStringLiteral("Could not write annotated output image.");
        return false;
    }
    return true;
}

bool OutputController::exportSelected(const QString& path, int formatIndex, int quality,
                                      bool cropActive, int cropX, int cropY, int cropW, int cropH,
                                      QString* error) {
    return exportAt(selectedIndexInternal(), path, formatIndex, quality, cropActive,
                    cropX, cropY, cropW, cropH, error);
}

bool OutputController::exportAt(int index, const QString& path, int formatIndex, int quality,
                                bool cropActive, int cropX, int cropY, int cropW, int cropH,
                                QString* error) {
    if (error) error->clear();
    if (index < 0 || index >= static_cast<int>(m_outputs.size())) {
        if (error) *error = QStringLiteral("No output at index %1").arg(index);
        return false;
    }
    const Entry* entry = &m_outputs[static_cast<size_t>(index)];
    const QString absolute = QFileInfo(path).absoluteFilePath();
    const QString suffix = QFileInfo(absolute).suffix().toLower();
    const QString effective = suffix.isEmpty() ? formatFromIndex(formatIndex) : suffix;
    if (entry->id == m_liveId && m_session) {
        const bool cropped = cropActive && cropW > 0 && cropH > 0;
        if (!overlaysActive(m_parent)
                && (effective == QStringLiteral("tif") || effective == QStringLiteral("tiff")
                    || effective == QStringLiteral("png"))) {
            const QByteArray utf8 = absolute.toUtf8();
            const of_status_t rc = effective == QStringLiteral("png")
                ? (cropped
                    ? of_session_export_output_region_png(m_session, cropX, cropY, cropW, cropH, utf8.constData())
                    : of_session_export_output_png(m_session, utf8.constData()))
                : (cropped
                    ? of_session_export_output_region_tiff(m_session, cropX, cropY, cropW, cropH, utf8.constData())
                    : of_session_export_output_tiff(m_session, utf8.constData()));
            if (rc != OF_STATUS_OK) {
                if (error) *error = QString::fromUtf8(of_last_error_message());
                return false;
            }
            setStatus(QStringLiteral("Exported %1").arg(QFileInfo(absolute).fileName()));
            return true;
        }
    }
    const QString format = normalizeFormat(effective);
    if (format.isEmpty()) {
        if (error) *error = QStringLiteral("Unsupported image format: %1").arg(effective);
        return false;
    }
    QImage image;
    if (!entryImageForExport(*entry, cropActive, cropX, cropY, cropW, cropH, &image, error)) return false;
    image = composeOverlays(m_parent, std::move(image));
    if (image.isNull()) {
        if (error) *error = QStringLiteral("Could not render the full-resolution output image.");
        return false;
    }
    if (overlaysActive(m_parent) || format == QStringLiteral("tif") || format == QStringLiteral("psd")) {
        if (!write_annotated_image(image, absolute, format, quality,
                                   session_output_calibration_um(m_session))) {
            if (error) *error = QStringLiteral("Could not write annotated output image.");
            return false;
        }
    } else if (!writeQtImage(image, absolute, format, quality, error)) {
        return false;
    }
    setStatus(QStringLiteral("Exported %1").arg(QFileInfo(absolute).fileName()));
    return true;
}

bool OutputController::exportAll(const QString& folder, int formatIndex, int quality,
                                 bool cropActive, int cropX, int cropY, int cropW, int cropH,
                                 QString* error) {
    if (error) error->clear();
    if (m_outputs.empty()) {
        if (error) *error = QStringLiteral("Render a stack before exporting.");
        return false;
    }
    if (folder.trimmed().isEmpty()) {
        if (error) *error = QStringLiteral("Choose an output folder.");
        return false;
    }
    const QString root = QDir(folder).absolutePath();
    if (!QDir().mkpath(root)) {
        if (error) *error = QStringLiteral("Could not create output folder: %1").arg(root);
        return false;
    }
    const QString format = normalizeFormat(extensionFromIndex(formatIndex));
    if (format.isEmpty()) {
        if (error) *error = QStringLiteral("Unsupported image format.");
        return false;
    }
    if (indexForId(m_liveId) >= 0) refreshLiveEntry();
    int written = 0;
    for (const Entry& entry : m_outputs) {
        const QString name = QStringLiteral("output-%1.%2")
            .arg(entry.id, 3, 10, QLatin1Char('0')).arg(extensionFromIndex(formatIndex));
        const QString path = QDir(root).filePath(name);
        QString entryError;
        if (!exportEntryImage(entry, path, format, quality, cropActive, cropX, cropY, cropW, cropH,
                              &entryError)) {
            if (error) *error = QStringLiteral("Could not export %1: %2").arg(name, entryError);
            return false;
        }
        ++written;
    }
    setStatus(QStringLiteral("Exported %1 output(s) to %2").arg(written).arg(root));
    return true;
}

bool OutputController::runSmoke(const std::function<bool(int, int)>& renderVariant,
                                const QString& basePath, QString* error) {
    auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };
    if (outputCount() < 1) return fail(QStringLiteral("initial output missing"));
    const QString firstPath = basePath + QStringLiteral("-first.png");
    const QString secondPath = basePath + QStringLiteral("-second.png");
    const QString selectedPath = basePath + QStringLiteral("-selected.png");
    const QString allDir = basePath + QStringLiteral("-all");
    auto cleanup = [&]() {
        QFile::remove(firstPath);
        QFile::remove(secondPath);
        QFile::remove(selectedPath);
        QDir(allDir).removeRecursively();
    };
    if (!exportSelected(firstPath, 1, 90, false, 0, 0, 0, 0, error)) {
        cleanup();
        return false;
    }
    const QByteArray firstBytes = readBytes(firstPath);
    if (firstBytes.isEmpty()) { cleanup(); return fail(QStringLiteral("baseline export failed")); }

    if (!renderVariant(2, 11)) { cleanup(); return fail(QStringLiteral("second output render failed")); }
    if (outputCount() < 2 || selectedIndex() != outputCount() - 1) {
        cleanup();
        return fail(QStringLiteral("second output was not appended/selected"));
    }
    if (!exportSelected(secondPath, 1, 90, false, 0, 0, 0, 0, error)) {
        cleanup();
        return false;
    }
    const QByteArray secondBytes = readBytes(secondPath);
    if (secondBytes.isEmpty() || secondBytes == firstBytes) {
        cleanup();
        return fail(QStringLiteral("second output export did not change"));
    }

    if (!selectOutputAt(0)) { cleanup(); return fail(QStringLiteral("first output selection failed")); }
    if (!exportSelected(selectedPath, 1, 90, false, 0, 0, 0, 0, error)) {
        cleanup();
        return false;
    }
    const QByteArray selectedBytes = readBytes(selectedPath);
    if (selectedBytes.isEmpty() || selectedBytes == secondBytes) {
        cleanup();
        return fail(QStringLiteral("output selection did not change export bytes"));
    }
    if (!samePixels(firstPath, selectedPath)) {
        cleanup();
        return fail(QStringLiteral("stored output pixels differ from live output"));
    }
    if (!renameSelected(QStringLiteral("Smoke output")) || outputInfos().at(0).label != QStringLiteral("Smoke output")) {
        cleanup();
        return fail(QStringLiteral("output rename failed"));
    }
    const int beforeRemove = outputCount();
    if (!removeSelected() || outputCount() != beforeRemove - 1 || selectedIndex() < 0) {
        cleanup();
        return fail(QStringLiteral("output removal/fallback failed"));
    }
    const int oldestId = outputInfos().front().id;
    for (int i = 0; i < kMaxOutputs; ++i) {
        if (!renderVariant(1 + (i % 2), 6 + i)) {
            cleanup();
            return fail(QStringLiteral("render for bounded output store failed"));
        }
    }
    if (outputCount() != kMaxOutputs || outputCount() > kMaxOutputs) {
        cleanup();
        return fail(QStringLiteral("output count cap not enforced"));
    }
    if (!m_outputs.empty() && m_outputs.front().id <= oldestId) {
        cleanup();
        return fail(QStringLiteral("oldest output was not evicted"));
    }
    if (outputCount() > 1 && totalBytes() > kMaxBytes) {
        cleanup();
        return fail(QStringLiteral("output byte cap not enforced"));
    }
    ControlSnapshot controlSnapshot;
    fillControlSnapshot(&controlSnapshot);
    if (static_cast<int>(controlSnapshot.outputs.size()) != outputCount()
            || controlSnapshot.selectedOutput != selectedIndex()) {
        cleanup();
        return fail(QStringLiteral("control output snapshot mismatch"));
    }
    if (outputCount() < 2) { cleanup(); return fail(QStringLiteral("need two outputs for compare")); }

    const int firstCompare = outputCount() - 2;
    const int secondCompare = outputCount() - 1;
    if (!selectOutputAt(firstCompare)) { cleanup(); return fail(QStringLiteral("compare selection failed")); }
    QByteArray singleRgba;
    quint32 singleChecksum = 0;
    if (!m_canvas || !m_canvas->renderInto(160, 120, &singleRgba, &singleChecksum)) {
        cleanup();
        return fail(QStringLiteral("single output preview failed"));
    }
    if (!setComparison(firstCompare, secondCompare, true, 0, 0.5)
            || !m_canvas->outputComparisonActive()) {
        cleanup();
        return fail(QStringLiteral("output wipe enable failed"));
    }
    QByteArray wipeRgba;
    quint32 wipeChecksum = 0;
    if (!m_canvas->renderInto(160, 120, &wipeRgba, &wipeChecksum)) {
        cleanup();
        return fail(QStringLiteral("output wipe preview failed"));
    }
    if (wipeChecksum == singleChecksum || wipeRgba == singleRgba) {
        cleanup();
        return fail(QStringLiteral("output wipe result was not distinct"));
    }
    if (!setComparison(firstCompare, secondCompare, false, 0, 0.5)) {
        cleanup();
        return fail(QStringLiteral("output wipe disable failed"));
    }

    QDir(allDir).removeRecursively();
    if (!exportAll(allDir, 1, 90, false, 0, 0, 0, 0, error)) {
        cleanup();
        return false;
    }
    const QStringList files = QDir(allDir).entryList(QStringList() << QStringLiteral("output-*.png"), QDir::Files);
    if (files.size() != outputCount()) {
        cleanup();
        return fail(QStringLiteral("export all did not write every output"));
    }
    if (files.size() >= 2) {
        const QString first = QDir(allDir).filePath(files.at(0));
        const QString second = QDir(allDir).filePath(files.at(1));
        if (samePixels(first, second)) {
            cleanup();
            return fail(QStringLiteral("export all outputs were not distinct"));
        }
    }
    if (!selectOutputAt(outputCount() - 1)) {
        cleanup();
        return fail(QStringLiteral("final output selection failed"));
    }
    cleanup();
    return true;
}

bool run_outputs_smoke_or_exit(OutputController* outputs,
                               const std::function<bool(int, int)>& renderVariant,
                               const QString& basePath) {
    if (!outputs || !renderVariant) {
        std::fprintf(stderr, "smoke: outputs failed: controller unavailable\n");
        QCoreApplication::exit(2);
        return false;
    }
    QString error;
    if (!outputs->runSmoke(renderVariant, basePath, &error)) {
        std::fprintf(stderr, "smoke: outputs failed: %s\n", qPrintable(error));
        QCoreApplication::exit(2);
        return false;
    }
    return true;
}

}  // namespace openfocus::native_gui
