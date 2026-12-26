#pragma once

#include <QDateTime>
#include <QImage>
#include <QObject>
#include <QString>
#include <QStringList>

#include <functional>
#include <vector>

#include "openfocus_c_api.h"

class QMenu;
class QWidget;
class CanvasWidget;

namespace openfocus::native_gui {

struct ControlSnapshot;

struct OutputInfo {
    int id = 0;
    QString label;
    QString method;
    QString settings;
    int width = 0;
    int height = 0;
    int bitsPerSample = 8;
    QDateTime timestamp;
};

class OutputController final : public QObject {
public:
    static constexpr int kMaxOutputs = 8;
    static constexpr qint64 kMaxBytes = 256LL * 1024LL * 1024LL;

    struct Callbacks {
        std::function<void(const QString&)> setStatus;
        std::function<void()> exportSelectedInteractive;
        std::function<bool(const QString& folder, QString* error)> exportAllInteractive;
    };

    OutputController(of_session_t* session, CanvasWidget* canvas, QWidget* parent,
                     Callbacks callbacks = Callbacks{});
    ~OutputController() override;
    OutputController(const OutputController&) = delete;
    OutputController& operator=(const OutputController&) = delete;

    void addToMenu(QMenu* menu);
    void showDialog();
    void exportSelectedInteractive();
    void exportAllInteractive();
    void clear();
    void beginRender(const of_fuse_options_t& opts);
    bool recordCompleted(int width, int height);

    int outputCount() const;
    int selectedIndex() const;
    qint64 totalBytes() const;
    std::vector<OutputInfo> outputInfos() const;
    bool selectOutputAt(int index);
    bool removeOutputAt(int index, bool force, bool* protectedOut, QString* error);
    bool removeSelected();
    bool renameSelected(const QString& label);
    bool setComparison(int firstIndex, int secondIndex, bool enabled, int orientation, double split);

    bool comparisonActive() const;
    int comparisonFirstId() const;
    int comparisonSecondId() const;
    int comparisonOrientation() const;
    double comparisonSplit() const;

    void fillControlSnapshot(ControlSnapshot* snapshot) const;

    bool exportSelected(const QString& path, int formatIndex, int quality,
                        bool cropActive, int cropX, int cropY, int cropW, int cropH,
                        QString* error);
    bool exportAt(int index, const QString& path, int formatIndex, int quality,
                  bool cropActive, int cropX, int cropY, int cropW, int cropH,
                  QString* error);
    bool exportAll(const QString& folder, int formatIndex, int quality,
                   bool cropActive, int cropX, int cropY, int cropW, int cropH,
                   QString* error);

    bool runSmoke(const std::function<bool(int method, int radius)>& renderVariant,
                  const QString& basePath, QString* error);

private:
    struct Entry {
        int id = 0;
        QString label;
        QString method;
        QString settings;
        int width = 0;
        int height = 0;
        int bitsPerSample = 8;
        QDateTime timestamp;
        QImage image;
    };
    int selectedIndexInternal() const;
    int indexForId(int id) const;
    Entry* selectedEntry();
    const Entry* selectedEntry() const;
    Entry* entryForId(int id);
    const Entry* entryForId(int id) const;
    void enforceLimits();
    void removeOldest();
    void applyCanvas();
    void refreshDialog();
    void setStatus(const QString& text) const;
    bool refreshLiveEntry();
    bool entryImageForExport(const Entry& entry, bool cropActive, int cropX, int cropY,
                             int cropW, int cropH, QImage* image, QString* error);
    bool exportEntryImage(const Entry& entry, const QString& path, const QString& format,
                          int quality, bool cropActive, int cropX, int cropY, int cropW, int cropH,
                          QString* error);
    QString buildLabel(const of_fuse_options_t& opts, int id) const;
    static QString formatFromIndex(int index);
    static QString extensionFromIndex(int index);
    static int selectedBits(of_session_t* session);

    of_session_t* m_session = nullptr;
    CanvasWidget* m_canvas = nullptr;
    QWidget* m_parent = nullptr;
    Callbacks m_callbacks;
    std::vector<Entry> m_outputs;
    int m_selectedId = -1;
    int m_liveId = -1;
    int m_nextId = 1;
    bool m_pendingValid = false;
    of_fuse_options_t m_pendingOpts{};
    bool m_compareEnabled = false;
    int m_compareFirstId = -1;
    int m_compareSecondId = -1;
    int m_compareOrientation = 0;
    double m_compareSplit = 0.5;
    class OutputsDialog* m_dialog = nullptr;
};

bool run_outputs_smoke_or_exit(OutputController* outputs,
                               const std::function<bool(int method, int radius)>& renderVariant,
                               const QString& basePath);

}  // namespace openfocus::native_gui
