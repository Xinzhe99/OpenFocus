#pragma once

#include <QJsonObject>
#include <QJsonValue>
#include <QList>
#include <QString>
#include <QStringList>
#include <functional>
#include <memory>
#include <vector>

#include "openfocus_c_api.h"

class QObject;

namespace openfocus::native_gui {

struct ControlOutputInfo {
    int id = 0;
    QString label;
    QString method;
    int width = 0;
    int height = 0;
    int bits_per_sample = 8;
};

struct ControlSnapshot {
    of_session_t* session = nullptr;
    QStringList stackPaths;
    QList<int> excludedFrames;
    int frameCount = 0;
    int outputWidth = 0;
    int outputHeight = 0;
    int renderId = 0;
    int methodIndex = 1;
    int alignIndex = 0;
    bool outputReady = false;
    bool batchActive = false;
    bool renderBusy = false;
    std::vector<ControlOutputInfo> outputs;
    int selectedOutput = -1;
    int radius = 8;
    int feather = 3;
    double smoothing = 4.0;
    bool exposureMatch = false;
    bool exposureRgb = false;
    bool baseCorrect = false;
    bool reverseOrder = false;
    bool sharpenOutput = false;
    int sharpenStrength = 100;
    bool previewDefault = false;
    int threadCount = 0;
    QString projectPath;
    bool projectDirty = false;
    int loadId = 0;
    int loadBaseline = 0;
    bool loadFinished = true;
    QString loadError;
};

struct ControlErrorInfo {
    QString code = QStringLiteral("invalid_argument");
    QString message;
    QString hint;
};

struct ControlCommandResult {
    bool ok = true;
    QString errorCode;
    QString errorMessage;
    QString errorHint;
    QJsonObject result;
};

struct ControlHost {
    std::function<ControlSnapshot()> snapshot;
    std::function<void(const QStringList& paths)> stackLoad;
    std::function<void()> stackClear;
    std::function<bool(const QList<int>& excluded, ControlErrorInfo* error)> stackInclude;
    std::function<bool(const QString& id, const QJsonObject& parameters, ControlErrorInfo* error)> methodSet;
    std::function<bool(const QString& id, const QJsonObject& parameters, ControlErrorInfo* error)> alignSet;
    std::function<bool(const QString& name, const QJsonValue& value, QJsonValue* normalized,
                       ControlErrorInfo* error)> optionSet;
    std::function<bool(bool preview, ControlErrorInfo* error)> renderStart;
    std::function<bool(bool* cancelling, ControlErrorInfo* error)> renderCancel;
    std::function<bool(int index, ControlErrorInfo* error)> outputSelect;
    std::function<bool(int index, ControlErrorInfo* error)> outputDisplay;
    std::function<bool(int index, const QString& path, QString* writtenPath,
                       ControlErrorInfo* error)> outputExport;
    std::function<bool(int index, bool force, bool* protectedOut,
                       ControlErrorInfo* error)> outputDelete;
    std::function<bool(bool* cancelling, ControlErrorInfo* error)> batchCancel;
    std::function<bool(const QString& path, QString* savedPath, ControlErrorInfo* error)> projectSave;
    std::function<bool(const QString& path, bool force, ControlErrorInfo* error)> projectOpen;
};

class ControlServer {
public:
    static std::unique_ptr<ControlServer> start(QObject* window, const QString& socketName,
                                                std::function<ControlSnapshot()> snapshot,
                                                QString* error,
                                                ControlHost host = ControlHost{});
    ~ControlServer();
    ControlServer(const ControlServer&) = delete;
    ControlServer& operator=(const ControlServer&) = delete;

    QString socketName() const;

private:
    struct Impl;
    explicit ControlServer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

} // namespace openfocus::native_gui
