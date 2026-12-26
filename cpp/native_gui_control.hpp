#pragma once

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
    std::vector<ControlOutputInfo> outputs;
    int selectedOutput = -1;
};

class ControlServer {
public:
    static std::unique_ptr<ControlServer> start(QObject* window, const QString& socketName,
                                                std::function<ControlSnapshot()> snapshot,
                                                QString* error);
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
