#pragma once

#include <QObject>
#include <QString>
#include <QStringList>

#include <functional>
#include <memory>

namespace openfocus::native_gui {

// Smoke/shot/help/version and explicit opt-outs never forward or host; control
// launches skip forwarding so they stay independent but may still host the
// per-data-directory instance server when no normal primary owns it.
bool single_instance_disabled(const QStringList& args);
bool single_instance_control_mode(const QStringList& args);
QStringList single_instance_forward_paths(const QStringList& args);

class SingleInstance final : public QObject {
public:
    explicit SingleInstance(QObject* parent = nullptr);
    ~SingleInstance() override;
    SingleInstance(const SingleInstance&) = delete;
    SingleInstance& operator=(const SingleInstance&) = delete;

    // Client side: returns true when an existing primary accepted the launch
    // (including an empty path list to raise the window); false when none was
    // reachable and the caller should become the primary.
    static bool forwardIfRunning(const QStringList& paths, QString* error = nullptr);

    void setRaiseCallback(std::function<void()> raise);
    bool start(const std::function<void(const QStringList&)>& onPaths, QString* error = nullptr);
    QString serverName() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace openfocus::native_gui
