#include "native_gui_instance.hpp"

#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QLocalServer>
#include <QLocalSocket>
#include <QLockFile>
#include <QMetaObject>
#include <QPointer>
#include <QSharedPointer>
#include <QTimer>

#include <cstdio>
#include <cstring>
#include <utility>

#ifndef OPENFOCUS_NATIVE_VERSION
#define OPENFOCUS_NATIVE_VERSION "0.0.0"
#endif

namespace openfocus::native_gui {
namespace {

constexpr int kMaxMessageBytes = 64 * 1024;
constexpr int kMaxPaths = 256;
constexpr qint64 kMaxShellRequestBytes = 1024 * 1024;
constexpr int kMaxShellPathChars = 32767;

QString expand_home(QString path) {
    if (path == QStringLiteral("~")) return QDir::homePath();
    if (path.startsWith(QStringLiteral("~/"))) return QDir::home().filePath(path.mid(2));
    return path;
}

QString data_root() {
    const QString env = qEnvironmentVariable("OPENFOCUS_DATA_DIR");
    if (!env.isEmpty()) {
        return QDir(QDir::cleanPath(expand_home(env))).absolutePath();
    }
    const QString appDir = QCoreApplication::applicationDirPath();
    for (const QString& base : {appDir, QDir::cleanPath(appDir + QStringLiteral("/.."))}) {
        if (QFileInfo(QDir(base).filePath(QStringLiteral("OpenFocus.portable"))).exists()) {
            return QDir(base).filePath(QStringLiteral("OpenFocusData"));
        }
    }
#ifdef Q_OS_WIN
    const QString appData = qEnvironmentVariable("APPDATA");
    const QString root = appData.isEmpty() ? QDir::home().filePath(QStringLiteral("AppData/Roaming"))
                                           : appData;
    return QDir(root).filePath(QStringLiteral("OpenFocus"));
#elif defined(Q_OS_MACOS)
    return QDir::home().filePath(QStringLiteral("Library/Application Support/OpenFocus"));
#else
    const QString xdg = qEnvironmentVariable("XDG_DATA_HOME");
    const QString root = xdg.isEmpty() ? QDir::home().filePath(QStringLiteral(".local/share")) : xdg;
    return QDir(root).filePath(QStringLiteral("OpenFocus"));
#endif
}

QString instance_hash() {
    const QString identity = data_root() + QLatin1Char('\n')
        + qEnvironmentVariable("USERNAME") + QLatin1Char('\n')
        + qEnvironmentVariable("USER") + QLatin1Char('\n')
        + qEnvironmentVariable("SESSIONNAME") + QLatin1Char('\n')
        + qEnvironmentVariable("XDG_SESSION_ID") + QLatin1Char('\n')
        + QDir::homePath();
    return QString::fromLatin1(QCryptographicHash::hash(identity.toUtf8(),
        QCryptographicHash::Sha256).toHex().left(20));
}

QString server_name() {
    return QStringLiteral("OpenFocus-gui-instance-") + instance_hash();
}

QString lock_path() {
    return QDir(data_root()).filePath(QStringLiteral("gui-instance-") + instance_hash()
        + QStringLiteral(".lock"));
}

bool shell_request_path_valid(const QString& requestPath, QString* normalized, QString* error) {
    if (normalized) normalized->clear();
    if (error) error->clear();
    if (requestPath.trimmed().isEmpty()) {
        if (error) *error = QStringLiteral("Shell import request path is empty.");
        return false;
    }
    const QFileInfo info(QDir::cleanPath(QFileInfo(requestPath).absoluteFilePath()));
    const QString name = info.fileName();
    if (!name.startsWith(QStringLiteral("openfocus-shell-")) || !name.endsWith(QStringLiteral(".json"))) {
        if (error) *error = QStringLiteral("Shell import request file name must match openfocus-shell-*.json.");
        return false;
    }
    const QString tempDir = QDir::cleanPath(QDir(QDir::tempPath()).absolutePath());
    const QString parentDir = QDir::cleanPath(info.absolutePath());
#ifdef Q_OS_WIN
    const bool sameTemp = parentDir.compare(tempDir, Qt::CaseInsensitive) == 0;
#else
    const bool sameTemp = parentDir == tempDir;
#endif
    if (!sameTemp) {
        if (error) *error = QStringLiteral("Shell import request must be in the user temp directory.");
        return false;
    }
    if (!info.exists() || info.isSymLink() || !info.isFile()) {
        if (error) *error = QStringLiteral("Shell import request must be a regular non-symlink file.");
        return false;
    }
    if (normalized) *normalized = info.absoluteFilePath();
    return true;
}

bool has_control_arg(const QStringList& args) {
    for (int i = 1; i < args.size(); ++i) {
        const QString& a = args.at(i);
        if (a == QStringLiteral("--control") || a == QStringLiteral("--socket")
                || a == QStringLiteral("--control-socket")
                || a.startsWith(QStringLiteral("--socket="))
                || a.startsWith(QStringLiteral("--control-socket="))) {
            return true;
        }
    }
    return false;
}

}  // namespace

int handle_info_args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) continue;
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-v") == 0) {
            std::printf("openfocus-gui %s\n", OPENFOCUS_NATIVE_VERSION);
            return 0;
        }
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf(
                "openfocus-gui %s - native Qt6 desktop frontend\n\n"
                "Usage:\n"
                "  openfocus-gui [options] [files or folders...]\n"
                "  openfocus-gui --help | -h\n"
                "  openfocus-gui --version | -v\n\n"
                "Options:\n"
                "  --control              Start the control channel\n"
                "  --socket NAME          Control channel socket name\n"
                "  --shell-import FILE    Open a validated Explorer drop request\n"
                "  --smoke, --shot        Run built-in self checks\n"
                "  --no-single-instance   Disable single-instance forwarding\n",
                OPENFOCUS_NATIVE_VERSION);
            return 0;
        }
    }
    return -1;
}

bool single_instance_control_mode(const QStringList& args) {
    return has_control_arg(args);
}

bool single_instance_disabled(const QStringList& args) {
    if (qEnvironmentVariable("OPENFOCUS_NATIVE_GUI_NO_SINGLE_INSTANCE") == QStringLiteral("1")) {
        return true;
    }
    for (int i = 1; i < args.size(); ++i) {
        const QString& a = args.at(i);
        if (a == QStringLiteral("--smoke") || a == QStringLiteral("--shot")
                || a == QStringLiteral("--help") || a == QStringLiteral("-h")
                || a == QStringLiteral("--version") || a == QStringLiteral("-v")
                || a == QStringLiteral("--no-single-instance")) {
            return true;
        }
    }
    return false;
}

QStringList single_instance_forward_paths(const QStringList& args) {
    QStringList paths;
    for (int i = 1; i < args.size(); ++i) {
        const QString& a = args.at(i);
        if (a.startsWith(QLatin1Char('-'))) {
            if (a == QStringLiteral("--socket") || a == QStringLiteral("--control-socket")) ++i;
            else if (a == QStringLiteral("--shell-import")) ++i;
            continue;
        }
        paths.append(a);
        if (paths.size() >= kMaxPaths) break;
    }
    return paths;
}

bool load_shell_import_request(const QString& requestPath, QStringList* paths, QString* error) {
    if (!paths) return false;
    paths->clear();
    if (error) error->clear();
    QString normalized;
    if (!shell_request_path_valid(requestPath, &normalized, error)) return false;
    QFile file(normalized);
    if (!file.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("Could not read shell import request: ") + file.errorString();
        return false;
    }
    if (file.size() > kMaxShellRequestBytes) {
        if (error) *error = QStringLiteral("Shell import request exceeds the 1 MiB size limit.");
        return false;
    }
    const QByteArray data = file.read(kMaxShellRequestBytes + 1);
    file.close();
    if (data.size() > kMaxShellRequestBytes) {
        if (error) *error = QStringLiteral("Shell import request exceeds the 1 MiB size limit.");
        return false;
    }
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(data, &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isArray()) {
        if (error) *error = QStringLiteral("Shell import request must be a valid JSON array of paths.");
        return false;
    }
    const QJsonArray array = doc.array();
    if (array.isEmpty()) {
        if (error) *error = QStringLiteral("Shell import request contains no paths.");
        return false;
    }
    if (array.size() > kMaxPaths) {
        if (error) *error = QStringLiteral("Shell import request contains too many paths.");
        return false;
    }
    for (const QJsonValue& value : array) {
        if (!value.isString()) {
            if (error) *error = QStringLiteral("Shell import request paths must be strings.");
            return false;
        }
        const QString path = value.toString();
        if (path.trimmed().isEmpty() || path.size() > kMaxShellPathChars
                || path.contains(QChar('\0'))) {
            if (error) *error = QStringLiteral("Shell import request contains an invalid path.");
            return false;
        }
        paths->append(path);
    }
    return true;
}

void cleanup_shell_import_request(const QString& requestPath) {
    QString normalized;
    if (!shell_request_path_valid(requestPath, &normalized, nullptr)) return;
    QFile::remove(normalized);
}

ShellImportLaunch process_shell_import_launch(
    const QStringList& args, bool instanceDisabled, bool controlMode) {
    ShellImportLaunch launch;
    QString requestPath;
    for (int i = 1; i < args.size(); ++i) {
        const QString& a = args.at(i);
        if (a == QStringLiteral("--shell-import")) {
            launch.isShellImport = true;
            if (i + 1 >= args.size()) {
                launch.error = QStringLiteral("--shell-import requires a request file path.");
                return launch;
            }
            requestPath = args.at(++i);
            break;
        }
        if (a.startsWith(QStringLiteral("--shell-import="))) {
            launch.isShellImport = true;
            static const QString prefix = QStringLiteral("--shell-import=");
            requestPath = a.mid(prefix.size());
            break;
        }
    }
    if (!launch.isShellImport) return launch;
    if (requestPath.trimmed().isEmpty()) {
        launch.error = QStringLiteral("--shell-import requires a request file path.");
        return launch;
    }
    QStringList paths;
    if (!load_shell_import_request(requestPath, &paths, &launch.error)) {
        cleanup_shell_import_request(requestPath);
        return launch;
    }
    cleanup_shell_import_request(requestPath);
    if (!instanceDisabled && !controlMode) {
        QString forwardError;
        if (SingleInstance::forwardIfRunning(paths, &forwardError)) {
            launch.handled = true;
            launch.error = forwardError;
            return launch;
        }
    }
    launch.paths = paths;
    return launch;
}

struct SingleInstance::Impl {
    struct Pending {
        QPointer<QLocalSocket> socket;
        QByteArray buffer;
        bool done = false;
    };

    QString name;
    QString lockFile;
    std::unique_ptr<QLockFile> lock;
    QLocalServer* server = nullptr;
    std::function<void()> raise;
    std::function<void(const QStringList&)> onPaths;

    void replyAndClose(const QSharedPointer<Pending>& state, bool ok, const char* response) {
        if (!state || state->done || !state->socket) return;
        state->done = true;
        state->buffer.clear();
        state->socket->write(response);
        state->socket->flush();
        if (ok) {
            // Let the client close after reading the acknowledgement.
            QTimer::singleShot(1500, state->socket, [socket = state->socket]() {
                if (socket && socket->state() == QLocalSocket::ConnectedState) {
                    socket->disconnectFromServer();
                }
            });
        } else {
            QTimer::singleShot(0, state->socket, [socket = state->socket]() {
                if (socket) socket->disconnectFromServer();
            });
        }
    }

    void readConnection(const QSharedPointer<Pending>& state) {
        if (!state || state->done || !state->socket) return;
        state->buffer.append(state->socket->readAll());
        if (state->buffer.size() > kMaxMessageBytes) {
            replyAndClose(state, false, "{\"ok\":false,\"error\":\"message too large\"}\n");
            return;
        }
        const int newline = state->buffer.indexOf('\n');
        if (newline < 0) return;
        if (newline != state->buffer.size() - 1) {
            replyAndClose(state, false, "{\"ok\":false,\"error\":\"unexpected trailing data\"}\n");
            return;
        }
        const QByteArray line = state->buffer.left(newline);
        QJsonParseError parse{};
        const QJsonDocument doc = QJsonDocument::fromJson(line, &parse);
        if (parse.error != QJsonParseError::NoError || !doc.isObject()) {
            replyAndClose(state, false, "{\"ok\":false,\"error\":\"malformed json\"}\n");
            return;
        }
        const QJsonObject object = doc.object();
        const QJsonValue versionValue = object.value(QStringLiteral("v"));
        const QJsonValue pathsValue = object.value(QStringLiteral("paths"));
        if (!versionValue.isDouble() || versionValue.toInt(-1) != 1
                || !pathsValue.isArray()) {
            replyAndClose(state, false, "{\"ok\":false,\"error\":\"invalid message\"}\n");
            return;
        }
        const QJsonArray array = pathsValue.toArray();
        if (array.size() > kMaxPaths) {
            replyAndClose(state, false, "{\"ok\":false,\"error\":\"too many paths\"}\n");
            return;
        }
        QStringList paths;
        paths.reserve(array.size());
        for (const QJsonValue& value : array) {
            if (!value.isString()) {
                replyAndClose(state, false, "{\"ok\":false,\"error\":\"invalid path\"}\n");
                return;
            }
            const QString path = value.toString();
            if (path.trimmed().isEmpty() || path.size() > 32767 || path.contains(QChar('\0'))) {
                replyAndClose(state, false, "{\"ok\":false,\"error\":\"invalid path\"}\n");
                return;
            }
            paths.append(path);
        }
        replyAndClose(state, true, "{\"ok\":true}\n");
        QMetaObject::invokeMethod(this->context, [this, paths]() {
            if (raise) raise();
            if (!paths.isEmpty() && onPaths) onPaths(paths);
        }, Qt::QueuedConnection);
    }

    void accept() {
        if (!server) return;
        while (server->hasPendingConnections()) {
            QLocalSocket* socket = server->nextPendingConnection();
            if (!socket) break;
            auto state = QSharedPointer<Pending>::create();
            state->socket = socket;
            QObject::connect(socket, &QLocalSocket::readyRead, context,
                             [this, state]() { readConnection(state); });
            QObject::connect(socket, &QLocalSocket::disconnected, socket,
                             &QObject::deleteLater);
            QTimer::singleShot(2500, socket, [socket]() {
                if (socket && socket->state() == QLocalSocket::ConnectedState) {
                    socket->disconnectFromServer();
                }
            });
            if (socket->bytesAvailable() > 0) readConnection(state);
        }
    }

    QObject* context = nullptr;
};

SingleInstance::SingleInstance(QObject* parent)
    : QObject(parent), m_impl(std::make_unique<Impl>()) {
    m_impl->context = this;
}

SingleInstance::~SingleInstance() {
    if (!m_impl) return;
    if (m_impl->server) {
        m_impl->server->close();
        m_impl->server = nullptr;
        if (!m_impl->name.isEmpty()) QLocalServer::removeServer(m_impl->name);
    }
    if (m_impl->lock) {
        m_impl->lock->unlock();
        m_impl->lock.reset();
    }
}


void SingleInstance::setRaiseCallback(std::function<void()> raise) {
    if (m_impl) m_impl->raise = std::move(raise);
}

bool SingleInstance::forwardIfRunning(const QStringList& paths, QString* error) {
    if (error) error->clear();
    QLocalSocket socket;
    socket.connectToServer(server_name());
    if (!socket.waitForConnected(500)) {
        return false;  // no live primary; caller becomes the primary
    }
    QStringList absolute;
    absolute.reserve(paths.size());
    for (const QString& path : paths) {
        absolute.append(QFileInfo(path).absoluteFilePath());
    }
    QJsonArray array;
    for (const QString& path : absolute) array.append(path);
    const QJsonObject object{
        {QStringLiteral("v"), 1},
        {QStringLiteral("paths"), array},
    };
    const QByteArray line = QJsonDocument(object).toJson(QJsonDocument::Compact)
        + QByteArrayLiteral("\n");
    if (line.size() > kMaxMessageBytes || absolute.size() > kMaxPaths) {
        if (error) *error = QStringLiteral("Forwarded arguments exceed the instance IPC limit.");
        return true;  // existing primary; never open a second window
    }
    if (socket.write(line) != line.size() || !socket.waitForBytesWritten(1000)) {
        if (error) *error = socket.errorString();
        return true;
    }
    QByteArray response;
    QElapsedTimer timer;
    timer.start();
    while (timer.elapsed() < 2000 && !response.contains('\n')) {
        if (socket.bytesAvailable() > 0) {
            response.append(socket.readAll());
            if (response.size() > 4096) break;
            continue;
        }
        socket.waitForReadyRead(100);
    }
    const int newline = response.indexOf('\n');
    if (newline < 0) {
        if (error) *error = QStringLiteral("Instance server did not acknowledge the request.");
        return true;  // existing instance answered connection; avoid a second window
    }
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(response.left(newline), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()
            || doc.object().value(QStringLiteral("ok")).toBool(false) != true) {
        if (error) *error = QStringLiteral("Instance server rejected the request.");
    }
    return true;
}

bool SingleInstance::start(const std::function<void(const QStringList&)>& onPaths,
                           QString* error) {
    if (error) error->clear();
    if (!m_impl) return false;
    m_impl->onPaths = onPaths;
    const QString root = data_root();
    if (root.isEmpty() || !QDir().mkpath(root)) {
        if (error) *error = QStringLiteral("Could not create the instance data directory.");
        return false;
    }
    m_impl->name = server_name();
    m_impl->lockFile = lock_path();
    m_impl->lock = std::make_unique<QLockFile>(m_impl->lockFile);
    m_impl->lock->setStaleLockTime(2000);
    if (!m_impl->lock->tryLock(100)) {
        if (error) *error = QStringLiteral("Another OpenFocus GUI instance is already running.");
        m_impl->lock.reset();
        return false;
    }
    // We own the lock: any leftover socket/lock from a dead process is stale.
    QLocalServer::removeServer(m_impl->name);
    auto* server = new QLocalServer(this);
    server->setSocketOptions(QLocalServer::UserAccessOption);
    server->setMaxPendingConnections(8);
    QObject::connect(server, &QLocalServer::newConnection, this,
                     [this]() { m_impl->accept(); });
    if (!server->listen(m_impl->name)) {
        if (error) *error = QStringLiteral("Could not listen on instance server ")
            + m_impl->name + QStringLiteral(": ") + server->errorString();
        delete server;
        m_impl->lock->unlock();
        m_impl->lock.reset();
        return false;
    }
    m_impl->server = server;
    return true;
}

}  // namespace openfocus::native_gui
