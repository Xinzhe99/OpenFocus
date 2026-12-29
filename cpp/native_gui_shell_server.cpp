#include "native_gui_shell_server.hpp"

#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QUuid>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <objbase.h>
#include <ole2.h>
#include <oleidl.h>
#include <shellapi.h>
#include <shlobj.h>
#endif

namespace openfocus::native_gui {

namespace {

bool raw_args_request_shell_server(int argc, char** argv) {
    bool requested = false;
    for (int i = 1; i < argc; ++i) {
        const QString arg = QString::fromLocal8Bit(argv[i]);
        if (arg == QStringLiteral("--shell-server")) requested = true;
        if (arg == QStringLiteral("--smoke") || arg == QStringLiteral("--shot")
                || arg == QStringLiteral("--control") || arg == QStringLiteral("--socket")
                || arg == QStringLiteral("--control-socket")
                || arg.startsWith(QStringLiteral("--socket="))
                || arg.startsWith(QStringLiteral("--control-socket="))) {
            return false;
        }
    }
    return requested;
}

#ifdef Q_OS_WIN

constexpr const char kShellServerClsidText[] = "{08A1D5C2-DB59-4A62-AC2B-ED9E960A986E}";
constexpr UINT kMaxShellDropPaths = 4096;
constexpr DWORD kDropEffectCopy = 1;

const IID kIidUnknown = {0x00000000, 0x0000, 0x0000,
                         {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
const IID kIidClassFactory = {0x00000001, 0x0000, 0x0000,
                              {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
const IID kIidDropTarget = {0x00000122, 0x0000, 0x0000,
                            {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};
const IID kIidDataObject = {0x0000010e, 0x0000, 0x0000,
                            {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};

QString quote_windows_argument(const QString& argument) {
    bool needsQuotes = argument.isEmpty();
    for (const QChar ch : argument) {
        if (ch.isSpace() || ch == QLatin1Char('"')) {
            needsQuotes = true;
            break;
        }
    }
    if (!needsQuotes) return argument;
    QString out;
    out.reserve(argument.size() + 8);
    out.append(QLatin1Char('"'));
    int backslashes = 0;
    for (const QChar ch : argument) {
        if (ch == QLatin1Char('\\')) {
            ++backslashes;
            continue;
        }
        if (ch == QLatin1Char('"')) {
            out.append(QString(backslashes * 2 + 1, QLatin1Char('\\')));
            out.append(ch);
            backslashes = 0;
            continue;
        }
        if (backslashes > 0) {
            out.append(QString(backslashes, QLatin1Char('\\')));
            backslashes = 0;
        }
        out.append(ch);
    }
    if (backslashes > 0) out.append(QString(backslashes * 2, QLatin1Char('\\')));
    out.append(QLatin1Char('"'));
    return out;
}

QString build_command_line(const QString& executablePath, const QStringList& arguments) {
    QStringList quoted;
    quoted.append(quote_windows_argument(executablePath));
    for (const QString& argument : arguments) {
        quoted.append(quote_windows_argument(argument));
    }
    return quoted.join(QLatin1Char(' '));
}

bool launch_detached_process(const QString& executablePath, const QStringList& arguments,
                             QString* error) {
    if (executablePath.trimmed().isEmpty()) {
        if (error) *error = QStringLiteral("OpenFocus executable path is empty.");
        return false;
    }
    const QString commandLine = build_command_line(executablePath, arguments);
    std::wstring mutableCommand = commandLine.toStdWString();
    mutableCommand.push_back(L'\0');
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    const BOOL created = CreateProcessW(
        nullptr,
        mutableCommand.data(),
        nullptr,
        nullptr,
        FALSE,
        CREATE_NEW_PROCESS_GROUP,
        nullptr,
        nullptr,
        &startup,
        &process);
    if (!created) {
        if (error) {
            *error = QStringLiteral("Could not launch OpenFocus import (Win32 error %1).")
                         .arg(static_cast<unsigned long>(GetLastError()));
        }
        return false;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return true;
}

bool write_request_file(const QStringList& paths, QString* requestPath, QString* error) {
    if (requestPath) requestPath->clear();
    if (error) error->clear();
    if (paths.isEmpty()) {
        if (error) *error = QStringLiteral("Explorer supplied an empty selection");
        return false;
    }
    QJsonArray array;
    for (const QString& path : paths) array.append(path);
    const QByteArray payload = QJsonDocument(array).toJson(QJsonDocument::Compact);
    const QString tempDir = QDir::cleanPath(QDir(QDir::tempPath()).absolutePath());
    if (tempDir.isEmpty()) {
        if (error) *error = QStringLiteral("User temp directory is unavailable.");
        return false;
    }
    HANDLE file = INVALID_HANDLE_VALUE;
    QString filePath;
    for (int attempt = 0; attempt < 16; ++attempt) {
        const QString name = QStringLiteral("openfocus-shell-")
            + QUuid::createUuid().toString(QUuid::WithoutBraces) + QStringLiteral(".json");
        filePath = QDir(tempDir).filePath(name);
        const std::wstring nativePath = QDir::toNativeSeparators(filePath).toStdWString();
        file = CreateFileW(nativePath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file != INVALID_HANDLE_VALUE) break;
        const DWORD lastError = GetLastError();
        if (lastError != ERROR_FILE_EXISTS && lastError != ERROR_ALREADY_EXISTS) {
            if (error) {
                *error = QStringLiteral("Could not create Explorer import request (Win32 error %1).")
                             .arg(static_cast<unsigned long>(lastError));
            }
            return false;
        }
    }
    if (file == INVALID_HANDLE_VALUE) {
        if (error) *error = QStringLiteral("Could not allocate a unique Explorer import request file.");
        return false;
    }
    const char* cursor = payload.constData();
    qsizetype remaining = payload.size();
    bool wrote = true;
    while (remaining > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<qsizetype>(remaining, 1024 * 1024));
        DWORD written = 0;
        if (!WriteFile(file, cursor, chunk, &written, nullptr) || written != chunk) {
            wrote = false;
            break;
        }
        cursor += written;
        remaining -= written;
    }
    if (wrote) wrote = FlushFileBuffers(file) != 0;
    const DWORD writeError = wrote ? 0 : GetLastError();
    CloseHandle(file);
    if (!wrote) {
        const std::wstring nativePath = QDir::toNativeSeparators(filePath).toStdWString();
        DeleteFileW(nativePath.c_str());
        if (error) {
            *error = QStringLiteral("Could not write Explorer import request (Win32 error %1).")
                         .arg(static_cast<unsigned long>(writeError));
        }
        return false;
    }
    const QString normalized = QFileInfo(filePath).absoluteFilePath();
    if (requestPath) *requestPath = normalized;
    return true;
}

void show_error_box(const QString& message) {
    const std::wstring title = L"OpenFocus";
    const std::wstring body = message.toStdWString();
    MessageBoxW(nullptr, body.c_str(), title.c_str(), MB_OK | MB_ICONERROR);
}

bool extract_hdrop_paths(IDataObject* dataObject, QStringList* paths, QString* error) {
    if (paths) paths->clear();
    if (error) error->clear();
    if (!dataObject) {
        if (error) *error = QStringLiteral("Explorer did not provide filesystem paths");
        return false;
    }
    FORMATETC format{};
    format.cfFormat = static_cast<CLIPFORMAT>(CF_HDROP);
    format.ptd = nullptr;
    format.dwAspect = DVASPECT_CONTENT;
    format.lindex = -1;
    format.tymed = TYMED_HGLOBAL;
    STGMEDIUM medium{};
    if (FAILED(dataObject->GetData(&format, &medium))) {
        if (error) *error = QStringLiteral("Explorer did not provide filesystem paths");
        return false;
    }
    QStringList result;
    QString localError;
    if (medium.tymed != TYMED_HGLOBAL || medium.hGlobal == nullptr) {
        localError = QStringLiteral("Explorer did not provide filesystem paths");
    } else {
        const HDROP drop = static_cast<HDROP>(medium.hGlobal);
        const UINT count = DragQueryFileW(drop, 0xffffffffu, nullptr, 0);
        if (count > kMaxShellDropPaths) {
            localError = QStringLiteral("Explorer supplied too many paths");
        } else {
            for (UINT index = 0; index < count; ++index) {
                const UINT length = DragQueryFileW(drop, index, nullptr, 0);
                if (length == 0 || length >= 32768) {
                    localError = QStringLiteral("Could not read an Explorer selection");
                    break;
                }
                std::vector<wchar_t> buffer(static_cast<size_t>(length) + 1, L'\0');
                if (DragQueryFileW(drop, index, buffer.data(), length + 1) != length) {
                    localError = QStringLiteral("Could not read an Explorer selection");
                    break;
                }
                result.append(QString::fromWCharArray(buffer.data(), static_cast<qsizetype>(length)));
            }
        }
    }
    ReleaseStgMedium(&medium);
    if (!localError.isEmpty()) {
        if (error) *error = localError;
        return false;
    }
    if (result.isEmpty()) {
        if (error) *error = QStringLiteral("Explorer supplied an empty selection");
        return false;
    }
    if (paths) *paths = result;
    return true;
}

struct DropContext {
    shell_server_testing::Options options;
    std::atomic<bool> finished{false};
};

class ShellDropTarget final : public IDropTarget {
public:
    explicit ShellDropTarget(std::shared_ptr<DropContext> context)
        : m_context(std::move(context)) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (!ppvObject) return E_POINTER;
        *ppvObject = nullptr;
        if (IsEqualIID(riid, kIidUnknown) || IsEqualIID(riid, kIidDropTarget)) {
            *ppvObject = static_cast<IDropTarget*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return static_cast<ULONG>(InterlockedIncrement(&m_references));
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const LONG remaining = InterlockedDecrement(&m_references);
        if (remaining == 0) delete this;
        return static_cast<ULONG>(remaining);
    }

    HRESULT STDMETHODCALLTYPE DragEnter(IDataObject*, DWORD, POINTL, DWORD* effect) override {
        if (effect) effect[0] &= kDropEffectCopy;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE DragOver(DWORD, POINTL, DWORD* effect) override {
        if (effect) effect[0] &= kDropEffectCopy;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE DragLeave() override { return S_OK; }

    HRESULT STDMETHODCALLTYPE Drop(IDataObject* dataObject, DWORD, POINTL, DWORD* effect) override {
        QString error;
        QString requestPath;
        bool success = false;
        QStringList paths;
        if (!extract_hdrop_paths(dataObject, &paths, &error)) {
            success = false;
        } else if (!write_request_file(paths, &requestPath, &error)) {
            success = false;
        } else {
            const QStringList arguments = {
                QStringLiteral("--shell-import"), requestPath,
            };
            QString launchError;
            const shell_server_testing::Options& options = m_context->options;
            const bool launched = options.launcher
                ? options.launcher(options.executablePath, arguments, &launchError)
                : launch_detached_process(options.executablePath, arguments, &launchError);
            if (launched) {
                success = true;
            } else {
                error = launchError.isEmpty()
                    ? QStringLiteral("Could not launch OpenFocus import.") : launchError;
            }
        }
        if (!success) {
            if (!requestPath.isEmpty()) {
                const std::wstring nativePath =
                    QDir::toNativeSeparators(requestPath).toStdWString();
                DeleteFileW(nativePath.c_str());
            }
            if (effect) effect[0] = 0;
            if (m_context->options.showErrors) show_error_box(error);
            m_context->finished.store(true);
            return E_FAIL;
        }
        if (effect) effect[0] &= kDropEffectCopy;
        m_context->finished.store(true);
        return S_OK;
    }

private:
    std::shared_ptr<DropContext> m_context;
    LONG m_references = 1;
};

class ShellClassFactory final : public IClassFactory {
public:
    explicit ShellClassFactory(std::shared_ptr<DropContext> context)
        : m_context(std::move(context)) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (!ppvObject) return E_POINTER;
        *ppvObject = nullptr;
        if (IsEqualIID(riid, kIidUnknown) || IsEqualIID(riid, kIidClassFactory)) {
            *ppvObject = static_cast<IClassFactory*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return static_cast<ULONG>(InterlockedIncrement(&m_references));
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const LONG remaining = InterlockedDecrement(&m_references);
        if (remaining == 0) delete this;
        return static_cast<ULONG>(remaining);
    }

    HRESULT STDMETHODCALLTYPE CreateInstance(IUnknown* outer, REFIID riid, void** ppvObject) override {
        if (!ppvObject) return E_POINTER;
        *ppvObject = nullptr;
        if (outer) return CLASS_E_NOAGGREGATION;
        auto* target = new ShellDropTarget(m_context);
        const HRESULT result = target->QueryInterface(riid, ppvObject);
        target->Release();
        return result;
    }

    HRESULT STDMETHODCALLTYPE LockServer(BOOL) override { return S_OK; }

private:
    std::shared_ptr<DropContext> m_context;
    LONG m_references = 1;
};

bool parse_clsid(const QString& text, CLSID* out) {
    if (!out || text.trimmed().isEmpty()) return false;
    const std::wstring wide = text.toStdWString();
    return SUCCEEDED(CLSIDFromString(wide.c_str(), out));
}

int run_server_impl(const shell_server_testing::Options& options, QString* error) {
    if (error) error->clear();
    auto context = std::make_shared<DropContext>();
    context->options = options;
    CLSID clsid{};
    if (!parse_clsid(options.clsid, &clsid)) {
        if (error) *error = QStringLiteral("Invalid shell server CLSID.");
        return 2;
    }
    const HRESULT initResult = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(initResult)) {
        if (error) {
            *error = QStringLiteral("CoInitializeEx failed (HRESULT 0x%1).")
                         .arg(static_cast<qulonglong>(static_cast<unsigned long>(initResult)),
                              8, 16, QLatin1Char('0'));
        }
        return 2;
    }
    auto* factory = new ShellClassFactory(context);
    DWORD cookie = 0;
    const HRESULT registerResult = CoRegisterClassObject(
        clsid, static_cast<IClassFactory*>(factory), CLSCTX_LOCAL_SERVER,
        REGCLS_MULTIPLEUSE, &cookie);
    if (FAILED(registerResult)) {
        if (error) {
            *error = QStringLiteral("CoRegisterClassObject failed (HRESULT 0x%1).")
                         .arg(static_cast<qulonglong>(static_cast<unsigned long>(registerResult)),
                              8, 16, QLatin1Char('0'));
        }
        factory->Release();
        CoUninitialize();
        return 2;
    }
    const ULONGLONG start = GetTickCount64();
    const ULONGLONG deadline = start + static_cast<ULONGLONG>(std::max(0, options.timeoutMs));
    MSG message{};
    while (!context->finished.load() && GetTickCount64() < deadline) {
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
            if (context->finished.load()) break;
        }
        if (context->finished.load() || GetTickCount64() >= deadline) break;
        Sleep(10);
    }
    if (cookie != 0) CoRevokeClassObject(cookie);
    factory->Release();
    CoUninitialize();
    return 0;
}

class SyntheticDropData final : public IDataObject {
public:
    explicit SyntheticDropData(QStringList paths) : m_paths(std::move(paths)) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (!ppvObject) return E_POINTER;
        *ppvObject = nullptr;
        if (IsEqualIID(riid, kIidUnknown) || IsEqualIID(riid, kIidDataObject)) {
            *ppvObject = static_cast<IDataObject*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return static_cast<ULONG>(InterlockedIncrement(&m_references));
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const LONG remaining = InterlockedDecrement(&m_references);
        if (remaining == 0) delete this;
        return static_cast<ULONG>(remaining);
    }

    HRESULT STDMETHODCALLTYPE GetData(FORMATETC* format, STGMEDIUM* medium) override {
        if (!format || !medium) return E_POINTER;
        if (format->cfFormat != static_cast<CLIPFORMAT>(CF_HDROP)
                || (format->tymed & TYMED_HGLOBAL) == 0) {
            return DV_E_FORMATETC;
        }
        size_t characters = 1;
        for (const QString& path : m_paths) characters += static_cast<size_t>(path.size()) + 1;
        const SIZE_T bytes = sizeof(DROPFILES) + characters * sizeof(wchar_t);
        HGLOBAL global = GlobalAlloc(GHND, bytes);
        if (!global) return E_OUTOFMEMORY;
        void* memory = GlobalLock(global);
        if (!memory) {
            GlobalFree(global);
            return E_OUTOFMEMORY;
        }
        DROPFILES drop{};
        drop.pFiles = sizeof(DROPFILES);
        drop.fWide = TRUE;
        std::memcpy(memory, &drop, sizeof(drop));
        wchar_t* cursor = reinterpret_cast<wchar_t*>(
            static_cast<unsigned char*>(memory) + sizeof(DROPFILES));
        for (const QString& path : m_paths) {
            const std::wstring wide = path.toStdWString();
            std::memcpy(cursor, wide.data(), wide.size() * sizeof(wchar_t));
            cursor += wide.size();
            *cursor++ = L'\0';
        }
        *cursor = L'\0';
        GlobalUnlock(global);
        medium->tymed = TYMED_HGLOBAL;
        medium->hGlobal = global;
        medium->pUnkForRelease = nullptr;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetDataHere(FORMATETC*, STGMEDIUM*) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE QueryGetData(FORMATETC*) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE GetCanonicalFormatEtc(FORMATETC*, FORMATETC*) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE SetData(FORMATETC*, STGMEDIUM*, BOOL) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE EnumFormatEtc(DWORD, IEnumFORMATETC**) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE DAdvise(FORMATETC*, DWORD, IAdviseSink*, DWORD*) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE DUnadvise(DWORD) override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE EnumDAdvise(IEnumSTATDATA**) override { return E_NOTIMPL; }

private:
    QStringList m_paths;
    LONG m_references = 1;
};

IClassFactory* create_test_factory(const shell_server_testing::Options& options) {
    auto context = std::make_shared<DropContext>();
    context->options = options;
    auto* raw = new ShellClassFactory(context);
    IClassFactory* factory = nullptr;
    if (FAILED(raw->QueryInterface(kIidClassFactory, reinterpret_cast<void**>(&factory)))) {
        raw->Release();
        return nullptr;
    }
    raw->Release();
    return factory;
}

bool json_paths_match(const QByteArray& content, const QStringList& paths, QString* error) {
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(content, &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isArray()) {
        if (error) *error = QStringLiteral("request JSON is not an array");
        return false;
    }
    const QJsonArray array = doc.array();
    if (array.size() != paths.size()) {
        if (error) *error = QStringLiteral("request JSON path count mismatch");
        return false;
    }
    for (qsizetype index = 0; index < array.size(); ++index) {
        if (!array.at(index).isString() || array.at(index).toString() != paths.at(index)) {
            if (error) *error = QStringLiteral("request JSON path mismatch");
            return false;
        }
    }
    return true;
}

#endif  // Q_OS_WIN

}  // namespace

bool shell_server_args_requested(int argc, char** argv) {
    return raw_args_request_shell_server(argc, argv);
}

#ifdef Q_OS_WIN
QString shell_server_executable_path() {
    std::vector<wchar_t> buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(
            nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) return {};
        if (length < buffer.size() - 1) {
            return QString::fromWCharArray(buffer.data(), static_cast<qsizetype>(length));
        }
        if (buffer.size() >= 32768) return {};
        buffer.resize(buffer.size() * 2, L'\0');
    }
}

int run_shell_server(const QString& executablePath, int timeoutMs) {
    shell_server_testing::Options options;
    options.executablePath = executablePath.trimmed().isEmpty()
        ? shell_server_executable_path() : executablePath;
    options.clsid = QString::fromLatin1(kShellServerClsidText);
    options.timeoutMs = timeoutMs;
    options.showErrors = true;
    QString error;
    const int result = run_server_impl(options, &error);
    if (result != 0 && !error.isEmpty()) {
        std::fprintf(stderr, "shell-server: %s\n", error.toUtf8().constData());
    }
    return result;
}

int shell_server_testing::run_server_with_options(const Options& options) {
    QString error;
    const int result = run_server_impl(options, &error);
    if (result != 0 && !error.isEmpty()) {
        std::fprintf(stderr, "shell-server: %s\n", error.toUtf8().constData());
    }
    return result;
}

shell_server_testing::SelfTestResult shell_server_testing::run_self_test(
        const QString& executablePath, int timeoutMs) {
    SelfTestResult result;
    auto fail = [&](const QString& message) {
        if (result.error.isEmpty()) result.error = message;
        return result;
    };

    // Timeout/registration/message-pump path with a private test CLSID.
    {
        Options options;
        options.executablePath = executablePath;
        options.clsid = QStringLiteral("{6D89C3F5-0A1A-4B7B-9C2D-6E4F8A1B2C3D}");
        options.timeoutMs = timeoutMs;
        options.showErrors = false;
        options.launcher = [](const QString&, const QStringList&, QString*) { return true; };
        QElapsedTimer timer;
        timer.start();
        const int serverResult = run_server_impl(options, &result.error);
        result.timeout_elapsed_ms = timer.elapsed();
        result.timeout_returned_zero = serverResult == 0;
        result.timeout_waited = result.timeout_elapsed_ms >= std::max(0, timeoutMs - 30);
        if (!result.timeout_returned_zero || !result.timeout_waited) {
            return fail(QStringLiteral("shell server timeout/pump self-test failed (rc=%1, elapsed=%2ms)")
                            .arg(serverResult).arg(result.timeout_elapsed_ms));
        }
    }

    Options options;
    options.executablePath = executablePath;
    options.showErrors = false;

    IClassFactory* factory = create_test_factory(options);
    result.factory_interfaces_ok = factory != nullptr;
    if (!factory) return fail(QStringLiteral("shell class factory creation failed"));
    IDropTarget* target = nullptr;
    const HRESULT createResult = factory->CreateInstance(
        nullptr, kIidDropTarget, reinterpret_cast<void**>(&target));
    factory->Release();
    if (FAILED(createResult) || !target) {
        return fail(QStringLiteral("shell drop target CreateInstance failed"));
    }

    // Successful synthetic CF_HDROP drop with injected launcher capture.
    QString capturedExecutable;
    QStringList capturedArguments;
    QString capturedRequest;
    QString capturedContent;
    bool capturedExists = false;
    QByteArray capturedBytes;
    {
        Options launchOptions = options;
        launchOptions.launcher = [&](const QString& executable, const QStringList& arguments,
                                     QString* error) {
            capturedExecutable = executable;
            capturedArguments = arguments;
            capturedRequest = arguments.size() >= 2 ? arguments.at(1) : QString();
            QFile file(capturedRequest);
            capturedExists = file.exists();
            if (file.open(QIODevice::ReadOnly)) capturedBytes = file.readAll();
            capturedContent = QString::fromUtf8(capturedBytes);
            if (error) error->clear();
            return true;
        };
        auto context = std::make_shared<DropContext>();
        context->options = launchOptions;
        auto* rawTarget = new ShellDropTarget(context);
        IDropTarget* dropTarget = nullptr;
        if (rawTarget->QueryInterface(kIidDropTarget, reinterpret_cast<void**>(&dropTarget)) != S_OK) {
            rawTarget->Release();
            target->Release();
            return fail(QStringLiteral("drop target QueryInterface failed"));
        }
        rawTarget->Release();
        auto* data = new SyntheticDropData(
            {QStringLiteral("C:/图像/帧 01.png"), QStringLiteral("C:/tmp/栈_02.tif")});
        DWORD effect = static_cast<DWORD>(1 | 2);
        const HRESULT enterResult = dropTarget->DragEnter(data, 0, POINTL{0, 0}, &effect);
        const bool enterCopy = SUCCEEDED(enterResult) && effect == kDropEffectCopy;
        effect = static_cast<DWORD>(1 | 2);
        const HRESULT dropResult = dropTarget->Drop(data, 0, POINTL{0, 0}, &effect);
        result.drop_ok = SUCCEEDED(dropResult) && enterCopy;
        result.effect_copy = effect == kDropEffectCopy;
        result.request_created = !capturedRequest.isEmpty() && capturedExists;
        result.request_path = capturedRequest;
        result.request_content = capturedContent;
        const QFileInfo requestInfo(capturedRequest);
        result.request_name_valid = requestInfo.fileName().startsWith(QStringLiteral("openfocus-shell-"))
            && requestInfo.fileName().endsWith(QStringLiteral(".json"));
        result.request_in_temp = QFileInfo(QDir::cleanPath(requestInfo.absolutePath()))
            .absoluteFilePath().compare(
                QFileInfo(QDir::cleanPath(QDir(QDir::tempPath()).absolutePath())).absoluteFilePath(),
                Qt::CaseInsensitive) == 0;
        result.request_json_matches = json_paths_match(capturedBytes,
            {QStringLiteral("C:/图像/帧 01.png"), QStringLiteral("C:/tmp/栈_02.tif")}, &result.error);
        const QByteArray expectedCompact = QJsonDocument(QJsonArray{
            QStringLiteral("C:/图像/帧 01.png"), QStringLiteral("C:/tmp/栈_02.tif")})
            .toJson(QJsonDocument::Compact);
        result.request_consumed_by_launcher = capturedBytes == expectedCompact;
        result.executable_forwarded = capturedExecutable == executablePath;
        result.request_args_forwarded = capturedArguments.size() == 2
            && capturedArguments.at(0) == QStringLiteral("--shell-import")
            && capturedArguments.at(1) == capturedRequest;
        data->Release();
        dropTarget->Release();
        if (!capturedRequest.isEmpty()) QFile::remove(capturedRequest);
    }
    if (!(result.drop_ok && result.effect_copy && result.request_created
            && result.request_name_valid && result.request_in_temp
            && result.request_json_matches && result.request_consumed_by_launcher
            && result.executable_forwarded && result.request_args_forwarded)) {
        target->Release();
        return fail(QStringLiteral("successful synthetic drop self-test failed"));
    }

    // Launcher failure must clean the request file, clear effect, and return E_FAIL.
    {
        Options launchOptions = options;
        QString failedRequest;
        launchOptions.launcher = [&](const QString&, const QStringList& arguments, QString* error) {
            failedRequest = arguments.size() >= 2 ? arguments.at(1) : QString();
            if (error) *error = QStringLiteral("synthetic launch rejected");
            return false;
        };
        auto context = std::make_shared<DropContext>();
        context->options = launchOptions;
        auto* rawTarget = new ShellDropTarget(context);
        IDropTarget* dropTarget = nullptr;
        rawTarget->QueryInterface(kIidDropTarget, reinterpret_cast<void**>(&dropTarget));
        rawTarget->Release();
        auto* data = new SyntheticDropData({QStringLiteral("C:/tmp/failure.png")});
        DWORD effect = 3;
        const HRESULT dropResult = dropTarget->Drop(data, 0, POINTL{0, 0}, &effect);
        result.launch_failure_e_fail = dropResult == E_FAIL;
        result.launch_failure_effect_zero = effect == 0;
        result.launch_failure_cleaned = !failedRequest.isEmpty() && !QFileInfo::exists(failedRequest);
        data->Release();
        dropTarget->Release();
    }
    if (!(result.launch_failure_e_fail && result.launch_failure_effect_zero
            && result.launch_failure_cleaned)) {
        target->Release();
        return fail(QStringLiteral("launcher failure cleanup self-test failed"));
    }

    // Empty CF_HDROP selection must fail closed with E_FAIL and effect 0.
    {
        auto context = std::make_shared<DropContext>();
        context->options = options;
        auto* rawTarget = new ShellDropTarget(context);
        IDropTarget* dropTarget = nullptr;
        rawTarget->QueryInterface(kIidDropTarget, reinterpret_cast<void**>(&dropTarget));
        rawTarget->Release();
        auto* data = new SyntheticDropData({});
        DWORD effect = 3;
        const HRESULT dropResult = dropTarget->Drop(data, 0, POINTL{0, 0}, &effect);
        result.empty_selection_rejected = dropResult == E_FAIL && effect == 0;
        data->Release();
        dropTarget->Release();
    }
    target->Release();
    if (!result.empty_selection_rejected) {
        return fail(QStringLiteral("empty selection rejection self-test failed"));
    }
    result.ok = true;
    return result;
}

#else  // !Q_OS_WIN

QString shell_server_executable_path() { return {}; }

int run_shell_server(const QString&, int timeoutMs) {
    Q_UNUSED(timeoutMs);
    std::fprintf(stderr, "shell-server: Windows Explorer activation is only available on Windows.\n");
    return 2;
}

int shell_server_testing::run_server_with_options(const Options&) {
    std::fprintf(stderr, "shell-server: Windows Explorer activation is only available on Windows.\n");
    return 2;
}

shell_server_testing::SelfTestResult shell_server_testing::run_self_test(
        const QString&, int timeoutMs) {
    Q_UNUSED(timeoutMs);
    SelfTestResult result;
    result.error = QStringLiteral("shell server self-test requires Windows.");
    return result;
}

#endif  // Q_OS_WIN

}  // namespace openfocus::native_gui
