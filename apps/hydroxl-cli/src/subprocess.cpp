// apps/hydroxl-cli/src/subprocess.cpp
#include "subprocess.h"

#include <algorithm>
#include <chrono>
#include <filesystem>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <thread>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
extern char** environ;
#endif

namespace fs = std::filesystem;

namespace hydroxl_cli {

#if defined(_WIN32)

namespace {

std::wstring widen(const std::string& s) { return fs::u8path(s).wstring(); }

// Quoting rules of CommandLineToArgvW.
std::wstring quoteArg(const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) return a;
    std::wstring out = L"\"";
    size_t slashes = 0;
    for (wchar_t c : a) {
        if (c == L'\\') {
            ++slashes;
            continue;
        }
        out.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        out += c;
    }
    out.append(slashes * 2, L'\\');
    return out + L"\"";
}

// CreateProcess would also look in the current directory; search PATH only.
std::wstring resolveProgram(const std::string& name) {
    const std::wstring w = widen(name);
    if (w.find_first_of(L"\\/:") != std::wstring::npos) return w;
    std::vector<wchar_t> path(32768);
    const DWORD n = GetEnvironmentVariableW(L"PATH", path.data(), static_cast<DWORD>(path.size()));
    std::wstring rest(path.data(), n < path.size() ? n : 0);
    while (!rest.empty()) {
        const size_t sep = rest.find(L';');
        const fs::path dir(rest.substr(0, sep));
        rest = sep == std::wstring::npos ? L"" : rest.substr(sep + 1);
        std::error_code ec;
        if (dir.is_absolute() && fs::is_regular_file(dir / (w + L".exe"), ec)) return (dir / (w + L".exe")).wstring();
    }
    return L"";
}

} // namespace

ProcessResult runProcess(const std::vector<std::string>& argv, Output mode, int timeout_seconds, const std::atomic<bool>* cancel) {
    ProcessResult r;
    const std::wstring program = resolveProgram(argv[0]);
    if (program.empty()) return r;
    std::wstring cmd = quoteArg(program);
    for (size_t i = 1; i < argv.size(); ++i) cmd += L" " + quoteArg(widen(argv[i]));

    HANDLE rd = nullptr, wr = nullptr;
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    if (mode != Output::INHERIT) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        if (!CreatePipe(&rd, &wr, &sa, 0)) return r;
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = wr;
        si.hStdError = mode == Output::CAPTURE_MERGED ? wr : GetStdHandle(STD_ERROR_HANDLE);
    }
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(program.c_str(), &cmd[0], nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    if (wr) CloseHandle(wr);
    if (!ok) {
        if (rd) CloseHandle(rd);
        return r;
    }
    r.started = true;
    std::thread reader;
    if (rd) {
        reader = std::thread([&] {
            char buf[4096];
            DWORD n = 0;
            while (ReadFile(rd, buf, sizeof(buf), &n, nullptr) && n > 0) r.out.append(buf, n);
        });
    }
    const ULONGLONG begin = GetTickCount64();
    DWORD waited = WAIT_TIMEOUT;
    for (bool again = true; again && waited == WAIT_TIMEOUT;) {
        const ULONGLONG limit = timeout_seconds > 0 ? ULONGLONG(timeout_seconds) * 1000 : 0, passed = GetTickCount64() - begin;
        const DWORD rest = limit == 0 ? INFINITE : static_cast<DWORD>(limit > passed ? limit - passed : 0);
        waited = WaitForSingleObject(pi.hProcess, cancel ? std::min<DWORD>(rest, 50) : rest);
        again = cancel && !*cancel && rest > 0;
    }
    if (waited == WAIT_TIMEOUT) {
        r.timed_out = true;
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, INFINITE);
    }
    if (reader.joinable()) reader.join();
    DWORD code = 1;
    if (!r.timed_out && GetExitCodeProcess(pi.hProcess, &code)) r.exit_code = static_cast<int>(code);
    if (rd) CloseHandle(rd);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return r;
}

std::string currentExecutablePath() {
    std::vector<wchar_t> buf(32768);
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0 || n >= buf.size()) return "";
    std::error_code ec;
    const fs::path p = fs::canonical(fs::path(std::wstring(buf.data(), n)), ec);
    return ec ? "" : p.u8string();
}

#else

ProcessResult runProcess(const std::vector<std::string>& argv, Output mode, int timeout_seconds, const std::atomic<bool>* cancel) {
    ProcessResult r;
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);

    int fds[2] = {-1, -1};
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (mode != Output::INHERIT) {
        if (pipe(fds) != 0) {
            posix_spawn_file_actions_destroy(&fa);
            return r;
        }
        fcntl(fds[0], F_SETFD, FD_CLOEXEC);
        posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
        if (mode == Output::CAPTURE_MERGED) posix_spawn_file_actions_adddup2(&fa, fds[1], STDERR_FILENO);
        posix_spawn_file_actions_addclose(&fa, fds[1]);
    }
    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, args[0], &fa, nullptr, args.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    if (fds[1] >= 0) close(fds[1]);
    if (rc != 0) {
        if (fds[0] >= 0) close(fds[0]);
        return r;
    }
    r.started = true;

    using clock = std::chrono::steady_clock;
    const auto deadline = clock::now() + std::chrono::seconds(timeout_seconds);
    auto expired = [&] { return (timeout_seconds > 0 && clock::now() >= deadline) || (cancel && *cancel); };
    bool open = fds[0] >= 0;
    int status = 0;
    for (;;) {
        if (open) {
            pollfd p{fds[0], POLLIN, 0};
            if (poll(&p, 1, 50) > 0) {
                char buf[4096];
                const ssize_t n = read(fds[0], buf, sizeof(buf));
                if (n > 0) {
                    r.out.append(buf, static_cast<size_t>(n));
                    continue;
                }
                if (n == 0 || errno != EINTR) open = false;
            }
        }
        const pid_t w = waitpid(pid, &status, open || timeout_seconds > 0 || cancel ? WNOHANG : 0);
        if (w == pid) {
            // Collect what is left without waiting on grandchildren that hold the pipe.
            if (fds[0] >= 0) {
                fcntl(fds[0], F_SETFL, O_NONBLOCK);
                char buf[4096];
                ssize_t n;
                while ((n = read(fds[0], buf, sizeof(buf))) > 0) r.out.append(buf, static_cast<size_t>(n));
            }
            break;
        }
        if (w < 0 && errno != EINTR) break;
        if (expired()) {
            r.timed_out = true;
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            break;
        }
        if (!open) usleep(20000);
    }
    if (fds[0] >= 0) close(fds[0]);
    if (!r.timed_out && WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    // posix_spawnp reports a missing program this way on some platforms.
    if (r.exit_code == 127) r.started = false;
    return r;
}

std::string currentExecutablePath() {
    std::error_code ec;
#if defined(__APPLE__)
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::string buf(n, '\0');
    if (_NSGetExecutablePath(&buf[0], &n) != 0) return "";
    const fs::path p = fs::canonical(buf.c_str(), ec);
#else
    const fs::path p = fs::canonical("/proc/self/exe", ec);
#endif
    return ec ? "" : p.string();
}

#endif

std::string systemTool(const char* name) {
#if defined(_WIN32)
    // curl and tar ship with Windows 10+. Other copies on PATH (Git, MSYS) treat C:\ differently.
    wchar_t dir[MAX_PATH];
    if (GetSystemDirectoryW(dir, MAX_PATH) > 0) return (fs::path(dir) / (std::string(name) + ".exe")).u8string();
#endif
    return name;
}

} // namespace hydroxl_cli
