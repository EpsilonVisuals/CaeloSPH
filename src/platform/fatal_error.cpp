#include "platform/fatal_error.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

namespace caelosph::fatal_error {
namespace {
std::atomic<const wchar_t*> current_stage{L"Starting CaeloSPH"};
std::atomic_flag reporting = ATOMIC_FLAG_INIT;
wchar_t log_path[32768]{};
thread_local wchar_t current_detail[1024]{};

void show(const wchar_t* reason) noexcept {
    if (reporting.test_and_set()) return;
    wchar_t text[8192]{};
    const auto* detail_break = current_detail[0] ? L"\r\n" : L"";
    _snwprintf_s(text, _TRUNCATE,
        L"CaeloSPH could not continue.\r\n\r\n%s\r\n\r\nStage: %s%s%s\r\n\r\nError log: %s",
        reason, current_stage.load(), detail_break, current_detail, log_path);
    HANDLE file = CreateFileW(log_path, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        wchar_t temporary[MAX_PATH]{};
        if (GetTempPathW(MAX_PATH, temporary)) {
            _snwprintf_s(log_path, _TRUNCATE, L"%sCaeloSPH-error-%lu.txt", temporary, GetCurrentProcessId());
            file = CreateFileW(log_path, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        _snwprintf_s(text, _TRUNCATE,
            L"CaeloSPH could not continue.\r\n\r\n%s\r\n\r\nStage: %s%s%s\r\n\r\nFallback error log: %s",
            reason, current_stage.load(), detail_break, current_detail, log_path);
    }
    if (file != INVALID_HANDLE_VALUE) {
        char utf8[32768]{};
        const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, utf8, sizeof(utf8), nullptr, nullptr);
        DWORD written{};
        if (size > 1) WriteFile(file, utf8, static_cast<DWORD>(size - 1), &written, nullptr);
        FlushFileBuffers(file);
        CloseHandle(file);
    }
    MessageBoxW(nullptr, text, L"CaeloSPH - Error", MB_OK | MB_ICONERROR | MB_SETFOREGROUND | MB_TASKMODAL);
}

LONG WINAPI unhandled(EXCEPTION_POINTERS* exception) {
    wchar_t text[256]{};
    const auto module = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
    const auto address = reinterpret_cast<std::uintptr_t>(exception->ExceptionRecord->ExceptionAddress);
    _snwprintf_s(text, _TRUNCATE,
        L"Unhandled Windows exception: 0x%08lX\r\nAddress: %p\r\nModule base: 0x%p\r\nModule offset: 0x%llX",
        exception->ExceptionRecord->ExceptionCode, exception->ExceptionRecord->ExceptionAddress,
        reinterpret_cast<void*>(module), static_cast<unsigned long long>(address - module));
    show(text);
    return EXCEPTION_EXECUTE_HANDLER;
}
} // namespace

void stage(const wchar_t* name) noexcept { current_stage.store(name); }

void detail(std::string_view text) noexcept {
    current_detail[0] = 0;
    if (text.empty()) return;
    const auto size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), current_detail, 1023);
    if (size > 0) current_detail[size] = 0;
}

void output(const std::filesystem::path& directory) {
    try {
        const auto absolute = std::filesystem::absolute(directory);
        std::filesystem::create_directories(absolute);
        const auto path = absolute / L"error.txt";
        wcsncpy_s(log_path, path.c_str(), _TRUNCATE);
    } catch (...) {}
}

void report(const char* message) noexcept {
    wchar_t text[4096]{};
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, message, -1, text, 4096)) {
        if (!MultiByteToWideChar(CP_ACP, 0, message, -1, text, 4096)) {
            wcscpy_s(text, L"Error text could not be decoded.");
        }
    }
    show(text);
}

void install() {
    wchar_t temporary[MAX_PATH]{};
    GetTempPathW(MAX_PATH, temporary);
    _snwprintf_s(log_path, _TRUNCATE, L"%sCaeloSPH-error-%lu.txt", temporary, GetCurrentProcessId());
    SetUnhandledExceptionFilter(unhandled);
    std::set_terminate([] {
        try {
            if (auto err = std::current_exception()) std::rethrow_exception(err);
        } catch (const std::exception& err) {
            report(err.what());
            ExitProcess(3);
        } catch (...) {}
        report("Unexpected termination (no standard exception message).");
        ExitProcess(3);
    });
}
} // namespace caelosph::fatal_error
