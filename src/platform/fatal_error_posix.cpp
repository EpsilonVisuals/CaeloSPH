#include "platform/fatal_error.hpp"
#include <atomic>
#include <codecvt>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <locale>
#include <string>
#include <unistd.h>

namespace caelosph::fatal_error {
namespace {
std::atomic<const wchar_t*> current_stage{L"Starting CaeloSPH"};
std::atomic_flag reporting = ATOMIC_FLAG_INIT;
std::filesystem::path log_path;
thread_local char current_detail[1024]{};

std::filesystem::path temporary_log() {
    return std::filesystem::temp_directory_path() /
        ("CaeloSPH-error-" + std::to_string(static_cast<long long>(getpid())) + ".txt");
}

std::string stage_utf8() {
    return std::wstring_convert<std::codecvt_utf8<wchar_t>>{}.to_bytes(current_stage.load());
}
} // namespace

void stage(const wchar_t* name) noexcept { current_stage.store(name); }

void detail(std::string_view text) noexcept {
    const auto size = text.copy(current_detail, sizeof(current_detail) - 1);
    current_detail[size] = '\0';
}

void output(const std::filesystem::path& directory) {
    try {
        const auto absolute = std::filesystem::absolute(directory);
        std::filesystem::create_directories(absolute);
        log_path = absolute / "error.txt";
    } catch (...) {}
}

void report(const char* message) noexcept {
    if (reporting.test_and_set()) return;
    try {
        const std::string text = "CaeloSPH could not continue.\n\n" +
            std::string(message ? message : "Unknown error") + "\n\nStage: " +
            stage_utf8() + (current_detail[0] ? "\n" : "") + current_detail + "\n";
        std::fputs(text.c_str(), stderr);
        auto path = log_path.empty() ? temporary_log() : log_path;
        std::ofstream file(path);
        if (!file) {
            path = temporary_log();
            file.clear();
            file.open(path);
        }
        if (file) {
            file << text << "\nError log: " << path.string() << '\n';
            std::fprintf(stderr, "\nError log: %s\n", path.c_str());
        }
    } catch (...) {
        std::fprintf(stderr, "CaeloSPH could not continue: %s\n",
            message ? message : "Unknown error");
    }
}

void install() {
    try { log_path = temporary_log(); } catch (...) {}
    std::set_terminate([] {
        try {
            if (auto err = std::current_exception()) std::rethrow_exception(err);
        } catch (const std::exception& err) {
            report(err.what());
            std::_Exit(3);
        } catch (...) {}
        report("Unexpected termination (no standard exception message).");
        std::_Exit(3);
    });
}
} // namespace caelosph::fatal_error
