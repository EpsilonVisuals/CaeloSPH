#pragma once
#include <filesystem>
#include <string_view>

namespace caelosph::fatal_error {
void install();
void output(const std::filesystem::path& directory);
void stage(const wchar_t* name) noexcept;
void detail(std::string_view text) noexcept;
void report(const char* message) noexcept;
} // namespace caelosph::fatal_error
