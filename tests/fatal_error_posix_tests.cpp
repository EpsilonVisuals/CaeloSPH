#include "platform/fatal_error.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::filesystem::path directory(argv[1]);
    caelosph::fatal_error::install();
    caelosph::fatal_error::output(directory);
    caelosph::fatal_error::stage(L"Linux diagnostics test");
    caelosph::fatal_error::detail("stage detail");
    caelosph::fatal_error::report("example failure");
    std::ifstream file(directory / "error.txt");
    const std::string text{std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>()};
    if (!file.is_open() || text.find("example failure") == std::string::npos ||
        text.find("Linux diagnostics test") == std::string::npos ||
        text.find("stage detail") == std::string::npos) {
        std::cerr << "Expected diagnostics not found\n";
        return 1;
    }
    return 0;
}
