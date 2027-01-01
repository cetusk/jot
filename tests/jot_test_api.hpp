// tests/jot_test_api.hpp -- Modular test suite interface (Phase 5.2)
// Allows Phase 5+ adversarial suites to live in independent translation units compiled in parallel.
#pragma once

#include <filesystem>
#include <format>
#include <functional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

namespace jot_tests {

inline constexpr unsigned kTotalSuites = 114;

inline void check(bool ok, std::string_view what, std::source_location site = std::source_location::current()) {
    if (!ok) throw std::runtime_error(std::format("{}:{}: {}", site.file_name(), site.line(), what));
}

inline std::filesystem::path repo_root() {
    return std::filesystem::path(__FILE__).parent_path().parent_path();
}

using SuiteFn = std::function<void(unsigned, const char*, const std::function<void()>&)>;

void run_phase5_suites(const std::filesystem::path& bootstrap_dir, const SuiteFn& suite);
void run_phase7_suites(const std::filesystem::path& bootstrap_dir, const SuiteFn& suite);

}  // namespace jot_tests
