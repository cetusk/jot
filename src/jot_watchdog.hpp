// jot_watchdog.hpp -- independent Supervisory Watchdog (PHASE_2_4_SPEC section 3; namespace jot)
//
// One SupervisoryWatchdog guards one execution window of a verified unit:
//
//   * trip_flag_  a 64-byte-aligned std::atomic<uint64_t> holding the WatchdogReason (0 = running). The
//                 unit polls it through KernelCtx::watchdog_flag (cap.watchdog_poll(): a plain 8-byte load,
//                 no call, no syscall); the host trips it exactly once (first reason wins: compare-exchange
//                 from 0), so the reported reason is never overwritten by a later trip.
//   * supervisor  with deadline_ms > 0 an independent std::thread waits on a condition variable in
//                 check_interval_us steps and trips DeadlineExceeded at the deadline. finish() / the
//                 destructor set stop_requested_, notify and join: the supervisor wakes immediately (no
//                 sleep to run out), is never detached and never outlives the watchdog.
//   * cancel()    ManualCancel from any thread; trip_quota() QuotaExceeded (capability dispatcher);
//                 trip_thermal() ThermalTrip (thermal self-monitor; WatchdogConfig::max_freq_drop_pct).
//
// Cross-OS: standard C++ only (std::thread / std::mutex / std::condition_variable / std::atomic).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace jot {

enum class WatchdogReason : uint64_t { None = 0, DeadlineExceeded = 1, ManualCancel = 2, ThermalTrip = 3, QuotaExceeded = 4 };

inline constexpr const char* watchdog_reason_name(WatchdogReason r) noexcept {
    switch (r) {
        case WatchdogReason::None: return "none";
        case WatchdogReason::DeadlineExceeded: return "deadline_exceeded";
        case WatchdogReason::ManualCancel: return "manual_cancel";
        case WatchdogReason::ThermalTrip: return "thermal_trip";
        case WatchdogReason::QuotaExceeded: return "quota_exceeded";
    }
    return "?";
}

struct WatchdogConfig {
    uint64_t deadline_ms = 0;        // 0: no supervisor thread (cancel() / trip_quota() still work)
    uint64_t check_interval_us = 200;
    // Thermal self-monitor threshold (PHASE_2_4_SPEC section 3): the largest tolerated drop of the sustained core
    // frequency below its window-start value, in percent. 0 disables it; a host frequency monitor that observes a
    // larger drop calls trip_thermal() (ThermalTrip). Clamped to [0, 100] by SupervisoryWatchdog (NaN -> 0).
    double max_freq_drop_pct = 0.0;
};

struct WatchdogReport {
    bool tripped = false;
    WatchdogReason reason = WatchdogReason::None;
    uint64_t elapsed_us = 0;  // construction -> finish()
};

// The flag KernelCtx::watchdog_flag points at when no watchdog supervises the call: never tripped.
alignas(64) inline constexpr uint64_t kWatchdogZeroFlag = 0;

// The trip flag is read by verified machine code as a plain aligned u64 (KernelCtx::watchdog_flag).
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) && std::atomic<uint64_t>::is_always_lock_free,
              "the watchdog trip flag must be a lock-free 8-byte word");

#if defined(_MSC_VER) && !defined(__clang__)
// alignas(64) trip_flag_ pads the class to whole cache lines by design (C4324 is that padding notice).
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

class SupervisoryWatchdog {
public:
    explicit SupervisoryWatchdog(WatchdogConfig cfg = {}) : cfg_(cfg), start_(std::chrono::steady_clock::now()) {
        cfg_.check_interval_us = std::clamp<uint64_t>(cfg_.check_interval_us, 1, 1'000'000);
        const double pct = cfg_.max_freq_drop_pct;
        cfg_.max_freq_drop_pct = pct > 0.0 ? std::min(pct, 100.0) : 0.0;  // also maps NaN to 0 (disabled)
        if (cfg_.deadline_ms > 0) thread_ = std::thread([this] { supervise(); });
    }
    ~SupervisoryWatchdog() { stop(); }
    SupervisoryWatchdog(const SupervisoryWatchdog&) = delete;
    SupervisoryWatchdog& operator=(const SupervisoryWatchdog&) = delete;
    SupervisoryWatchdog(SupervisoryWatchdog&&) = delete;
    SupervisoryWatchdog& operator=(SupervisoryWatchdog&&) = delete;

    // First trip wins; true iff this call tripped the flag. Callable from any thread at any time.
    bool cancel() noexcept { return trip(WatchdogReason::ManualCancel); }
    bool trip_quota() noexcept { return trip(WatchdogReason::QuotaExceeded); }
    bool trip_thermal() noexcept { return trip(WatchdogReason::ThermalTrip); }
    // Phase 4.7C: jot run --replay trips the flag with the recorded reason at the recorded gate call (None: nothing)
    bool trip_as(WatchdogReason r) noexcept { return r != WatchdogReason::None && trip(r); }

    bool tripped() const noexcept { return trip_flag_.load(std::memory_order_acquire) != 0; }
    WatchdogReason reason() const noexcept { return WatchdogReason(trip_flag_.load(std::memory_order_acquire)); }

    // Never null: the flag verified code polls.
    const std::atomic<uint64_t>* flag_ptr() const noexcept { return &trip_flag_; }
    // The same word as the plain `const uint64_t*` KernelCtx::watchdog_flag carries (machine code reads it
    // with an ordinary aligned 8-byte load; C++ only ever accesses it through the atomic).
    const uint64_t* raw_flag() const noexcept { return reinterpret_cast<const uint64_t*>(&trip_flag_); }

    // Disarms (stops and joins the supervisor) and reports. Idempotent: later calls return the same report.
    WatchdogReport finish() {
        stop();
        if (!finished_) {
            finished_ = true;
            report_.reason = reason();
            report_.tripped = report_.reason != WatchdogReason::None;
            report_.elapsed_us = uint64_t(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_).count());
        }
        return report_;
    }

    const WatchdogConfig& config() const noexcept { return cfg_; }
    bool supervised() const noexcept { return cfg_.deadline_ms > 0; }

private:
    bool trip(WatchdogReason r) noexcept {
        uint64_t expected = 0;
        return trip_flag_.compare_exchange_strong(expected, uint64_t(r), std::memory_order_acq_rel, std::memory_order_acquire);
    }

    void stop() noexcept {
        if (!thread_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lk(mu_);
            stop_requested_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    void supervise() {
        const auto deadline = start_ + std::chrono::milliseconds(cfg_.deadline_ms);
        const auto step = std::chrono::microseconds(cfg_.check_interval_us);
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_requested_) {
            if (trip_flag_.load(std::memory_order_acquire) != 0) return;  // already tripped (cancel / quota)
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                trip(WatchdogReason::DeadlineExceeded);
                return;
            }
            const auto wait = std::min<std::chrono::steady_clock::duration>(deadline - now, step);
            cv_.wait_for(lk, wait, [this] { return stop_requested_; });
        }
    }

    alignas(64) std::atomic<uint64_t> trip_flag_{0};
    WatchdogConfig cfg_;
    std::chrono::steady_clock::time_point start_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_requested_ = false;  // guarded by mu_
    std::thread thread_;
    bool finished_ = false;
    WatchdogReport report_{};
};

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

}  // namespace jot
