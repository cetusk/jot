// jot_realtime.hpp -- Phase 4.1B: zero-jitter real-time host runtime (docs/PHASE_4_1_SPEC.md section 3)
//
//   RtClock          monotonic nanoseconds, serialized TSC, ~2 ms TSC calibration, hybrid sleep + spin pacer,
//                    page prefault + best-effort lock
//   RtTripleBuffer   wait-free single-producer / single-consumer handoff of the latest complete frame
//   RtFixedStep      exact integer-nanosecond fixed-timestep accumulator with a spiral-of-death clamp
//   RtFramePacer     fixed-period frame loop around a verified kernel; RtFrameStats: work, start jitter, deadlines
//
// Self-contained: the C++ standard library and the OS only (Windows: kernel32; Linux: libc). Nothing here allocates
// while a frame loop runs: RtFramePacer owns its sample buffers before the first tick.
//
// What is proven and what is measured: the cycle bound of a kernel (req proof.wcet_cycles) is a static property of its
// machine code, proven by the Minimal TCB and by jotc. The percentiles below are measurements of one run on one host, and a
// general-purpose OS can preempt any thread at any time: RtFrameStats reports misses, it cannot rule them out.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#define JOT_RT_X64 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#else
#define JOT_RT_X64 0
#endif

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // structure was padded due to alignment specifier: the cache-line isolation is the point
#endif

namespace jot {

inline constexpr size_t kRtCacheLine = 64;
inline constexpr size_t kRtPageBytes = 4096;

// =====================================================================================
// 1. RtClock
// =====================================================================================
class RtClock {
public:
    // Monotonic nanoseconds (QueryPerformanceCounter / CLOCK_MONOTONIC). The epoch is arbitrary.
    static uint64_t now_ns() noexcept {
#if defined(_WIN32)
        static const uint64_t freq = [] {
            LARGE_INTEGER f;
            QueryPerformanceFrequency(&f);
            return uint64_t(f.QuadPart);
        }();
        LARGE_INTEGER c;
        QueryPerformanceCounter(&c);
        // seconds and remainder apart: ticks * 10^9 would overflow after half an hour at 10 MHz
        const uint64_t t = uint64_t(c.QuadPart);
        return t / freq * 1'000'000'000ull + t % freq * 1'000'000'000ull / freq;
#else
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return uint64_t(ts.tv_sec) * 1'000'000'000ull + uint64_t(ts.tv_nsec);
#endif
    }

    // The time-stamp counter after every earlier instruction has executed; later ones cannot start before the read (lfence).
    static uint64_t rdtscp() noexcept {
#if JOT_RT_X64
        unsigned aux = 0;
        const uint64_t t = __rdtscp(&aux);
        _mm_lfence();
        return t;
#elif defined(__aarch64__)
        uint64_t t = 0;
        __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t));
        return t;
#else
        return now_ns();
#endif
    }

    static void pause() noexcept {
#if JOT_RT_X64
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    // TSC frequency in Hz, measured over ~2 ms of now_ns(). The TSC counts reference cycles (invariant TSC), not the
    // core cycles of the current turbo state, and not the abstract cycles of proof.wcet_cycles.
    static uint64_t calibrate_tsc_hz() noexcept {
        struct Sample {
            uint64_t ns, tsc;
        };
        // the tightest of a few (now, tsc, now) brackets: an interrupt between the two clocks would skew the result
        const auto sample = []() noexcept {
            Sample best{0, 0};
            uint64_t width = std::numeric_limits<uint64_t>::max();
            for (int k = 0; k < 16; ++k) {
                const uint64_t a = now_ns(), t = rdtscp(), b = now_ns();
                if (b - a < width) {
                    width = b - a;
                    best = Sample{a + (b - a) / 2, t};
                }
            }
            return best;
        };
        const Sample s0 = sample();
        while (now_ns() - s0.ns < 2'000'000ull) pause();
        const Sample s1 = sample();
        const double hz = double(s1.tsc - s0.tsc) * 1e9 / double(s1.ns - s0.ns);
        return uint64_t(hz + 0.5);
    }

    // Returns at the first observation of now_ns() >= target_ns, and returns that time. Sleeps while the target is further
    // away than spin_margin_ns plus the oversleep seen so far on this thread (1 ms at least on Windows, 0.1 ms on Linux),
    // then spins.
    static uint64_t wait_until_ns(uint64_t target_ns, uint64_t spin_margin_ns = 150'000) noexcept {
        thread_local uint64_t oversleep = kFirstOversleepNs;
        uint64_t t = now_ns();
        while (t < target_ns) {
            const uint64_t left = target_ns - t;
            if (left > spin_margin_ns && left - spin_margin_ns > oversleep + kMinSleepNs) {
                const uint64_t nap = left - spin_margin_ns - oversleep;
                sleep_ns(nap);
                const uint64_t u = now_ns();
                const uint64_t late = u - t > nap ? u - t - nap : 0;
                oversleep = std::max(late, oversleep - oversleep / 64);  // forget one bad wake-up slowly
                oversleep = std::clamp(oversleep, kFirstOversleepNs, kMaxOversleepNs);
                t = u;
                continue;
            }
            pause();
            t = now_ns();
        }
        return t;
    }

    // Writes one byte (its own value) of every 4 KiB page of the writable range [ptr, ptr + bytes), so that no page of it
    // faults later, then asks the OS to keep the range resident. Returns whether the lock was granted: without the
    // privilege or the quota it is not, and the pages are still mapped. Not while another thread writes to the range.
    static bool prefault_and_lock(void* ptr, size_t bytes) noexcept {
        if (ptr == nullptr || bytes == 0) return false;
        volatile unsigned char* const p = static_cast<volatile unsigned char*>(ptr);
        const size_t first = kRtPageBytes - size_t(reinterpret_cast<uintptr_t>(ptr) % kRtPageBytes);  // to the next page
        p[0] = p[0];
        for (size_t at = first; at < bytes; at += kRtPageBytes) p[at] = p[at];
#if defined(_WIN32)
        return VirtualLock(ptr, bytes) != 0;
#else
        return mlock(ptr, bytes) == 0;
#endif
    }

private:
    static constexpr uint64_t kMinSleepNs = 50'000;
    static constexpr uint64_t kMaxOversleepNs = 20'000'000;
#if defined(_WIN32)
    static constexpr uint64_t kFirstOversleepNs = 1'000'000;
#else
    static constexpr uint64_t kFirstOversleepNs = 100'000;
#endif

    static void sleep_ns(uint64_t ns) noexcept {
#if defined(_WIN32)
        // Sleep() has the granularity of the system timer tick (up to 15.6 ms); a high-resolution waitable timer has ~0.5 ms.
#if !defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
        constexpr DWORD kHighResolution = 0x00000002;
#else
        constexpr DWORD kHighResolution = CREATE_WAITABLE_TIMER_HIGH_RESOLUTION;
#endif
        struct Timer {
            HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, kHighResolution, TIMER_ALL_ACCESS);
            Timer() = default;
            Timer(const Timer&) = delete;
            Timer& operator=(const Timer&) = delete;
            ~Timer() {
                if (h != nullptr) CloseHandle(h);
            }
        };
        thread_local const Timer timer;
        if (timer.h != nullptr) {
            LARGE_INTEGER due;
            due.QuadPart = -LONGLONG(std::min<uint64_t>(ns / 100, uint64_t(std::numeric_limits<LONGLONG>::max())));
            if (SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE) && WaitForSingleObject(timer.h, INFINITE) == WAIT_OBJECT_0) return;
        }
#endif
        std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(ns, 3'600'000'000'000ull)));
    }
};

// =====================================================================================
// 2. RtTripleBuffer<T>
// =====================================================================================
// One writer thread, one reader thread. The writer owns the back slot, the reader the front slot, and the third one is in
// the middle; both sides trade theirs for the middle one with a single atomic exchange. Every operation is wait-free, and the
// reader always gets the newest complete frame: older ones are overwritten unseen, none is ever seen half written.
template <class T>
class RtTripleBuffer {
public:
    RtTripleBuffer() = default;
    explicit RtTripleBuffer(const T& initial) : slots_{Slot{initial}, Slot{initial}, Slot{initial}} {}
    RtTripleBuffer(const RtTripleBuffer&) = delete;
    RtTripleBuffer& operator=(const RtTripleBuffer&) = delete;

    // ---- writer thread ----
    // The private back slot. After publish() this is another slot, with the contents of some older frame: write all of it.
    T& write_slot() noexcept { return slots_[back_].value; }
    void publish() noexcept {
        // release: the frame is complete before its index is visible; acquire: the reader is done with the slot coming back
        back_ = uint8_t(state_.exchange(uint8_t(back_ | kDirty), std::memory_order_acq_rel) & kIndex);
    }

    // ---- reader thread ----
    // Takes the newest published frame, if there is one since the last call.
    bool acquire_latest() noexcept {
        if ((state_.load(std::memory_order_relaxed) & kDirty) == 0) return false;
        front_ = uint8_t(state_.exchange(front_, std::memory_order_acq_rel) & kIndex);
        return true;
    }
    const T& read_slot() const noexcept { return slots_[front_].value; }

    static constexpr bool is_always_lock_free = std::atomic<uint8_t>::is_always_lock_free;

private:
    static constexpr uint8_t kIndex = 3, kDirty = 4;
    struct alignas(kRtCacheLine) Slot {
        T value{};
    };
    static_assert(std::atomic<uint8_t>::is_always_lock_free);
    static_assert(alignof(Slot) >= kRtCacheLine && sizeof(Slot) % kRtCacheLine == 0);

    Slot slots_[3]{};
    alignas(kRtCacheLine) std::atomic<uint8_t> state_{1};  // index of the middle slot, kDirty: not read yet
    alignas(kRtCacheLine) uint8_t back_ = 0;               // writer only
    alignas(kRtCacheLine) uint8_t front_ = 2;              // reader only
};

// =====================================================================================
// 3. RtFixedStep
// =====================================================================================
struct RtStep {
    uint32_t substeps_to_run = 0;
    float alpha_f32 = 0.0f;  // position between the last two states, in [0, 1)
    bool clamped = false;    // more than max_substeps were due: the surplus whole steps were dropped
};

// Integer nanoseconds throughout: after any number of calls, ticks() * step_ns + dropped_steps() * step_ns + remainder_ns()
// is exactly the time put in, as long as neither counter has reached UINT64_MAX: there it stays (`UINT64_MAX or more`).
class RtFixedStep {
public:
    explicit constexpr RtFixedStep(uint64_t step_ns, uint32_t max_substeps = 4) noexcept
        : step_ns_(step_ns ? step_ns : 1), max_substeps_(max_substeps ? max_substeps : 1) {}

    constexpr RtStep advance(uint64_t elapsed_ns) noexcept {
        // the remainder is below step_ns, so whole steps are taken from elapsed_ns first and nothing can overflow
        uint64_t due = elapsed_ns / step_ns_;
        const uint64_t part = elapsed_ns % step_ns_;
        if (part >= step_ns_ - acc_ns_) {
            acc_ns_ = part - (step_ns_ - acc_ns_);
            ++due;
        } else {
            acc_ns_ += part;
        }
        RtStep r;
        r.clamped = due > max_substeps_;
        r.substeps_to_run = r.clamped ? max_substeps_ : uint32_t(due);
        ticks_ = saturating_add(ticks_, r.substeps_to_run);
        dropped_ = saturating_add(dropped_, due - r.substeps_to_run);
        // a quotient just below 1 may round up to 1.0f
        r.alpha_f32 = std::min(float(double(acc_ns_) / double(step_ns_)), 0.99999994f);
        return r;
    }
    constexpr void reset() noexcept { acc_ns_ = ticks_ = dropped_ = 0; }

    constexpr uint64_t step_ns() const noexcept { return step_ns_; }
    constexpr uint32_t max_substeps() const noexcept { return max_substeps_; }
    constexpr uint64_t remainder_ns() const noexcept { return acc_ns_; }
    constexpr uint64_t ticks() const noexcept { return ticks_; }
    constexpr uint64_t dropped_steps() const noexcept { return dropped_; }

private:
    static constexpr uint64_t saturating_add(uint64_t a, uint64_t b) noexcept {
        constexpr uint64_t top = std::numeric_limits<uint64_t>::max();
        return a > top - b ? top : a + b;
    }

    uint64_t step_ns_;
    uint32_t max_substeps_;
    uint64_t acc_ns_ = 0, ticks_ = 0, dropped_ = 0;
};

// =====================================================================================
// 4. RtFramePacer, RtFrameStats
// =====================================================================================
struct RtPercentiles {
    uint64_t min = 0, p50 = 0, p99 = 0, p99_9 = 0, max = 0;  // nearest rank: each one is a sample
};

struct RtFrameStats {
    RtPercentiles work_ns;           // kernel time per frame
    RtPercentiles period_jitter_ns;  // |actual start - scheduled start|
    uint64_t deadline_misses = 0;    // frames whose work ended after scheduled start + period
    uint64_t total_frames = 0;
    uint64_t period_ns = 0;
    uint64_t wcet_budget_cycles = 0;  // req proof.wcet_cycles(N)
    uint64_t proven_wcet_cycles = 0;  // wcet_upper of the certificate
    bool schedule_overflow = false;   // the deadline of the last frame is no 64-bit time: no frame was run
};

struct RtPacerConfig {
    uint64_t period_ns = 1'000'000;
    uint64_t spin_margin_ns = 150'000;
    uint64_t wcet_budget_cycles = 0;
    uint64_t proven_wcet_cycles = 0;
    bool raise_priority = true;  // best effort, for the time of run() only
};

class RtFramePacer {
public:
    // Allocates, prefaults and (best effort) locks the buffers of up to max_frames samples.
    RtFramePacer(const RtPacerConfig& config, size_t max_frames) : cfg_(config) {
        if (cfg_.period_ns == 0) cfg_.period_ns = 1;
        reserve(max_frames);
    }
    RtFramePacer(uint64_t period_ns, size_t max_frames) : RtFramePacer(RtPacerConfig{.period_ns = period_ns}, max_frames) {}

    size_t capacity() const noexcept { return work_.size(); }
    const RtPacerConfig& config() const noexcept { return cfg_; }

    // Calls kernel(frame) or kernel() once per period. Frame k is scheduled at t0 + k * period_ns whatever the frames before
    // it did, so a late frame cannot shift the ones behind it. Allocates only before the first frame, and only when num_frames
    // exceeds capacity(). Runs nothing and sets schedule_overflow if t0 + num_frames * period_ns does not fit into 64 bits.
    template <class Kernel>
    RtFrameStats run(size_t num_frames, Kernel&& kernel) {
        RtFrameStats s;
        s.period_ns = cfg_.period_ns;
        s.wcet_budget_cycles = cfg_.wcet_budget_cycles;
        s.proven_wcet_cycles = cfg_.proven_wcet_cycles;
        if (num_frames == 0) return s;
        // every due time and every deadline below is at most t0 + num_frames * period_ns; a minute is for reserve()
        constexpr uint64_t kTop = std::numeric_limits<uint64_t>::max();
        const uint64_t lead = std::max<uint64_t>(cfg_.period_ns, 1'000'000), now = RtClock::now_ns() + 60'000'000'000ull;
        if (lead > kTop - now || uint64_t(num_frames) > (kTop - now - lead) / cfg_.period_ns) {
            s.schedule_overflow = true;
            return s;
        }
        reserve(num_frames);
        {
            // a loop that only spins would run into the real-time throttling of Linux (50 ms per second): it stays as it is
            const Priority boost(cfg_.raise_priority && cfg_.period_ns / 4 >= cfg_.spin_margin_ns);
            const uint64_t t0 = RtClock::now_ns() + lead;
            for (size_t k = 0; k < num_frames; ++k) {
                const uint64_t due = t0 + uint64_t(k) * cfg_.period_ns;
                const uint64_t start = RtClock::wait_until_ns(due, cfg_.spin_margin_ns);
                if constexpr (std::is_invocable_v<Kernel&, uint64_t>) kernel(uint64_t(k));
                else kernel();
                const uint64_t end = RtClock::now_ns();
                work_[k] = end - start;
                jitter_[k] = start > due ? start - due : due - start;
                s.deadline_misses += end > due + cfg_.period_ns;
            }
        }
        s.total_frames = num_frames;
        s.work_ns = percentiles(work_.data(), num_frames);
        s.period_jitter_ns = percentiles(jitter_.data(), num_frames);
        return s;
    }

    // Sorts v[0 .. n) in place.
    static RtPercentiles percentiles(uint64_t* v, size_t n) noexcept {
        RtPercentiles p;
        if (n == 0) return p;
        std::sort(v, v + n);
        const auto at = [&](uint64_t per_mille) { return v[(uint64_t(n) * per_mille + 999) / 1000 - 1]; };
        p.min = v[0];
        p.p50 = at(500);
        p.p99 = at(990);
        p.p99_9 = at(999);
        p.max = v[n - 1];
        return p;
    }

private:
    RtPacerConfig cfg_;
    std::vector<uint64_t> work_, jitter_;

    void reserve(size_t n) {
        if (n <= work_.size()) return;
        work_.assign(n, 0);
        jitter_.assign(n, 0);
        RtClock::prefault_and_lock(work_.data(), n * sizeof(uint64_t));
        RtClock::prefault_and_lock(jitter_.data(), n * sizeof(uint64_t));
    }

    class Priority {
    public:
        explicit Priority(bool on) noexcept {
            if (!on) return;
#if defined(_WIN32)
            old_ = GetThreadPriority(GetCurrentThread());
            set_ = old_ != THREAD_PRIORITY_ERROR_RETURN && old_ < THREAD_PRIORITY_HIGHEST &&
                   SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
            if (pthread_getschedparam(pthread_self(), &policy_, &param_) != 0 || policy_ != SCHED_OTHER) return;
            sched_param fifo{};
            fifo.sched_priority = sched_get_priority_min(SCHED_FIFO);
            set_ = pthread_setschedparam(pthread_self(), SCHED_FIFO, &fifo) == 0;  // needs CAP_SYS_NICE or an rtprio limit
#endif
        }
        Priority(const Priority&) = delete;
        Priority& operator=(const Priority&) = delete;
        ~Priority() {
            if (!set_) return;
#if defined(_WIN32)
            SetThreadPriority(GetCurrentThread(), old_);
#else
            pthread_setschedparam(pthread_self(), policy_, &param_);
#endif
        }

    private:
        bool set_ = false;
#if defined(_WIN32)
        int old_ = 0;
#else
        int policy_ = 0;
        sched_param param_{};
#endif
    };
};

}  // namespace jot

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
