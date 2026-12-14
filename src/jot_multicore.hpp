// jot_multicore.hpp -- Phase 2: multi-core P-core spatial topology (namespace jot)
//
//   CacheLineChannel<T, Cap>  lock-free SPSC ring: head_ / tail_ on private 64 B lines, one 64 B
//                             line per slot (zero false sharing), acquire / release ordering.
//   OwnershipSpan / verify_no_race_partition
//                             static non-contention proof of a multi-core partition: every worker's
//                             mutable byte span is non-empty, the spans are strictly sorted and
//                             disjoint, and no two workers ever write the same 64 B cache line.
//   SoftRampConfig            dI/dt soft ramp: workers are activated in geometric waves
//                             (1 -> 2 -> 4 -> 8 cores) spaced by step_us (serialized RDTSCP delay).
//   PcoreTopologyPool         every distinct PHYSICAL core of the highest EfficiencyClass (one logical
//                             thread per core: no SMT siblings), persistent pinned workers fed through
//                             per-worker CacheLineChannel inboxes (spin, then sleep on an auto-reset
//                             event; zero mutexes), the calling thread acting as worker 0 (pinned to
//                             its own P-core for the duration of a dispatch), a private GemmWorkspace
//                             per worker.
//   ffi_call_gemm_f32_mt      verified gemm_f32 over <= threads P-cores: full FFI ingress gate once,
//                             M partitioned into 6-row strips whose C byte spans never share a
//                             64 B line (proof.no_race), each strip through ffi_call_gemm_f32 with
//                             the worker's private workspace.
//   ffi_call_spmv_csr_f32_mt  verified @wave spmv_csr_f32 over <= threads P-cores: sealed-CSR FFI gate
//                             once, rows partitioned on 64 B lines of Y (multiples of 16 rows for a
//                             64 B-aligned Y), each worker runs the verified kernel on its row slice
//                             (row_ptr + r_lo holds absolute col_idx / val indices: no kernel change).
//
// Zero external dependencies: Win32 (or, on Linux, POSIX threads / sysfs topology) + the C++ standard
// library only. On Linux the physical cores come from /sys/devices/system/cpu/cpu*/topology (one logical
// CPU per (package, core_id): SMT siblings stay idle, e.g. 4 workers on a 4-core / 8-thread Xeon), workers
// are pinned with pthread_setaffinity_np and sleep on a std::atomic wait / notify auto-reset flag.
#pragma once

#include "jot_runtime_win64.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// alignas(64) members pad their enclosing objects by design (one cache line each): C4324 is the
// intended layout here, not an accident.
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

namespace jot {

// =====================================================================================
// CacheLineChannel -- lock-free single-producer / single-consumer ring
// =====================================================================================
template <class T, size_t Capacity>
class CacheLineChannel {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two >= 2");
    static_assert(std::is_nothrow_copy_assignable_v<T> && std::is_nothrow_default_constructible_v<T>);

public:
    CacheLineChannel() = default;
    CacheLineChannel(const CacheLineChannel&) = delete;
    CacheLineChannel& operator=(const CacheLineChannel&) = delete;

    // Producer side only.
    bool try_push(const T& v) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t h = head_.load(std::memory_order_acquire);  // slot reuse: the consumer is done with it
        if (t - h >= Capacity) return false;
        slots_[t & (Capacity - 1)].value = v;
        tail_.store(t + 1, std::memory_order_release);  // publishes the slot contents
        return true;
    }
    // Consumer side only.
    bool try_pop(T& out) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);  // sees the producer's slot write
        if (h == t) return false;
        out = slots_[h & (Capacity - 1)].value;
        head_.store(h + 1, std::memory_order_release);  // returns the slot to the producer
        return true;
    }
    size_t size_approx() const noexcept {
        return size_t(tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire));
    }
    static constexpr size_t capacity() noexcept { return Capacity; }

private:
    struct alignas(64) Slot {
        T value{};
    };
    alignas(64) std::atomic<uint64_t> head_{0};  // consumer-owned line
    alignas(64) std::atomic<uint64_t> tail_{0};  // producer-owned line
    Slot slots_[Capacity];
};

// =====================================================================================
// Static non-contention partition proof (proof.no_race)
// =====================================================================================
struct OwnershipSpan {
    size_t worker_id = 0;
    size_t item_lo = 0, item_hi = 0;      // work items [item_lo, item_hi)
    uintptr_t byte_lo = 0, byte_hi = 0;   // mutable output bytes [byte_lo, byte_hi)
};

struct NoRaceProof {
    bool disjoint_bytes = false;    // every span non-empty, strictly sorted, pairwise disjoint
    bool cache_line_clean = false;  // additionally: no 64 B line is written by two workers
    size_t active_workers = 0;
    std::vector<OwnershipSpan> spans;
    std::string why;                // first violated obligation (empty when both hold)
};

inline constexpr uintptr_t kCacheLine = 64;

// Independent checker: re-derives both properties from the spans alone.
inline NoRaceProof verify_no_race_partition(std::span<const OwnershipSpan> spans) {
    NoRaceProof p;
    p.spans.assign(spans.begin(), spans.end());
    p.active_workers = spans.size();
    bool disjoint = true, clean = true;
    for (size_t w = 0; w < spans.size() && disjoint; ++w) {
        const OwnershipSpan& s = spans[w];
        if (!(s.byte_lo < s.byte_hi) || !(s.item_lo < s.item_hi)) {
            disjoint = false;
            p.why = std::format("span {} (worker {}) is empty", w, s.worker_id);
            break;
        }
        for (size_t v = 0; v < w; ++v) {
            if (spans[v].worker_id == s.worker_id) {
                disjoint = false;
                p.why = std::format("worker {} owns two spans", s.worker_id);
            }
        }
        if (w == 0) continue;
        const OwnershipSpan& prev = spans[w - 1];
        if (!(prev.byte_hi <= s.byte_lo) || !(prev.item_hi <= s.item_lo)) {
            disjoint = false;
            p.why = std::format("spans {} and {} overlap or are unsorted ([{:#x}, {:#x}) vs [{:#x}, {:#x}))", w - 1, w, prev.byte_lo, prev.byte_hi,
                                s.byte_lo, s.byte_hi);
            break;
        }
        if (!((prev.byte_hi - 1) / kCacheLine < s.byte_lo / kCacheLine)) {
            clean = false;
            if (p.why.empty()) {
                p.why = std::format("workers {} and {} share cache line {:#x} (last byte {:#x}, first byte {:#x})", prev.worker_id, s.worker_id,
                                    (s.byte_lo / kCacheLine) * kCacheLine, prev.byte_hi - 1, s.byte_lo);
            }
        }
    }
    p.disjoint_bytes = disjoint;
    p.cache_line_clean = disjoint && clean;
    return p;
}

// Row partition planner. Rows [0, rows) are split into <= threads strips whose interior boundaries
// are multiples of `granule` accepted by `ok(boundary)`, as close as possible to an even split; the
// active worker count is clamped to the number of admissible boundaries + 1. byte_lo(r) is the first
// output byte of row r, byte_end(r) one past the last output byte of row r - 1 (the end of a strip
// ending at r).
template <class ByteLo, class ByteEnd, class Ok>
inline std::vector<OwnershipSpan> plan_row_partition(size_t rows, size_t granule, size_t threads, ByteLo byte_lo, ByteEnd byte_end, Ok ok) {
    std::vector<OwnershipSpan> spans;
    if (rows == 0 || threads == 0 || granule == 0) return spans;
    std::vector<size_t> cands;
    for (size_t b = granule; b < rows; b += granule) {
        if (ok(b)) cands.push_back(b);
    }
    const size_t T = std::min(threads, cands.size() + 1);
    std::vector<size_t> cut{0};
    size_t next_idx = 0;
    for (size_t w = 1; w < T; ++w) {
        const size_t ideal = size_t((unsigned long long)rows * w / T);
        // Admissible indices for cut w: after the previous cut, leaving one candidate per later cut.
        const size_t lo_idx = next_idx, hi_idx = cands.size() - (T - w);
        const auto first = cands.begin() + ptrdiff_t(lo_idx), last = cands.begin() + ptrdiff_t(hi_idx) + 1;
        size_t best = std::min(size_t(std::lower_bound(first, last, ideal) - cands.begin()), hi_idx);  // first >= ideal (clamped)
        if (best > lo_idx && (cands[best] < ideal || ideal - cands[best - 1] <= cands[best] - ideal)) {
            if (!(cands[best] < ideal)) --best;  // the candidate just below ideal is at least as close
        }
        cut.push_back(cands[best]);
        next_idx = best + 1;
    }
    cut.push_back(rows);
    for (size_t w = 0; w + 1 < cut.size(); ++w) {
        spans.push_back(OwnershipSpan{w, cut[w], cut[w + 1], uintptr_t(byte_lo(cut[w])), uintptr_t(byte_end(cut[w + 1]))});
    }
    return spans;
}

// =====================================================================================
// dI/dt soft ramp & telemetry
// =====================================================================================
struct SoftRampConfig {
    bool enabled = true;
    double step_us = 4.0;
    uint32_t initial_cores = 1;
};

struct WorkerTrace {
    size_t worker_id = 0;
    int logical_cpu = -1;
    double start_offset_us = 0;  // job start relative to the dispatch start
    double exec_us = 0;
    bool migrated = false;       // logical processor changed during the job
};

struct MultiCoreTelemetry {
    size_t requested_cores = 0;
    size_t active_cores = 0;
    bool no_race_verified = false;
    bool cache_line_disjoint = false;
    bool ramp_enabled = false;
    double ramp_span_us = 0;     // first to last worker activation
    double wall_us = 0;          // dispatch start to last completion
    size_t migrated_count = 0;
    std::vector<WorkerTrace> workers;
};

// =====================================================================================
// PcoreTopologyPool
// =====================================================================================
struct PhysicalCore {
    int logical_cpu = -1;        // the one logical thread used on this core (lowest of its SMT set)
    uint8_t efficiency_class = 0;
    bool smt = false;            // the core has SMT siblings (left idle)
};

// Every distinct physical core of the highest EfficiencyClass in processor group 0, intersected with
// the process affinity mask, ordered from the highest logical processor down (CPU 0 last).
#ifndef _WIN32
inline std::expected<std::vector<PhysicalCore>, std::string> enumerate_physical_pcores() {
    const std::vector<plat::CpuCore> cores = plat::enumerate_cpu_cores(true);
    uint8_t max_eff = 0;
    for (const plat::CpuCore& c : cores) max_eff = std::max(max_eff, c.efficiency_class);
    std::vector<PhysicalCore> out;
    for (const plat::CpuCore& c : cores) {
        if (c.efficiency_class == max_eff) out.push_back(PhysicalCore{c.cpus.front(), c.efficiency_class, c.threads > 1});
    }
    if (out.empty()) return std::unexpected(std::string("no usable physical cores in the process affinity mask"));
    std::sort(out.begin(), out.end(), [](const PhysicalCore& a, const PhysicalCore& b) { return a.logical_cpu > b.logical_cpu; });
    return out;
}
#else
inline std::expected<std::vector<PhysicalCore>, std::string> enumerate_physical_pcores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return std::unexpected(win32_error("GetLogicalProcessorInformationEx(size)"));
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len)) {
        return std::unexpected(win32_error("GetLogicalProcessorInformationEx"));
    }
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) return std::unexpected(win32_error("GetProcessAffinityMask"));
    std::vector<PhysicalCore> all;
    uint8_t max_eff = 0;
    for (DWORD off = 0; off < len;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Size == 0) break;
        off += info->Size;
        if (info->Relationship != RelationProcessorCore) continue;
        const PROCESSOR_RELATIONSHIP& pr = info->Processor;
        if (pr.GroupCount < 1 || pr.GroupMask[0].Group != 0) continue;  // single-group host
        const KAFFINITY m = pr.GroupMask[0].Mask & KAFFINITY(proc_mask);
        if (m == 0) continue;
        unsigned long idx = 0;
        _BitScanForward64(&idx, uint64_t(m));
        all.push_back(PhysicalCore{int(idx), pr.EfficiencyClass, (pr.Flags & LTP_PC_SMT) != 0});
        max_eff = std::max<uint8_t>(max_eff, pr.EfficiencyClass);
    }
    std::vector<PhysicalCore> out;
    for (const PhysicalCore& c : all) {
        if (c.efficiency_class == max_eff) out.push_back(c);
    }
    if (out.empty()) return std::unexpected(std::string("no usable physical cores in processor group 0"));
    std::sort(out.begin(), out.end(), [](const PhysicalCore& a, const PhysicalCore& b) { return a.logical_cpu > b.logical_cpu; });
    return out;
}
#endif

// Auto-reset wake-up event of one sleeping worker: a set() that races ahead of wait() is remembered,
// so no wake-up is ever lost (Win32 auto-reset event; std::atomic wait / notify elsewhere).
class WakeEvent {
public:
    WakeEvent() = default;
    WakeEvent(const WakeEvent&) = delete;
    WakeEvent& operator=(const WakeEvent&) = delete;
    ~WakeEvent() { close(); }
#ifdef _WIN32
    std::expected<void, std::string> create() {
        h_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!h_) return std::unexpected(win32_error("CreateEventW"));
        return {};
    }
    bool valid() const noexcept { return h_ != nullptr; }
    void set() noexcept { SetEvent(h_); }
    void wait() noexcept { WaitForSingleObject(h_, INFINITE); }
    void close() noexcept {
        if (h_) CloseHandle(h_);
        h_ = nullptr;
    }

private:
    HANDLE h_ = nullptr;
#else
    std::expected<void, std::string> create() {
        valid_ = true;
        return {};
    }
    bool valid() const noexcept { return valid_; }
    void set() noexcept {
        signaled_.store(1, std::memory_order_seq_cst);
        signaled_.notify_one();
    }
    void wait() noexcept {
        while (signaled_.exchange(0, std::memory_order_seq_cst) == 0) signaled_.wait(0, std::memory_order_seq_cst);
    }
    void close() noexcept { valid_ = false; }

private:
    std::atomic<uint32_t> signaled_{0};
    bool valid_ = false;
#endif
};

// Logical CPU the calling thread runs on right now.
inline int current_cpu() noexcept {
#ifdef _WIN32
    return int(GetCurrentProcessorNumber());
#else
    return sched_getcpu();
#endif
}

namespace pool_detail {
// One dispatched slot (a namespace-scope type, so it is complete -- default member initializers
// included -- where CacheLineChannel<Job, N> checks its nothrow requirements).
using Trampoline = void (*)(void*, size_t);
struct Job {
    Trampoline fn = nullptr;
    void* user = nullptr;
    size_t slot = 0;
    uint64_t t0 = 0;                          // dispatch start (TSC)
    std::atomic<size_t>* remaining = nullptr;
    WorkerTrace* trace = nullptr;
    uint8_t* failed = nullptr;
};
}  // namespace pool_detail

class PcoreTopologyPool {
public:
    struct Options {
        size_t max_workers = 0;   // 0: every physical P-core
        double spin_us = 250.0;   // idle spin window before a worker sleeps (keeps back-to-back dispatch < 2 us)
    };

    PcoreTopologyPool(const PcoreTopologyPool&) = delete;
    PcoreTopologyPool& operator=(const PcoreTopologyPool&) = delete;
    ~PcoreTopologyPool() { shutdown(); }

    static std::expected<std::unique_ptr<PcoreTopologyPool>, std::string> create(Options opt) {
        auto cores = enumerate_physical_pcores();
        if (!cores) return std::unexpected(cores.error());
        std::unique_ptr<PcoreTopologyPool> p(new PcoreTopologyPool());
        p->tsc_ghz_ = CycleTimer::measure_tsc_ghz(10);
        if (!(p->tsc_ghz_ > 0.1)) return std::unexpected(std::string("TSC calibration failed"));
        p->spin_ticks_ = uint64_t(std::max(0.0, opt.spin_us) * 1e3 * p->tsc_ghz_);
        p->hybrid_ = false;
        for (const PhysicalCore& c : *cores) p->hybrid_ = p->hybrid_ || c.efficiency_class > 0;
        const size_t n = opt.max_workers == 0 ? cores->size() : std::min(opt.max_workers, cores->size());
        p->cores_.assign(cores->begin(), cores->begin() + ptrdiff_t(n));
        for (size_t w = 0; w < n; ++w) {
            auto ws = std::make_unique<WorkerState>();
            ws->id = w;
            ws->cpu = p->cores_[w].logical_cpu;
            p->workers_.push_back(std::move(ws));
        }
        // Worker 0 is the calling thread of every dispatch; workers 1.. are persistent pinned threads.
        for (size_t w = 1; w < n; ++w) {
            WorkerState& ws = *p->workers_[w];
            if (auto ev = ws.wake.create(); !ev) return std::unexpected(ev.error());
            ws.th = std::thread([pool = p.get(), &ws] { pool->worker_main(ws); });
        }
        while (p->ready_.load(std::memory_order_acquire) + 1 < n) _mm_pause();
        for (size_t w = 1; w < n; ++w) {
            if (!p->workers_[w]->pinned_ok) {
                return std::unexpected(std::format("worker {} could not be pinned to logical processor {}", w, p->workers_[w]->cpu));
            }
        }
        return p;
    }
    static std::expected<std::unique_ptr<PcoreTopologyPool>, std::string> create(size_t max_workers = 0) {
        Options o;
        o.max_workers = max_workers;
        return create(o);
    }

    size_t size() const noexcept { return workers_.size(); }
    const std::vector<PhysicalCore>& cores() const noexcept { return cores_; }
    bool hybrid() const noexcept { return hybrid_; }
    double tsc_ghz() const noexcept { return tsc_ghz_; }
    // The per-worker GEMM workspaces are mutable pool state (grown by GemmWorkspace::reserve inside a
    // dispatch). Read them -- including their addresses / capacities for ingress overlap checks -- only
    // while holding the dispatch lock (lock_dispatch()).
    GemmWorkspace& workspace(size_t w) { return workers_.at(w)->ws; }

    // One dispatch at a time per pool (workers' inboxes are single-producer). The lock also guards the
    // per-worker workspaces: a caller that must inspect them before dispatching takes the lock first and
    // keeps it across dispatch_wave_locked().
    using DispatchLock = std::unique_lock<std::mutex>;
    [[nodiscard]] DispatchLock lock_dispatch() { return DispatchLock(dispatch_mu_); }

    // Runs fn(slot) for slot in [0, active_workers) with slot s on physical core s (slot 0 on the calling
    // thread, pinned to core 0 for the duration). With ramp.enabled, cores are activated in geometric
    // waves initial_cores * 2^k spaced by step_us; the calling thread's own slot is activated last.
    // Blocks until every slot completed. fn must be callable concurrently from distinct threads.
    template <class F>
    std::expected<void, std::string> dispatch_wave(size_t active_workers, const SoftRampConfig& ramp, F&& fn, MultiCoreTelemetry* tel = nullptr) {
        const DispatchLock held = lock_dispatch();
        return dispatch_wave_locked(held, active_workers, ramp, std::forward<F>(fn), tel);
    }

    // dispatch_wave() for a caller that already holds this pool's dispatch lock.
    template <class F>
    std::expected<void, std::string> dispatch_wave_locked(const DispatchLock& held, size_t active_workers, const SoftRampConfig& ramp, F&& fn,
                                                          MultiCoreTelemetry* tel = nullptr) {
        if (!held.owns_lock() || held.mutex() != &dispatch_mu_) {
            return std::unexpected(std::string("multicore: dispatch_wave_locked requires this pool's dispatch lock"));
        }
        using Fn = std::remove_reference_t<F>;
        return dispatch_raw(active_workers, ramp, [](void* user, size_t slot) { (*static_cast<Fn*>(user))(slot); },
                            const_cast<void*>(static_cast<const void*>(std::addressof(fn))), tel);
    }

private:
    using Trampoline = pool_detail::Trampoline;
    using Job = pool_detail::Job;
    struct alignas(64) WorkerState {
        CacheLineChannel<Job, 16> inbox;
        alignas(64) std::atomic<bool> sleeping{false};
        std::atomic<bool> stop{false};
        WakeEvent wake;
        std::thread th;
        size_t id = 0;
        int cpu = -1;
        bool pinned_ok = false;
        GemmWorkspace ws;
    };

    PcoreTopologyPool() = default;

    double us(uint64_t ticks) const noexcept { return double(ticks) / (tsc_ghz_ * 1e3); }

    static void run_job(const Job& j, double ghz) noexcept {
        const uint64_t s = __rdtsc();
        const int cpu0 = current_cpu();
        try {
            j.fn(j.user, j.slot);
        } catch (...) {
            *j.failed = 1;
        }
        const int cpu1 = current_cpu();
        const uint64_t e = __rdtsc();
        j.trace->logical_cpu = int(cpu0);
        j.trace->migrated = cpu0 != cpu1;
        j.trace->start_offset_us = double(s - j.t0) / (ghz * 1e3);
        j.trace->exec_us = double(e - s) / (ghz * 1e3);
        j.remaining->fetch_sub(1, std::memory_order_acq_rel);  // publishes the trace and every output byte
    }

    void worker_main(WorkerState& w) {
#ifdef _WIN32
        const DWORD_PTR mask = DWORD_PTR(1) << w.cpu;
        if (SetThreadAffinityMask(GetCurrentThread(), mask) != 0) {
            SwitchToThread();
            w.pinned_ok = GetCurrentProcessorNumber() == DWORD(w.cpu);
        }
#else
        w.pinned_ok = plat::pin_current_thread(w.cpu, nullptr);
#endif
        ready_.fetch_add(1, std::memory_order_release);
        uint64_t last = __rdtsc();
        Job j;
        for (;;) {
            if (w.inbox.try_pop(j)) {
                run_job(j, tsc_ghz_);
                last = __rdtsc();
                continue;
            }
            if (w.stop.load(std::memory_order_acquire)) return;
            if (__rdtsc() - last < spin_ticks_) {
                _mm_pause();
                continue;
            }
            // Sleep: announce, then re-check (Dekker with the producer's push; the auto-reset event
            // remembers a SetEvent that races ahead of the wait, so no wake-up is ever lost).
            w.sleeping.store(true, std::memory_order_seq_cst);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (w.inbox.size_approx() == 0 && !w.stop.load(std::memory_order_seq_cst)) w.wake.wait();
            w.sleeping.store(false, std::memory_order_relaxed);
            last = __rdtsc();
        }
    }

    void push(WorkerState& w, const Job& j) {
        while (!w.inbox.try_push(j)) _mm_pause();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (w.sleeping.load(std::memory_order_seq_cst)) w.wake.set();
    }

    // Precondition: dispatch_mu_ is held by the caller (dispatch_wave / dispatch_wave_locked).
    std::expected<void, std::string> dispatch_raw(size_t active, const SoftRampConfig& ramp, Trampoline fn, void* user, MultiCoreTelemetry* tel) {
        if (tel) tel->requested_cores = active;
        if (active == 0) return std::unexpected(std::string("multicore: active_workers must be >= 1"));
        if (active > workers_.size()) return std::unexpected(std::format("multicore: {} workers requested, pool has {}", active, workers_.size()));
        if (ramp.enabled && (!(ramp.step_us >= 0.0) || ramp.step_us > 10000.0 || ramp.initial_cores == 0)) {
            return std::unexpected(std::string("multicore: soft ramp needs 0 <= step_us <= 10000 and initial_cores >= 1"));
        }
        // Pin the calling thread (worker 0) to physical core 0 for this dispatch.
#ifdef _WIN32
        const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << workers_[0]->cpu);
        if (prev == 0) return std::unexpected(win32_error("SetThreadAffinityMask(worker 0)"));
        struct Restore {
            DWORD_PTR m;
            ~Restore() { SetThreadAffinityMask(GetCurrentThread(), m); }
        } restore{prev};
#else
        cpu_set_t prev;
        CPU_ZERO(&prev);
        if (pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) != 0) {
            return std::unexpected(std::string("pthread_getaffinity_np(worker 0) failed"));
        }
        struct Restore {
            cpu_set_t m;
            ~Restore() { plat::restore_thread_affinity(m); }
        } restore{prev};
        if (!plat::pin_current_thread(workers_[0]->cpu, nullptr)) {
            return std::unexpected(std::format("pthread_setaffinity_np(worker 0 -> cpu {}) failed", workers_[0]->cpu));
        }
#endif

        std::vector<WorkerTrace> traces(active);
        std::vector<uint8_t> failed(active, 0);
        alignas(64) std::atomic<size_t> remaining{active};
        const uint64_t t0 = __rdtsc();
        const uint64_t step = ramp.enabled ? uint64_t(ramp.step_us * 1e3 * tsc_ghz_) : 0;
        // Activation order: background slots 1..active-1, then the caller's own slot 0.
        size_t activated = 0, wave = 0;
        uint64_t first_launch = 0, last_launch = 0;
        bool own_slot = false;
        while (activated < active) {
            size_t target = active;
            if (ramp.enabled) {
                const uint64_t cores = uint64_t(ramp.initial_cores) << std::min<size_t>(wave, 40);
                target = size_t(std::min<uint64_t>(active, cores));
            }
            if (wave > 0 && ramp.enabled) {
                const uint64_t due = t0 + step * wave;
                unsigned aux = 0;
                while (__rdtscp(&aux) < due) _mm_pause();
            }
            const uint64_t now = __rdtsc();
            if (activated == 0) first_launch = now;
            last_launch = now;
            for (; activated < target; ++activated) {
                const size_t slot = activated + 1 < active ? activated + 1 : 0;
                traces[slot].worker_id = slot;
                Job j{fn, user, slot, t0, &remaining, &traces[slot], &failed[slot]};
                if (slot == 0) own_slot = true;
                else push(*workers_[slot], j);
            }
            ++wave;
        }
        if (own_slot) run_job(Job{fn, user, 0, t0, &remaining, &traces[0], &failed[0]}, tsc_ghz_);
        uint64_t spins = 0;
        while (remaining.load(std::memory_order_acquire) != 0) {
            _mm_pause();
            if ((++spins & 0xFFFFF) == 0) std::this_thread::yield();
        }
        const uint64_t t1 = __rdtsc();
        if (tel) {
            tel->active_cores = active;
            tel->ramp_enabled = ramp.enabled;
            tel->ramp_span_us = us(last_launch - first_launch);
            tel->wall_us = us(t1 - t0);
            tel->migrated_count = 0;
            for (const WorkerTrace& t : traces) tel->migrated_count += t.migrated;
            tel->workers = traces;
        }
        for (size_t s = 0; s < active; ++s) {
            if (failed[s]) return std::unexpected(std::format("multicore: slot {} threw an exception", s));
        }
        return {};
    }

    void shutdown() noexcept {
        for (size_t w = 1; w < workers_.size(); ++w) {
            WorkerState& ws = *workers_[w];
            ws.stop.store(true, std::memory_order_seq_cst);
            if (ws.wake.valid()) ws.wake.set();
        }
        for (size_t w = 1; w < workers_.size(); ++w) {
            WorkerState& ws = *workers_[w];
            if (ws.th.joinable()) ws.th.join();
            ws.wake.close();
        }
    }

    std::vector<PhysicalCore> cores_;
    std::vector<std::unique_ptr<WorkerState>> workers_;
    alignas(64) std::atomic<size_t> ready_{0};
    std::mutex dispatch_mu_;  // one dispatch at a time; guards every worker's GemmWorkspace
    double tsc_ghz_ = 1.0;
    uint64_t spin_ticks_ = 0;
    bool hybrid_ = false;
};

// =====================================================================================
// Verified multi-core dispatchers
// =====================================================================================
namespace mt_detail {

inline std::string no_race_error(const NoRaceProof& p) {
    return std::format("multicore: proof.no_race failed (disjoint_bytes={}, cache_line_clean={}): {}", p.disjoint_bytes, p.cache_line_clean, p.why);
}

// Every row in [0, rows) is owned by exactly one span.
inline bool covers(std::span<const OwnershipSpan> spans, size_t rows) {
    size_t at = 0;
    for (const OwnershipSpan& s : spans) {
        if (s.item_lo != at) return false;
        at = s.item_hi;
    }
    return at == rows;
}

}  // namespace mt_detail

// The 6-row strip partition of C for ffi_call_gemm_f32_mt (exposed for audit / tests).
inline std::vector<OwnershipSpan> plan_gemm_partition(size_t M, size_t N, const float* C, size_t ldc, size_t threads) {
    const uintptr_t c = reinterpret_cast<uintptr_t>(C);
    auto lo = [&](size_t r) { return c + uintptr_t(4) * r * ldc; };
    auto end = [&](size_t r) { return c + uintptr_t(4) * ((r - 1) * ldc + N); };
    auto ok = [&](size_t b) { return (end(b) - 1) / kCacheLine < lo(b) / kCacheLine; };
    return plan_row_partition(M, 6, threads, lo, end, ok);
}

// C[M x N] = alpha * A * B + beta * C over <= threads physical P-cores (row-major, see ffi_call_gemm_f32).
inline std::expected<void, std::string> ffi_call_gemm_f32_mt(PcoreTopologyPool& pool, const ExecutableUnit& unit, size_t M, size_t N, size_t K,
                                                             float alpha, const float* A, size_t lda, const float* B, size_t ldb, float beta,
                                                             float* C, size_t ldc, size_t mc, size_t kc, size_t nc, size_t threads,
                                                             SoftRampConfig ramp = {}, MultiCoreTelemetry* telemetry = nullptr) {
    using namespace ffi_detail;
    if (telemetry) {
        *telemetry = MultiCoreTelemetry{};
        telemetry->requested_cores = threads;
    }
    // ---- FFI ingress gate, once, on the calling thread ----------------------------------------
    if (!unit.loaded() || unit.abi() != abi::KernelAbi::GemmMicro6x16F32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified gemm_micro_6x16_f32 unit"));
    }
    if (threads == 0) return std::unexpected(std::string("ffi.ingress_gate: threads must be >= 1"));
    if (mc < 6 || mc % 6 != 0 || mc > 6 * 1024 || nc < 16 || nc % 16 != 0 || nc > 16 * 1024 || kc < 1 || kc > 16384) {
        return std::unexpected(std::string("ffi.ingress_gate: blocking needs mc = 6*i, nc = 16*j (i, j <= 1024), 1 <= kc <= 16384"));
    }
    if (M == 0 || N == 0) {
        if (telemetry) telemetry->no_race_verified = telemetry->cache_line_disjoint = true;
        return {};
    }
    if (!gemm_scalars_ok(alpha, beta)) {
        return std::unexpected(std::string("ffi.ingress_gate: alpha / beta must be finite, alpha 0 or within [2^-60, 2^60]"));
    }
    if (!mxcsr_ftz_daz_off()) return std::unexpected(std::string("ffi.ingress_gate: MXCSR FTZ/DAZ set (fp.mode ftz_daz=off)"));
    if (!C) return std::unexpected(std::string("ffi.ingress_gate: C is NULL"));
    if (ldc < N) return std::unexpected(std::string("ffi.ingress_gate: ldc < N"));
    const auto c_bytes = matrix_bytes(M, N, ldc);
    if (!c_bytes || !range_ok(C, *c_bytes)) return std::unexpected(std::string("ffi.ingress_gate: C extent overflows / wraps"));
    if (K > 0) {
        if (!A || !B) return std::unexpected(std::string("ffi.ingress_gate: A / B is NULL"));
        if (lda < K) return std::unexpected(std::string("ffi.ingress_gate: lda < K"));
        if (ldb < N) return std::unexpected(std::string("ffi.ingress_gate: ldb < N"));
        if (K > UINT64_MAX / 64) return std::unexpected(std::string("ffi.ingress_gate: K > u64_max / 64"));
        const auto a_bytes = matrix_bytes(M, K, lda), b_bytes = matrix_bytes(K, N, ldb);
        if (!a_bytes || !range_ok(A, *a_bytes)) return std::unexpected(std::string("ffi.ingress_gate: A extent overflows / wraps"));
        if (!b_bytes || !range_ok(B, *b_bytes)) return std::unexpected(std::string("ffi.ingress_gate: B extent overflows / wraps"));
        if (!disjoint_bytes(C, *c_bytes, A, *a_bytes) || !disjoint_bytes(C, *c_bytes, B, *b_bytes)) {
            return std::unexpected(std::string("ffi.ingress_gate: C overlaps A or B (region.disjoint)"));
        }
    }
    // The worker workspaces are mutable pool state: take the dispatch lock BEFORE reading them and hold it
    // across the whole dispatch, so no concurrent dispatch can grow / move a workspace between the overlap
    // check and the kernels that pack into it.
    const PcoreTopologyPool::DispatchLock held = pool.lock_dispatch();
    if (K > 0) {
        const uint64_t a_bytes = *matrix_bytes(M, K, lda), b_bytes = *matrix_bytes(K, N, ldb);
        for (size_t w = 0; w < pool.size(); ++w) {
            const GemmWorkspace& ws = pool.workspace(w);
            const uint64_t wa = uint64_t(ws.a_capacity()) * sizeof(float), wb = uint64_t(ws.b_capacity()) * sizeof(float);
            const bool a_ok = !ws.a() || (disjoint_bytes(ws.a(), wa, A, a_bytes) && disjoint_bytes(ws.a(), wa, B, b_bytes) &&
                                          disjoint_bytes(ws.a(), wa, C, *c_bytes));
            const bool b_ok = !ws.b() || (disjoint_bytes(ws.b(), wb, A, a_bytes) && disjoint_bytes(ws.b(), wb, B, b_bytes) &&
                                          disjoint_bytes(ws.b(), wb, C, *c_bytes));
            if (!a_ok || !b_ok) return std::unexpected(std::string("ffi.ingress_gate: A, B or C overlaps a worker GemmWorkspace"));
        }
    }
    _mm_lfence();

    // ---- proof.no_race: 6-row strips on disjoint 64 B lines of C ---------------------------------
    const std::vector<OwnershipSpan> spans = plan_gemm_partition(M, N, C, ldc, std::min(threads, pool.size()));
    const NoRaceProof proof = verify_no_race_partition(spans);
    if (telemetry) {
        telemetry->no_race_verified = proof.disjoint_bytes;
        telemetry->cache_line_disjoint = proof.cache_line_clean;
    }
    if (!proof.disjoint_bytes || !proof.cache_line_clean) return std::unexpected(mt_detail::no_race_error(proof));
    if (!mt_detail::covers(spans, M)) return std::unexpected(std::string("multicore: partition does not cover every row of C exactly once"));

    std::vector<std::string> errs(spans.size());
    auto job = [&](size_t slot) {
        // Persistent workers may carry a stale FTZ/DAZ MXCSR from an earlier job: run the kernel under the
        // caller-verified fp.mode(ftz_daz=off) and restore the worker's MXCSR afterwards.
        const ScopedFtzDazOff fp_mode;
        const OwnershipSpan& s = spans[slot];
        const size_t rows = s.item_hi - s.item_lo;
        auto r = ffi_call_gemm_f32(unit, rows, N, K, alpha, A ? A + s.item_lo * lda : nullptr, lda, B, ldb, beta, C + s.item_lo * ldc, ldc, mc,
                                   kc, nc, &pool.workspace(slot));
        if (!r) errs[slot] = r.error();
    };
    const auto d = pool.dispatch_wave_locked(held, spans.size(), ramp, job, telemetry);
    if (telemetry) telemetry->requested_cores = threads;
    if (!d) return d;
    for (size_t s = 0; s < errs.size(); ++s) {
        if (!errs[s].empty()) return std::unexpected(std::format("worker {}: {}", s, errs[s]));
    }
    return {};
}

// Row partition of Y for ffi_call_spmv_csr_f32_mt: interior boundaries start a 64 B line of Y and keep
// Y + r_lo aligned to the unit's proof.align (multiples of 16 rows for a 64 B-aligned Y).
inline std::vector<OwnershipSpan> plan_spmv_partition(size_t nrows, const float* Y, uint32_t required_align, size_t threads) {
    const uintptr_t y = reinterpret_cast<uintptr_t>(Y);
    auto lo = [&](size_t r) { return y + uintptr_t(4) * r; };
    auto ok = [&](size_t b) { return lo(b) % kCacheLine == 0 && (uintptr_t(4) * b) % required_align == 0; };
    return plan_row_partition(nrows, 8, threads, lo, lo, ok);
}

// Y = A * X over <= threads physical P-cores with the verified @wave spmv_csr_f32 unit.
// audit_digest: re-hash the sealed image once (SealedCsrMatrix::intact(), O(NNZ)) before dispatch.
inline std::expected<void, std::string> ffi_call_spmv_csr_f32_mt(PcoreTopologyPool& pool, const ExecutableUnit& unit, const SealedCsrMatrix& csr,
                                                                 const float* X, size_t len_x, float* Y, size_t threads, SoftRampConfig ramp = {},
                                                                 MultiCoreTelemetry* telemetry = nullptr, bool audit_digest = true) {
    if (telemetry) {
        *telemetry = MultiCoreTelemetry{};
        telemetry->requested_cores = threads;
    }
    // ---- FFI ingress gate, once ---------------------------------------------------------------
    if (!unit.loaded() || unit.abi() != abi::KernelAbi::SpmvCsrF32) {
        return std::unexpected(std::string("ffi.ingress_gate: unit is not a verified spmv_csr_f32 unit"));
    }
    if (threads == 0) return std::unexpected(std::string("ffi.ingress_gate: threads must be >= 1"));
    if (!csr.sealed()) return std::unexpected(std::string("ffi.ingress_gate: matrix is not sealed (SealedCsrMatrix::seal)"));
    if (audit_digest && !csr.intact()) return std::unexpected(std::string("ffi.ingress_gate: sealed CSR image digest mismatch"));
    if (!ffi_detail::mxcsr_ftz_daz_off()) return std::unexpected(std::string(ffi_detail::kFtzDazRejected));
    if (len_x != csr.ncols()) {
        return std::unexpected(std::format("ffi.ingress_gate: len(X) = {} != sealed NCols = {} (index<X> domain)", len_x, csr.ncols()));
    }
    const uint64_t nrows = csr.nrows();
    if (auto r = ffi_detail::check_region("X", X, len_x, unit.required_align()); !r) return std::unexpected(r.error());
    if (nrows > 0) {
        if (auto r = ffi_detail::check_region("Y", Y, nrows, unit.required_align()); !r) return std::unexpected(r.error());
    }
    if (!ffi_detail::disjoint_bytes(X, len_x * 4, Y, nrows * 4)) return std::unexpected(std::string("ffi.ingress_gate: region.disjoint(X, Y) violated"));
    if (!ffi_detail::disjoint_bytes(Y, nrows * 4, csr.image(), csr.image_bytes()) ||
        !ffi_detail::disjoint_bytes(X, len_x * 4, csr.image(), csr.image_bytes())) {
        return std::unexpected(std::string("ffi.ingress_gate: X / Y overlap the sealed CSR image"));
    }
    if (nrows == 0) {
        if (telemetry) telemetry->no_race_verified = telemetry->cache_line_disjoint = true;
        return {};
    }
    _mm_lfence();

    // ---- proof.no_race: row slices on disjoint 64 B lines of Y -------------------------------------
    const std::vector<OwnershipSpan> spans = plan_spmv_partition(size_t(nrows), Y, unit.required_align(), std::min(threads, pool.size()));
    const NoRaceProof proof = verify_no_race_partition(spans);
    if (telemetry) {
        telemetry->no_race_verified = proof.disjoint_bytes;
        telemetry->cache_line_disjoint = proof.cache_line_clean;
    }
    if (!proof.disjoint_bytes || !proof.cache_line_clean) return std::unexpected(mt_detail::no_race_error(proof));
    if (!mt_detail::covers(spans, size_t(nrows))) return std::unexpected(std::string("multicore: partition does not cover every row of Y exactly once"));

    // Per-slot KernelCtx (immutable to the kernel): the row slice view of the sealed matrix.
    std::vector<abi::KernelCtx> ctx(spans.size());
    for (size_t s = 0; s < spans.size(); ++s) {
        const size_t r_lo = spans[s].item_lo, rows = spans[s].item_hi - spans[s].item_lo;
        ctx[s] = abi::KernelCtx{&abi::kRodata,
                                {uint64_t(rows), ffi_detail::ptr_bits(csr.row_ptr() + r_lo), ffi_detail::ptr_bits(csr.col_idx()),
                                 ffi_detail::ptr_bits(csr.val()), ffi_detail::ptr_bits(X), ffi_detail::ptr_bits(Y + r_lo)}};
    }
    const SpmvRawFn kernel = unit.entry<SpmvRawFn>();
    auto job = [&](size_t slot) {
        // fp.mode(ftz_daz=off) on every worker, whatever MXCSR a previous job left on the persistent thread.
        const ScopedFtzDazOff fp_mode;
        const OwnershipSpan& s = spans[slot];
        invoke_unit(kernel, uint64_t(s.item_hi - s.item_lo), csr.row_ptr() + s.item_lo, csr.col_idx(), &ctx[slot]);
    };
    const auto d = pool.dispatch_wave(spans.size(), ramp, job, telemetry);
    if (telemetry) telemetry->requested_cores = threads;
    return d;
}

}  // namespace jot

#ifdef _MSC_VER
#pragma warning(pop)
#endif
