// jot_morph.hpp -- Phase 4.9A: jot::MorphEngine, certified live-morphing machine code (docs/PHASE_4_9A_SPEC.md)
//
//   compute_axiom_digest   canonical SHA-256 of what a unit promises: @cap.grant + @axiom (signature, fp.mode, req, ensures)
//   MorphEngine            one pinned axiom digest, one baseline slot, one atomically published active slot. A candidate is
//                          parsed, matched against the pinned digest, checked by verify_ir, compiled, certified (JOT-CERT/6),
//                          hybrid-verified (JOT-HYBRID/8), sealed RW -> RX by ExecutableUnit::load and only then published
//   run_morph_bench        jot morph --bench [--json]
//   run_morph_demo         jot morph --demo [--port <P>] [--duration-sec <N>]: loopback-only dashboard + JSON API
//
// Trust: the engine adds no verifier and skips none. SabotageKind corrupts a candidate on purpose, before the checks that must
// stop it; a sabotaged candidate that passed every check would still not be published (morph.sabotage_undetected).
//
// Foreground path (MorphEngine::invoke): four atomic read-modify-writes, one load and the FFI ingress gate; no lock, no
// allocation, no wait for the worker. A slot pointer loaded just before a swap is protected by `entering_`: the reclaimer frees
// a retired slot only after it has seen entering_ == 0 once since the slot was unpublished (every reader that could have loaded
// the pointer has counted itself in active_readers by then) and active_readers == 0 after that.
#pragma once

#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_morph_ui.hpp"
#include "jot_realtime.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_tcb.hpp"
#include "jot_wave_compiler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // padding due to alignas: the reader counters have cache lines of their own on purpose
#endif

namespace jot {

// =====================================================================================
// 1. The canonical axiom digest
// =====================================================================================
// Independent of the @unit name, @topology, @wave, @silicon, @const tables and @fn bodies: how a unit computes. Everything that
// says WHAT it computes is included: the capability grant, @type layouts, the whole signature, fp.mode, the req clauses (a set:
// sorted), the ensures clauses and every other @axiom statement in order (axiom.grounding).
inline Digest compute_axiom_digest(const UnitIR& ir) {
    Sha256 h;
    const auto put = [&](std::string_view s) {
        h.update_u64(s.size());
        h.update(s);
    };
    const auto put_stmt = [&](auto&& self, const Stmt& s) -> void {
        put(s.head);
        h.update_u64(s.has_block ? s.body.size() + 1 : 0);
        for (const Stmt& b : s.body) self(self, b);
    };
    put("JOT-AXIOM/1");
    put("cap.grant");
    size_t grants = 0;
    for (const Directive& d : ir.directives) {
        if (d.name != "cap.grant") continue;
        put(d.header);
        ++grants;
    }
    h.update_u64(grants);
    for (const Directive& d : ir.directives) {
        if (d.name != "type") continue;
        put("type");
        put(d.header);
        h.update_u64(d.body.size());
        for (const Stmt& s : d.body) put_stmt(put_stmt, s);
    }
    for (const Directive& d : ir.directives) {
        if (d.name != "axiom") continue;
        put("axiom");
        put(d.header);
        std::vector<std::string> req;
        std::vector<const Stmt*> mode, ensures, other;
        for (const Stmt& s : d.body) {
            if (s.head.starts_with("req ") && !s.has_block) req.push_back(s.head);
            else (s.head.starts_with("fp.mode") ? mode : s.head.starts_with("ensures ") ? ensures : other).push_back(&s);
        }
        std::ranges::sort(req);
        put("fp.mode");
        h.update_u64(mode.size());
        for (const Stmt* s : mode) put_stmt(put_stmt, *s);
        put("req");
        h.update_u64(req.size());
        for (const std::string& r : req) put(r);
        put("ensures");
        h.update_u64(ensures.size());
        for (const Stmt* s : ensures) put_stmt(put_stmt, *s);
        put("other");
        h.update_u64(other.size());
        for (const Stmt* s : other) put_stmt(put_stmt, *s);
    }
    return h.finish();
}

// =====================================================================================
// 2. Results, audit events
// =====================================================================================
enum class SabotageKind : uint8_t { None, Syscall, NonvolatileClobber, WcetExceed, AxiomWeaken, CertTamper };
inline constexpr std::array<SabotageKind, 5> kSabotageKinds{SabotageKind::Syscall, SabotageKind::NonvolatileClobber, SabotageKind::WcetExceed,
                                                            SabotageKind::AxiomWeaken, SabotageKind::CertTamper};
inline const char* sabotage_name(SabotageKind k) noexcept {
    switch (k) {
        case SabotageKind::None: return "none";
        case SabotageKind::Syscall: return "syscall";
        case SabotageKind::NonvolatileClobber: return "nv_clobber";
        case SabotageKind::WcetExceed: return "wcet_blowup";
        case SabotageKind::AxiomWeaken: return "axiom_weaken";
        case SabotageKind::CertTamper: return "cert_tamper";
    }
    return "?";
}
inline std::optional<SabotageKind> parse_sabotage(std::string_view s) noexcept {
    for (SabotageKind k : kSabotageKinds) {
        if (s == sabotage_name(k)) return k;
    }
    return std::nullopt;
}

// What one attempt did. `swapped` false: nothing was published and `code` / `where` / `message` name the check that stopped it.
struct MorphResult {
    uint64_t seq = 0;  // engine-wide attempt number (0: the baseline)
    std::string variant;
    SabotageKind sabotage = SabotageKind::None;
    std::string injected;  // what the sabotage did to the candidate ("" without one)
    bool swapped = false;
    uint64_t generation = 0;                          // of the new slot (0: rejected)
    uint64_t active_before = 0, active_after = 0;     // the published generation around the attempt
    std::string code, where, message;                 // "hazard.syscall", "pc=0x0123", ...
    size_t diagnostics = 0;                           // how many findings the rejecting check reported
    double compile_ms = 0;                            // parse + axiom digest + verify_ir + x86-64 AVX2 synthesis
    double tcb_ms = 0, hybrid_ms = 0, verify_ms = 0;  // JOT-CERT/6, JOT-HYBRID/8, their sum
    double seal_ms = 0;                               // re-verification, W^X sealing, gate plan
    double total_ms = 0;
    Digest cert_digest{}, ir_root{}, axiom_digest{};
    uint64_t wcet_upper_cycles = 0;
    size_t code_bytes = 0;

    bool rejected() const noexcept { return !swapped; }
    const char* outcome() const noexcept { return swapped ? "SWAPPED" : "REJECTED"; }
};
struct MorphAuditEvent : MorphResult {
    uint64_t t_ns = 0;  // RtClock::now_ns() when the attempt ended
};

// =====================================================================================
// 3. MorphSlot
// =====================================================================================
// One sealed unit. Immutable once published, except for the reader count.
struct MorphSlot {
    uint64_t generation = 0;
    std::string variant_name;
    ExecutableUnit exec;
    IrContract contract;
    VerificationCertificate cert;
    HybridVerifyReport hybrid;
    Digest axiom_digest{}, ir_root{};
    double compile_ms = 0, verify_ms = 0, seal_ms = 0;
    uint64_t wcet_upper_cycles = 0;
    size_t code_bytes = 0;
    std::string disasm_preview;                  // "pc  bytes  instruction" lines of the certificate listing
    std::unique_ptr<ffi_detail::GatePlan> plan;  // the ingress gate's decision for (contract, exec), made by the worker
    bool drained = false;                        // reclaimer only: entering_ == 0 was seen after the slot was unpublished
    alignas(kRtCacheLine) mutable std::atomic<uint64_t> active_readers{0};
};

// Page protection of an address as the OS reports it, in the vocabulary of that OS.
inline std::string morph_wx_mode(const void* addr) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(addr, &mbi, sizeof(mbi)) != sizeof(mbi)) return "?";
    return mbi.Protect == PAGE_EXECUTE_READ ? std::string("PAGE_EXECUTE_READ") : std::format("0x{:x}", mbi.Protect);
#else
    const auto p = plat::query_protection(addr);
    return !p ? std::string("?") : *p == "r-x" ? std::string("PROT_READ|PROT_EXEC") : *p;
#endif
}

namespace morph_detail {
inline double ms_since(uint64_t t0) { return double(RtClock::now_ns() - t0) / 1e6; }
inline void lower_thread_priority() noexcept {  // the worker yields to every normal thread
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#else
    (void)setpriority(PRIO_PROCESS, id_t(syscall(SYS_gettid)), 5);
#endif
}

// The mnemonics are the TCB's own decoding; the operands are the encoder's text of the same instruction, shown only where the
// two agree on the pc.
inline std::string disasm_text(const VerificationCertificate& cert, const CompiledKernel& k, size_t max_lines) {
    std::string out;
    size_t p = 0, n = 0;
    for (const DecodedInst& d : cert.listing) {
        if (n++ == max_lines) {
            out += std::format("... {} more instructions\n", cert.listing.size() - max_lines);
            break;
        }
        std::string bytes;
        for (size_t i = 0; i < std::min<size_t>(d.length, 8) && d.offset + i < k.code.size(); ++i) bytes += std::format("{:02x} ", k.code[d.offset + i]);
        while (p < k.provenance.size() && k.provenance[p].pc_offset < d.offset) ++p;
        const bool same = p < k.provenance.size() && k.provenance[p].pc_offset == d.offset;
        out += std::format("{:04x}  {:<25}{}\n", d.offset, bytes, same ? k.provenance[p].asm_desc : d.mnemonic);
    }
    return out;
}

inline Directive* find_directive(UnitIR& ir, std::string_view name) {
    for (Directive& d : ir.directives) {
        if (d.name == name) return &d;
    }
    return nullptr;
}

// AxiomWeaken: strict_ieee -> bounded_reassoc, else one proof.* precondition less.
inline std::string weaken_axiom(UnitIR& ir) {
    Directive* ax = find_directive(ir, "axiom");
    if (!ax) return {};
    for (Stmt& s : ax->body) {
        const size_t at = s.head.starts_with("fp.mode(") ? s.head.find("strict_ieee") : std::string::npos;
        if (at == std::string::npos) continue;
        s.head.replace(at, 11, "bounded_reassoc");
        return "@axiom fp.mode: strict_ieee -> bounded_reassoc";
    }
    for (auto it = ax->body.begin(); it != ax->body.end(); ++it) {
        if (!it->head.starts_with("req proof.")) continue;
        std::string what = std::format("@axiom drops '{}'", it->head);
        ax->body.erase(it);
        return what;
    }
    return {};
}
// WcetExceed: a well-formed, terminating loop of 2^32 iterations in front of the kernel.
inline std::string inflate_wcet(UnitIR& ir) {
    Directive* w = find_directive(ir, "wave");
    if (!w) return {};
    Stmt loop;
    loop.head = "wave.for %sabotage = 0 to 4294967296 step 1";
    loop.has_block = true;
    for (const char* h : {"proof.terminates(steps = 4294967296)", "proof.affine_bounds(%sabotage < 4294967296)"}) {
        Stmt s;
        s.head = h;
        loop.body.push_back(std::move(s));
    }
    w->body.insert(w->body.begin(), std::move(loop));
    return "@wave prefixed with a 2^32-iteration loop";
}

struct Patch {
    size_t pc = 0;
    std::string what;  // "" : no place found
};
// Overwrites one whole instruction in the middle of the unit with `bytes` + NOPs, so that decoding stays in step.
inline Patch overwrite_instruction(std::vector<uint8_t>& code, const std::vector<DecodedInst>& listing, std::span<const uint8_t> bytes,
                                   std::string_view text) {
    const size_t n = listing.size();
    for (size_t step = 0; step < n; ++step) {
        const size_t k = (n / 2 + step) % n;
        const DecodedInst& d = listing[k];
        if (d.length < bytes.size() || d.flow != Flow::Seq || d.offset + d.length > code.size() || d.mnemonic.starts_with("nop")) continue;
        if (k < n / 8 || k + n / 8 >= n) continue;  // not in the prologue / epilogue: the frame grammar is another check
        std::fill_n(code.begin() + std::ptrdiff_t(d.offset), d.length, uint8_t(0x90));
        std::copy(bytes.begin(), bytes.end(), code.begin() + std::ptrdiff_t(d.offset));
        return Patch{d.offset, std::format("{} written over '{}' at pc=0x{:04x}", text, d.mnemonic, d.offset)};
    }
    return {};
}
inline Patch inject_syscall(std::vector<uint8_t>& code, const VerificationCertificate& clean) {
    static constexpr uint8_t k[] = {0x0F, 0x05};
    return overwrite_instruction(code, clean.listing, k, "syscall (0F 05)");
}
// mov <r>, rax for a Win64 non-volatile register the certified frame does not save (else vmovaps xmm15, xmm0).
inline Patch inject_nv_clobber(std::vector<uint8_t>& code, const VerificationCertificate& clean) {
    static constexpr std::pair<int, const char*> kNv[] = {{3, "rbx"}, {5, "rbp"}, {6, "rsi"}, {7, "rdi"}, {12, "r12"}, {13, "r13"}, {14, "r14"}, {15, "r15"}};
    for (const auto& [r, name] : kNv) {
        if ((clean.saved_gprs >> r) & 1u) continue;
        const uint8_t b[] = {uint8_t(r < 8 ? 0x48 : 0x49), 0x89, uint8_t(0xC0 | (r & 7))};
        return overwrite_instruction(code, clean.listing, b, std::format("mov {}, rax ({:02X} 89 {:02X})", name, b[0], b[2]));
    }
    static constexpr uint8_t k[] = {0xC5, 0x78, 0x28, 0xF8};
    return overwrite_instruction(code, clean.listing, k, "vmovaps xmm15, xmm0 (C5 78 28 F8)");
}
}  // namespace morph_detail

// =====================================================================================
// 4. MorphEngine
// =====================================================================================
class MorphEngine {
public:
    static constexpr size_t kAuditCapacity = 256;  // the oldest events are overwritten
    static constexpr size_t kMaxQueued = 64;

    // Compiles, verifies and publishes the baseline (generation 1) and pins its axiom digest.
    static std::expected<std::unique_ptr<MorphEngine>, std::string> create(std::string baseline_name, std::string_view baseline_text) {
        auto e = std::unique_ptr<MorphEngine>(new MorphEngine());
        MorphResult r;
        const uint64_t t0 = RtClock::now_ns();
        r.variant = std::move(baseline_name);
        auto slot = e->build(baseline_text, SabotageKind::None, r, nullptr);
        if (!slot) return std::unexpected(std::format("{}: {} {}: {}", r.variant, r.code, r.where, r.message));
        slot->generation = r.generation = r.active_after = e->generations_ = 1;
        e->axiom_digest_ = slot->axiom_digest;
        e->baseline_ = std::move(slot);
        e->active_slot_.store(e->baseline_.get(), std::memory_order_release);
        r.swapped = true;
        r.total_ms = morph_detail::ms_since(t0);
        e->record(r);
        e->worker_ = std::thread([p = e.get()] { p->work(); });
        return e;
    }
    MorphEngine(const MorphEngine&) = delete;
    MorphEngine& operator=(const MorphEngine&) = delete;
    // Precondition: no thread enters invoke() / lease() any more. Waits for the readers still inside.
    ~MorphEngine() {
        {
            const std::lock_guard lock(queue_mu_);
            stop_ = true;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        while (entering_.load() != 0) std::this_thread::yield();
        for (const auto& s : retired_) wait_idle(*s);
        if (active_) wait_idle(*active_);
        if (baseline_) wait_idle(*baseline_);
    }

    const Digest& axiom_digest() const noexcept { return axiom_digest_; }

    // ---- foreground: wait-free, no lock, no allocation ----
    // Keeps one slot mapped for as long as it lives.
    class Lease {
    public:
        explicit Lease(const MorphSlot* s) noexcept : slot_(s) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() { slot_->active_readers.fetch_sub(1, std::memory_order_release); }
        const MorphSlot& operator*() const noexcept { return *slot_; }
        const MorphSlot* operator->() const noexcept { return slot_; }

    private:
        const MorphSlot* slot_;
    };
    Lease lease() noexcept {
        entering_.fetch_add(1, std::memory_order_seq_cst);
        const MorphSlot* const s = active_slot_.load(std::memory_order_seq_cst);  // acquire, and ordered after the increment
        s->active_readers.fetch_add(1, std::memory_order_seq_cst);
        entering_.fetch_sub(1, std::memory_order_seq_cst);
        return Lease(s);
    }
    Lease lease_baseline() noexcept {  // never retired
        baseline_->active_readers.fetch_add(1, std::memory_order_relaxed);
        return Lease(baseline_.get());
    }
    // Calls the active unit's sealed entry point through the FFI ingress gate. `generation`: which slot ran.
    std::expected<GenericResult, std::string> invoke(std::span<const GenericArg> args, uint64_t* generation = nullptr) {
        const Lease l = lease();
        if (generation) *generation = l->generation;
        return call(*l, args);
    }
    std::expected<GenericResult, std::string> invoke_baseline(std::span<const GenericArg> args) {
        const Lease l = lease_baseline();
        return call(*l, args);
    }
    static std::expected<GenericResult, std::string> call(const MorphSlot& s, std::span<const GenericArg> args) {
        // The gate looks for a plan in t_last_plan first and re-validates it (load_id, MAC, every contract field); handing it
        // the slot's own plan saves this thread the binding step, which allocates, on the first call after a swap.
        ffi_detail::GatePlan* const plan = s.plan.get();
        ffi_detail::t_last_plan = plan;
        auto r = ffi_call_wave_generic(s.exec, s.contract, args);
        if (ffi_detail::t_last_plan == plan) ffi_detail::t_last_plan = nullptr;  // the slot may be reclaimed after the lease
        return r;
    }

    // ---- background ----
    // The whole pipeline on the calling thread; attempts are serialized.
    MorphResult try_morph_source(std::string variant_name, std::string_view jots_text, SabotageKind sabotage = SabotageKind::None) {
        const std::lock_guard lock(morph_mu_);
        MorphResult r;
        r.seq = ++attempts_;
        r.variant = std::move(variant_name);
        r.sabotage = sabotage;
        r.active_before = active_slot_.load(std::memory_order_acquire)->generation;
        const uint64_t t0 = RtClock::now_ns();
        auto slot = build(jots_text, sabotage, r, &axiom_digest_);
        if (slot && sabotage != SabotageKind::None) {
            r.code = "morph.sabotage_undetected";
            r.where = "MorphEngine";
            r.message = "a sabotaged candidate passed every check; it is not published";
            slot.reset();
        }
        if (slot) {
            retired_.reserve(retired_.size() + 1);  // nothing below throws
            slot->generation = r.generation = ++generations_;
            const MorphSlot* const fresh = slot.get();
            std::unique_ptr<MorphSlot> old = std::exchange(active_, std::move(slot));
            if (old) retired_.push_back(std::move(old));
            active_slot_.exchange(fresh, std::memory_order_seq_cst);  // release: the slot is complete before it is visible
            r.swapped = true;
        }
        reclaim_locked();
        r.active_after = active_slot_.load(std::memory_order_acquire)->generation;
        r.total_ms = morph_detail::ms_since(t0);
        record(r);
        return r;
    }
    // Queues the attempt for the dedicated worker thread.
    std::future<MorphResult> submit_morph_async(std::string variant_name, std::string jots_text, SabotageKind sabotage = SabotageKind::None) {
        Job j{std::move(variant_name), std::move(jots_text), sabotage, {}};
        std::future<MorphResult> f = j.done.get_future();
        bool queued = false;
        {
            const std::lock_guard lock(queue_mu_);
            if (!stop_ && queue_.size() < kMaxQueued) {
                queue_.push_back(std::move(j));
                queued = true;
            }
        }
        if (queued) queue_cv_.notify_one();
        else j.done.set_value(refused(j, "morph.queue_full", "the morph queue is full or the engine is stopping"));
        return f;
    }

    uint64_t active_generation() noexcept { return lease()->generation; }
    std::vector<MorphAuditEvent> audit_log() const {  // oldest first
        const std::lock_guard lock(audit_mu_);
        std::vector<MorphAuditEvent> v;
        const uint64_t n = std::min<uint64_t>(audit_count_, kAuditCapacity);
        v.reserve(size_t(n));
        for (uint64_t i = audit_count_ - n; i < audit_count_; ++i) v.push_back(audit_[size_t(i % kAuditCapacity)]);
        return v;
    }
    size_t retired_slots() {  // unpublished but still mapped, after reclaiming what can be reclaimed
        const std::lock_guard lock(morph_mu_);
        reclaim_locked();
        return retired_.size();
    }

private:
    struct Job {
        std::string variant, text;
        SabotageKind sabotage = SabotageKind::None;
        std::promise<MorphResult> done;
    };

    MorphEngine() = default;
    static void wait_idle(const MorphSlot& s) noexcept {
        while (s.active_readers.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
    static MorphResult refused(const Job& j, const char* code, const char* why) {
        MorphResult r;
        r.variant = j.variant;
        r.sabotage = j.sabotage;
        r.code = code;
        r.where = "MorphEngine";
        r.message = why;
        return r;
    }

    // Parse -> axiom digest -> verify_ir -> compile -> (sabotage) -> JOT-CERT/6 -> JOT-HYBRID/8 -> seal. nullptr: rejected, with
    // the finding in `r`. pinned: the digest a candidate must reproduce (nullptr: the baseline).
    std::unique_ptr<MorphSlot> build(std::string_view text, SabotageKind sabotage, MorphResult& r, const Digest* pinned) {
        using namespace morph_detail;
        const auto reject = [&](std::string code, std::string where, std::string message, size_t n = 1) {
            r.code = std::move(code);
            r.where = std::move(where);
            r.message = std::move(message);
            r.diagnostics = n;
            return nullptr;
        };
        // The finding at `want_pc` if there is one (where a sabotage was injected), else the first.
        const auto reject_with = [&](const std::vector<Diagnostic>& ds, const char* fallback, std::string_view want_pc = {}) {
            if (ds.empty()) return reject(fallback, "-", "rejected without a diagnostic");
            const auto it = std::ranges::find_if(ds, [&](const Diagnostic& x) { return !want_pc.empty() && x.where == want_pc; });
            const Diagnostic& d = it != ds.end() ? *it : ds.front();
            return reject(d.code, d.where, d.message, ds.size());
        };

        uint64_t t = RtClock::now_ns();
        auto parsed = parse_jots(text);
        if (!parsed) {
            r.compile_ms = ms_since(t);
            return reject("ir.parse_error", "source", parsed.error().str());
        }
        UnitIR ir = std::move(*parsed);
        if (sabotage == SabotageKind::AxiomWeaken) r.injected = weaken_axiom(ir);
        if (sabotage == SabotageKind::WcetExceed) r.injected = inflate_wcet(ir);
        r.axiom_digest = compute_axiom_digest(ir);
        r.ir_root = merkle_root(ir);
        if (pinned && r.axiom_digest != *pinned) {
            r.compile_ms = ms_since(t);
            return reject("morph.axiom_mismatch", "@axiom",
                          std::format("axiom_digest {}.. != pinned {}..: a candidate may change how the result is computed, never what is promised",
                                      to_hex(r.axiom_digest).substr(0, 16), to_hex(*pinned).substr(0, 16)));
        }
        if (ir.count("import") != 0) {
            r.compile_ms = ms_since(t);
            return reject("morph.import", "@import", "a morph candidate is one self-contained unit");
        }
        const IrCheckResult irc = verify_ir(ir);
        if (!irc.ok) {
            r.compile_ms = ms_since(t);
            return reject_with(irc.diagnostics, "ir.rejected");
        }
        if (sabotage == SabotageKind::WcetExceed && irc.contract.wcet_budget == 0) {
            r.compile_ms = ms_since(t);
            return reject("morph.sabotage_inapplicable", "@axiom", "the pinned axiom declares no proof.wcet_cycles budget to exceed");
        }
        auto unit = compile_wave_unit(ir, false);
        r.compile_ms = ms_since(t);
        if (!unit) return reject("morph.compile_error", "@wave", unit.error());
        std::vector<uint8_t>& code = unit->kernel.code;
        r.code_bytes = code.size();
        if (unit->kernel.abi != abi::KernelAbi::WaveGeneric) {
            return reject("morph.abi", "@silicon", "only template-free uop.lower(wave_ssa) units can be morphed");
        }

        std::string bad_pc;
        if (sabotage == SabotageKind::Syscall || sabotage == SabotageKind::NonvolatileClobber) {
            const VerificationCertificate clean = certify_unit(ir, code, unit->fn_spans);  // only to find an instruction boundary
            const Patch p = sabotage == SabotageKind::Syscall ? inject_syscall(code, clean) : inject_nv_clobber(code, clean);
            if (p.what.empty()) return reject("morph.sabotage_inapplicable", "code", "no instruction of the unit can be overwritten");
            r.injected = p.what;
            bad_pc = std::format("pc=0x{:04x}", p.pc);
        }

        t = RtClock::now_ns();
        VerificationCertificate cert = certify_unit(ir, code, unit->fn_spans);
        r.tcb_ms = r.verify_ms = ms_since(t);
        r.wcet_upper_cycles = cert.wcet_upper_cycles;
        r.cert_digest = cert.cert_digest;
        if (!cert.verified) return reject_with(cert.diagnostics, "tcb.rejected", bad_pc);
        t = RtClock::now_ns();
        HybridVerifyReport hybrid = verify_hybrid(ir, code, cert);
        r.hybrid_ms = ms_since(t);
        r.verify_ms = r.tcb_ms + r.hybrid_ms;
        if (!hybrid.verified) {
            for (const TierReport* tier : {&hybrid.tier1, &hybrid.tier2, &hybrid.tier3}) {
                if (!tier->diagnostics.empty()) return reject_with(tier->diagnostics, "hybrid.rejected", bad_pc);
            }
            return reject("hybrid.rejected", "-", "JOT-HYBRID/8 did not verify the unit");
        }
        if (sabotage == SabotageKind::CertTamper) {
            cert.cert_digest[0] ^= 0x01;
            r.injected = "cert_digest[0] ^= 0x01 after verification";
        }

        t = RtClock::now_ns();
        auto exec = ExecutableUnit::load(code, cert, unit->kernel.abi, 32);  // re-verifies the exact bytes, RW -> RX
        if (!exec) {
            r.seal_ms = ms_since(t);
            return reject("morph.cert_invalid", "ExecutableUnit::load", exec.error());
        }
        auto slot = std::make_unique<MorphSlot>();
        slot->variant_name = r.variant;
        slot->exec = std::move(*exec);
        slot->contract = irc.contract;
        const auto plan = ffi_detail::bind_unit(slot->exec, slot->contract, false, true);
        if (!plan) return reject("morph.gate", "ffi.ingress_gate", plan.error());
        slot->plan = std::make_unique<ffi_detail::GatePlan>(**plan);
        slot->disasm_preview = disasm_text(cert, unit->kernel, 96);
        slot->cert = std::move(cert);
        slot->hybrid = std::move(hybrid);
        slot->axiom_digest = r.axiom_digest;
        slot->ir_root = r.ir_root;
        slot->wcet_upper_cycles = r.wcet_upper_cycles;
        slot->code_bytes = r.code_bytes;
        r.seal_ms = ms_since(t);
        slot->compile_ms = r.compile_ms;
        slot->verify_ms = r.verify_ms;
        slot->seal_ms = r.seal_ms;
        return slot;
    }

    // morph_mu_ held. See the head of this file for why the two conditions suffice.
    void reclaim_locked() {
        if (entering_.load(std::memory_order_seq_cst) == 0) {
            for (const auto& s : retired_) s->drained = true;
        }
        std::erase_if(retired_, [](const std::unique_ptr<MorphSlot>& s) {
            return s->drained && s->active_readers.load(std::memory_order_seq_cst) == 0;
        });
    }
    void record(const MorphResult& r) {
        MorphAuditEvent e;
        static_cast<MorphResult&>(e) = r;
        e.t_ns = RtClock::now_ns();
        const std::lock_guard lock(audit_mu_);
        audit_[size_t(audit_count_++ % kAuditCapacity)] = std::move(e);
    }
    void work() {
        morph_detail::lower_thread_priority();
        for (;;) {
            Job j;
            bool stopping = false;
            {
                std::unique_lock lock(queue_mu_);
                queue_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) return;
                j = std::move(queue_.front());
                queue_.pop_front();
                stopping = stop_;
            }
            if (stopping) {
                j.done.set_value(refused(j, "morph.engine_stopped", "the engine is stopping"));
                continue;
            }
            MorphResult r;
            try {
                r = try_morph_source(j.variant, j.text, j.sabotage);
            } catch (const std::exception& e) {  // e.g. bad_alloc
                r = refused(j, "morph.internal", e.what());
            }
            j.done.set_value(std::move(r));
        }
    }

    Digest axiom_digest_{};
    std::unique_ptr<MorphSlot> baseline_;  // never retired
    std::unique_ptr<MorphSlot> active_;    // null while the baseline is the active slot
    std::vector<std::unique_ptr<MorphSlot>> retired_;
    uint64_t generations_ = 0, attempts_ = 0;
    std::mutex morph_mu_;  // guards the members above once the engine is running

    alignas(kRtCacheLine) std::atomic<const MorphSlot*> active_slot_{nullptr};
    alignas(kRtCacheLine) std::atomic<uint64_t> entering_{0};  // readers between loading active_slot_ and counting themselves

    alignas(kRtCacheLine) mutable std::mutex audit_mu_;
    std::array<MorphAuditEvent, kAuditCapacity> audit_{};
    uint64_t audit_count_ = 0;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::thread worker_;
};

// =====================================================================================
// 5. The kernel families of kernels/morph/, shared by the benchmark and the demo
// =====================================================================================
namespace morph_detail {

enum class Family : uint8_t { Filter, Triad, Wave };
struct FamilyInfo {
    const char* id;     // API name
    const char* label;  // human name
    const char* unit;   // of the throughput: work per microsecond / unit_div
    double unit_div;
    size_t variants;
    std::array<const char*, 3> variant;  // [0] is the static baseline
};
inline constexpr std::array<FamilyInfo, 3> kFamilies{{
    {"filter", "StreamFilter", "MB/s", 1.0, 3, {"morph_filter_avx2_lut", "morph_filter_sparse", "morph_filter_dense"}},
    {"triad", "CacheTriad", "GB/s", 1000.0, 2, {"morph_triad_temporal", "morph_triad_nt", nullptr}},
    {"wave2d", "RealTimeWave2D", "Mcell/s", 1.0, 3, {"morph_wave2d_scalar", "morph_wave2d_avx2", "morph_wave2d_avx2_u2"}},
}};
inline constexpr const FamilyInfo& info(Family f) noexcept { return kFamilies[size_t(f)]; }

struct KernelTexts {
    std::array<std::array<std::string, 3>, 3> text;
    const std::string& of(Family f, size_t variant) const noexcept { return text[size_t(f)][variant]; }
    static std::expected<KernelTexts, std::string> load(const std::filesystem::path& repo_root) {
        KernelTexts k;
        for (size_t f = 0; f < kFamilies.size(); ++f) {
            for (size_t v = 0; v < kFamilies[f].variants; ++v) {
                const std::filesystem::path p = repo_root / "kernels" / "morph" / (std::string(kFamilies[f].variant[v]) + ".jots");
                std::ifstream in(p, std::ios::binary);
                if (!in) return std::unexpected(std::format("cannot read {}", p.generic_string()));
                k.text[f][v].assign(std::istreambuf_iterator<char>(in), {});
            }
        }
        return k;
    }
    std::expected<std::unique_ptr<MorphEngine>, std::string> engine(Family f) const { return MorphEngine::create(info(f).variant[0], of(f, 0)); }
};

// The L2 cache of the calling thread's core.
inline uint32_t l2_kib() noexcept {
    int r[4] = {};
    plat::cpuid(r, int(0x80000000));
    if (unsigned(r[0]) < 0x80000006u) return 1024;
    plat::cpuid(r, int(0x80000006));
    const uint32_t kib = unsigned(r[2]) >> 16;
    return kib ? kib : 1024;
}
// Which variant suits what was observed (indices into FamilyInfo::variant). The crossovers are measured ones: a mispredicted
// branch per match costs more than the table walk from about 2.5 % on, and past the L2 a temporal store first reads its line.
inline constexpr double kSparseBelow = 0.025, kDenseAbove = 0.975;
inline constexpr size_t filter_policy(double selectivity) noexcept { return selectivity < kSparseBelow ? 1 : selectivity > kDenseAbove ? 2 : 0; }
inline constexpr size_t triad_policy(uint32_t working_set_kib, uint32_t l2) noexcept { return working_set_kib > l2 ? 1 : 0; }

class F32Buf {
public:
    explicit F32Buf(size_t n) : p_(static_cast<float*>(plat::aligned_malloc(n * sizeof(float), 4096))), n_(n) {
        if (!p_) throw std::bad_alloc();
        std::fill_n(p_, n, 0.0f);  // every page is mapped before the first timed call
    }
    F32Buf(const F32Buf&) = delete;
    F32Buf& operator=(const F32Buf&) = delete;
    ~F32Buf() { plat::aligned_free(p_); }
    float* data() noexcept { return p_; }
    const float* data() const noexcept { return p_; }
    size_t size() const noexcept { return n_; }
    float& operator[](size_t i) noexcept { return p_[i]; }
    float operator[](size_t i) const noexcept { return p_[i]; }

private:
    float* p_;
    size_t n_;
};
inline uint64_t next_random(uint64_t& x) noexcept {  // xorshift64
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
}
inline void fill_uniform(F32Buf& b, uint64_t seed) noexcept {  // [0, 1)
    for (size_t i = 0; i < b.size(); ++i) b[i] = float(next_random(seed) >> 40) / 16777216.0f;
}
inline bool same_bits(const float* a, const float* b, size_t n) noexcept { return std::memcmp(a, b, n * sizeof(float)) == 0; }
// Order-dependent 64-bit checksum, 4 lanes of 8-byte words (a display value; the parity verdict is a memcmp).
inline uint64_t checksum64(const float* p, size_t n) noexcept {
    uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    size_t i = 0;
    const auto word = [&](size_t at, size_t floats) {
        uint64_t w = 0;
        std::memcpy(&w, p + at, floats * sizeof(float));
        return w;
    };
    for (; i + 8 <= n; i += 8) {
        for (size_t k = 0; k < 4; ++k) h[k] = std::rotl((h[k] ^ word(i + 2 * k, 2)) * 0xFF51AFD7ED558CCDull, 29);
    }
    uint64_t r = n;
    for (; i < n; ++i) r = std::rotl((r ^ word(i, 1)) * 0xFF51AFD7ED558CCDull, 29);
    for (const uint64_t x : h) r = std::rotl((r ^ x) * 0xC4CEB9FE1A85EC53ull, 31);
    return r;
}

// `call(args)` runs one sealed unit; nullopt / false if the ingress gate refused the call.
template <class Call>
std::optional<uint64_t> run_filter(Call&& call, const F32Buf& in, F32Buf& out, float threshold) {
    const GenericArg a[] = {GenericArg::u64(in.size()), GenericArg::region(in.data(), in.size(), 32), GenericArg::region_mut(out.data(), out.size(), 32),
                            GenericArg::f32(threshold)};
    const auto r = call(std::span<const GenericArg>(a));
    if (!r) return std::nullopt;
    return r->gpr_bits;
}
template <class Call>
bool run_triad(Call&& call, size_t n, F32Buf& out, const F32Buf& a, const F32Buf& b, float alpha) {
    const GenericArg g[] = {GenericArg::u64(n), GenericArg::region_mut(out.data(), n, 32), GenericArg::region(a.data(), n, 32),
                            GenericArg::region(b.data(), n, 32), GenericArg::f32(alpha)};
    return call(std::span<const GenericArg>(g)).has_value();
}
inline constexpr size_t triad_elems(uint32_t working_set_kib) noexcept { return size_t(working_set_kib) * 1024 / 12 / 8 * 8; }  // 3 arrays

// One simulation of the damped wave equation u" = c^2 lap(u) - k u' on a 128 x 128 grid with a fixed zero border.
class WaveSim {
public:
    static constexpr size_t kSide = 128, kCells = kSide * kSide;
    static constexpr float kC2 = 0.998f, kC1 = 0.06f, kC0 = (1.0f + kC2) - 4.0f * kC1;

    template <class Call>
    bool step(Call&& call) {
        F32Buf &cur = grid_[at_], &prev = grid_[(at_ + 2) % 3], &next = grid_[(at_ + 1) % 3];
        const GenericArg g[] = {GenericArg::u64(kSide), GenericArg::u64(kSide), GenericArg::region(cur.data(), kCells, 32),
                                GenericArg::region(prev.data(), kCells, 32), GenericArg::region_mut(next.data(), kCells, 32),
                                GenericArg::f32(kC0), GenericArg::f32(kC1), GenericArg::f32(kC2)};
        if (!call(std::span<const GenericArg>(g))) return false;
        at_ = (at_ + 1) % 3;
        return true;
    }
    // A smooth bump at rest: the same amount in both time levels.
    void drop(size_t cy, size_t cx, float amplitude) noexcept {
        F32Buf &cur = grid_[at_], &prev = grid_[(at_ + 2) % 3];
        constexpr int kR = 9;
        for (int dy = -kR; dy <= kR; ++dy) {
            for (int dx = -kR; dx <= kR; ++dx) {
                const int y = int(cy) + dy, x = int(cx) + dx;
                if (y < 1 || x < 1 || y + 1 >= int(kSide) || x + 1 >= int(kSide)) continue;
                const float v = amplitude * std::exp(-float(dy * dy + dx * dx) / 9.0f);
                cur[size_t(y) * kSide + size_t(x)] += v;
                prev[size_t(y) * kSide + size_t(x)] += v;
            }
        }
    }
    const F32Buf& field() const noexcept { return grid_[at_]; }

private:
    std::array<F32Buf, 3> grid_{F32Buf(kCells), F32Buf(kCells), F32Buf(kCells)};
    size_t at_ = 0;  // Cur; Prev is the one before it, Next the one after it
};
// The same drops at the same frames for every simulation that is to stay bit-identical.
struct DropSchedule {
    uint64_t rng = 0x2545F4914F6CDD1Dull;
    template <class... Sims>
    void at_frame(uint64_t frame, uint64_t every, Sims&... sims) {
        if (frame % every != 0) return;
        const size_t y = 16 + size_t(next_random(rng) % 96), x = 16 + size_t(next_random(rng) % 96);
        const float a = (next_random(rng) & 0x100) ? 1.0f : -1.0f;
        (sims.drop(y, x, a), ...);
    }
    // Lets the first waves cross the grid. Ahead of them the field falls off through the subnormal range, where every multiply takes
    // a microcode assist: a property of the start, not of the kernels.
    template <class Call, class... Sims>
    bool settle(Call&& call, Sims&... sims) {
        bool ok = true;
        for (uint64_t k = 0; k < 1200; ++k) {
            at_frame(k, 200, sims...);
            ((ok = sims.step(call) && ok), ...);
        }
        return ok;
    }
};

inline bool raise_thread_priority() noexcept {
#ifdef _WIN32
    return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0;
#else
    return setpriority(PRIO_PROCESS, id_t(syscall(SYS_gettid)), -10) == 0;  // needs a privilege
#endif
}
// For a frame loop: above the other threads and on one core. Without the priority the thread stays free to move away from a busy
// core, since a late frame is worse than a noisy timing.
inline PcorePinGuard enter_frame_loop() {
    if (raise_thread_priority()) {
        if (auto pin = PcorePinGuard::pin()) return std::move(*pin);
    }
    return {};
}

// ---- JSON output ----
inline std::string json_str(std::string_view s) {
    std::string o = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') (o += '\\') += c;
        else if (static_cast<unsigned char>(c) < 0x20) o += std::format("\\u{:04x}", unsigned(static_cast<unsigned char>(c)));
        else o += c;
    }
    return o += '"';
}
class Json {  // one object
public:
    Json& raw(std::string_view key, std::string_view value) {
        if (s_.size() > 1) s_ += ',';
        ((s_ += json_str(key)) += ':') += value;
        return *this;
    }
    Json& str(std::string_view key, std::string_view v) { return raw(key, json_str(v)); }
    Json& num(std::string_view key, double v) { return raw(key, std::isfinite(v) ? std::format("{:.4f}", v) : std::string("null")); }
    Json& u64(std::string_view key, uint64_t v) { return raw(key, std::to_string(v)); }
    Json& flag(std::string_view key, bool v) { return raw(key, v ? "true" : "false"); }
    std::string done() const { return s_ + "}"; }

private:
    std::string s_ = "{";
};
template <class Range, class F>
std::string json_array(const Range& r, F&& each) {
    std::string s = "[";
    for (const auto& x : r) {
        if (s.size() > 1) s += ',';
        s += each(x);
    }
    return s += ']';
}
inline Json result_json(const MorphResult& r) {
    Json j;
    j.u64("seq", r.seq).str("variant", r.variant).str("sabotage", sabotage_name(r.sabotage)).str("outcome", r.outcome()).flag("rejected", r.rejected());
    j.u64("generation", r.generation).u64("active_before", r.active_before).u64("active_after", r.active_after);
    j.num("compile_ms", r.compile_ms).num("tcb_ms", r.tcb_ms).num("hybrid_ms", r.hybrid_ms).num("verify_ms", r.verify_ms);
    j.num("seal_ms", r.seal_ms).num("total_ms", r.total_ms).u64("code_bytes", r.code_bytes).u64("wcet_upper_cycles", r.wcet_upper_cycles);
    j.str("axiom_digest", to_hex(r.axiom_digest)).str("ir_root", to_hex(r.ir_root)).str("cert_digest", to_hex(r.cert_digest));
    if (r.rejected()) j.str("code", r.code).str("where", r.where).str("message", r.message).u64("diagnostics", r.diagnostics);
    if (!r.injected.empty()) j.str("injected", r.injected);
    return j;
}

inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::ranges::sort(v);
    return v[std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5))];
}
inline double median(std::vector<double> v) { return percentile(std::move(v), 0.5); }
}  // namespace morph_detail

// =====================================================================================
// 6. jot morph --bench
// =====================================================================================
namespace morph_detail {

struct BenchPoint {  // one regime of StreamFilter / CacheTriad
    double regime = 0;  // selectivity / working-set KiB
    std::string static_variant, live_variant;
    double static_rate = 0, live_rate = 0;
    bool parity = false;
    std::string output_sha256;         // of the live output
    std::optional<MorphResult> morph;  // nullopt: the policy kept the active variant
    uint64_t calls_during_morph = 0;
    double max_call_us_during_morph = 0;
    double speedup() const noexcept { return static_rate > 0 ? live_rate / static_rate : 0.0; }
    bool ok() const noexcept { return parity && (!morph || morph->swapped); }
    std::string json(const char* regime_key, const char* rate_suffix) const {
        Json j;
        j.num(regime_key, regime).str("static_variant", static_variant).str("live_variant", live_variant);
        j.num(std::format("static_{}", rate_suffix), static_rate).num(std::format("live_{}", rate_suffix), live_rate).num("speedup", speedup());
        j.flag("bit_exact", parity).str("output_sha256", output_sha256).flag("morphed", morph.has_value());
        if (morph) {
            j.num("morph_ms", morph->compile_ms + morph->verify_ms).u64("calls_during_morph", calls_during_morph);
            j.num("max_call_us_during_morph", max_call_us_during_morph).raw("morph", result_json(*morph).done());
        }
        return j.done();
    }
};

// Submits `target` if it is not active and keeps calling `once` (the live path) until it is published.
template <class Once>
void morph_while_running(MorphEngine& e, const KernelTexts& texts, Family f, size_t target, BenchPoint& p, Once&& once) {
    const char* const want = info(f).variant[target];
    if (e.lease()->variant_name != want) {
        auto done = e.submit_morph_async(want, texts.of(f, target));
        while (done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            const uint64_t t0 = RtClock::now_ns();
            once();
            p.max_call_us_during_morph = std::max(p.max_call_us_during_morph, double(RtClock::now_ns() - t0) / 1e3);
            ++p.calls_during_morph;
        }
        p.morph = done.get();
    }
    p.live_variant = e.lease()->variant_name;
}
// Alternating samples; {median static, median live} microseconds per sample.
template <class A, class B>
std::pair<double, double> interleaved_us(size_t samples, A&& run_static, B&& run_live) {
    std::vector<double> s, l;
    const auto time = [](auto&& f) {
        const uint64_t t0 = RtClock::now_ns();
        f();
        return double(RtClock::now_ns() - t0) / 1e3;
    };
    run_static();
    run_live();
    for (size_t i = 0; i < samples; ++i) {
        if (i & 1) l.push_back(time(run_live));
        s.push_back(time(run_static));
        if (!(i & 1)) l.push_back(time(run_live));
    }
    return {median(std::move(s)), median(std::move(l))};
}
inline std::string sha256_floats(const F32Buf& b, size_t n) {
    return to_hex(sha256(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(b.data()), n * sizeof(float))));
}

inline std::vector<BenchPoint> bench_filter(MorphEngine& e, const KernelTexts& texts) {
    constexpr size_t kN = size_t(1) << 20;
    F32Buf in(kN), out_s(kN), out_l(kN), ref(kN);
    fill_uniform(in, 88172645463325252ull);
    const auto stat = [&](std::span<const GenericArg> a) { return e.invoke_baseline(a); };
    const auto live = [&](std::span<const GenericArg> a) { return e.invoke(a); };
    std::vector<BenchPoint> points;
    for (const double sel : {0.01, 0.50, 0.98}) {
        BenchPoint p;
        p.regime = sel;
        p.static_variant = info(Family::Filter).variant[0];
        const float threshold = float(1.0 - sel);
        const auto seen = run_filter(live, in, out_l, threshold);  // the policy sees the measured selectivity, not `sel`
        const size_t target = filter_policy(double(seen.value_or(0)) / double(kN));
        morph_while_running(e, texts, Family::Filter, target, p, [&] { (void)run_filter(live, in, out_l, threshold); });
        const auto [s_us, l_us] = interleaved_us(
            31, [&] { (void)run_filter(stat, in, out_s, threshold); }, [&] { (void)run_filter(live, in, out_l, threshold); });
        p.static_rate = double(kN * sizeof(float)) / s_us;
        p.live_rate = double(kN * sizeof(float)) / l_us;
        size_t k = 0;
        for (size_t i = 0; i < kN; ++i) {
            if (in[i] > threshold) ref[k++] = in[i];
        }
        const auto cs = run_filter(stat, in, out_s, threshold), cl = run_filter(live, in, out_l, threshold);
        p.parity = cs == k && cl == k && same_bits(out_s.data(), ref.data(), k) && same_bits(out_l.data(), ref.data(), k);
        p.output_sha256 = sha256_floats(out_l, k);
        points.push_back(std::move(p));
    }
    return points;
}

inline std::vector<BenchPoint> bench_triad(MorphEngine& e, const KernelTexts& texts, uint32_t l2) {
    constexpr uint32_t kMaxKib = 16384;
    constexpr float kAlpha = 1.5f;
    const size_t max_n = triad_elems(kMaxKib);
    F32Buf a(max_n), b(max_n), out(max_n), out_s(max_n);
    fill_uniform(a, 0x9E3779B97F4A7C15ull);
    fill_uniform(b, 0xD1B54A32D192ED03ull);
    const auto stat = [&](std::span<const GenericArg> g) { return e.invoke_baseline(g); };
    const auto live = [&](std::span<const GenericArg> g) { return e.invoke(g); };
    std::vector<BenchPoint> points;
    for (const uint32_t kib : {64u, 1024u, 4096u, kMaxKib}) {
        BenchPoint p;
        p.regime = kib;
        p.static_variant = info(Family::Triad).variant[0];
        const size_t n = triad_elems(kib), reps = std::max<size_t>(1, 8192 / kib);
        const auto many = [&](auto& call) {
            for (size_t r = 0; r < reps; ++r) (void)run_triad(call, n, out, a, b, kAlpha);
        };
        morph_while_running(e, texts, Family::Triad, triad_policy(kib, l2), p, [&] { (void)run_triad(live, n, out, a, b, kAlpha); });
        const auto [s_us, l_us] = interleaved_us(41, [&] { many(stat); }, [&] { many(live); });
        p.static_rate = double(12 * n * reps) / s_us / 1e3;
        p.live_rate = double(12 * n * reps) / l_us / 1e3;
        p.parity = run_triad(stat, n, out_s, a, b, kAlpha);
        std::fill_n(out.data(), n, 0.0f);
        p.parity = run_triad(live, n, out, a, b, kAlpha) && p.parity && same_bits(out.data(), out_s.data(), n);
        for (size_t i = 0; i < n; ++i) p.parity &= std::bit_cast<uint32_t>(out[i]) == std::bit_cast<uint32_t>(std::fma(kAlpha, b[i], a[i]));
        p.output_sha256 = sha256_floats(out, n);
        points.push_back(std::move(p));
    }
    return points;
}

struct WaveBench {
    static constexpr uint64_t kPeriodNs = 1'000'000'000ull / 120;
    static constexpr uint32_t kSubsteps = 8;
    uint64_t frames = 0, dropped = 0, parity_failures = 0, call_failures = 0, sabotage_rejected = 0, frames_during_control = 0;
    double static_step_us = 0, live_step_us = 0;  // medians
    double static_step_p99_us = 0, live_step_p99_us = 0;
    double wake_jitter_p99_us = 0, wake_jitter_max_us = 0, frame_work_p99_us = 0, frame_work_max_us = 0;
    std::string live_variant, field_sha256;
    std::vector<MorphResult> morphs, attacks;
    double speedup() const noexcept { return live_step_us > 0 ? static_step_us / live_step_us : 0.0; }
    bool ok() const noexcept {
        return dropped == 0 && parity_failures == 0 && call_failures == 0 && sabotage_rejected == kSabotageKinds.size() && !morphs.empty() &&
               std::ranges::all_of(morphs, [](const MorphResult& r) { return r.swapped; });
    }
};

// 120 frames/s; every frame advances the static (pinned scalar baseline) and the live simulation by 8 steps and compares all
// 16384 cells. Meanwhile another thread has the engine's worker morph scalar -> avx2, attempt the 5 attacks, morph to avx2_u2.
inline WaveBench bench_wave(MorphEngine& e, const KernelTexts& texts) {
    constexpr size_t kMaxFrames = 120 * 60, kWarmFrames = 60, kSteadyFrames = 240;
    struct Frame {
        float jitter_us, work_us, static_us, live_us;
        uint64_t generation;
    };
    WaveBench w;
    WaveSim stat, live;
    DropSchedule drops;
    std::vector<Frame> log(kMaxFrames);
    uint64_t gen = 0;
    const auto call_static = [&](std::span<const GenericArg> a) { return e.invoke_baseline(a); };
    const auto call_live = [&](std::span<const GenericArg> a) { return e.invoke(a, &gen); };
    if (!drops.settle(call_static, stat, live)) ++w.call_failures;
    std::atomic<bool> go{false}, control_done{false};
    std::thread control([&] {  // started before the foreground pins itself: on Linux a new thread inherits the mask
        go.wait(false);
        const auto attempt = [&](size_t v, SabotageKind k) { return e.submit_morph_async(info(Family::Wave).variant[v], texts.of(Family::Wave, v), k).get(); };
        w.morphs.push_back(attempt(1, SabotageKind::None));
        for (const SabotageKind k : kSabotageKinds) w.attacks.push_back(attempt(1, k));
        w.morphs.push_back(attempt(2, SabotageKind::None));
        control_done.store(true, std::memory_order_release);
    });
    {
        const PcorePinGuard pin = enter_frame_loop();
        uint64_t steady = 0;
        uint64_t next = RtClock::now_ns() + WaveBench::kPeriodNs;
        for (size_t f = 0; f < kMaxFrames && steady < kSteadyFrames; ++f) {
            if (f == kWarmFrames) {
                go.store(true);
                go.notify_one();
            }
            if (control_done.load(std::memory_order_acquire)) ++steady;
            else if (f >= kWarmFrames) ++w.frames_during_control;
            const uint64_t begin = RtClock::wait_until_ns(next, 300'000);
            drops.at_frame(f, 90, stat, live);
            bool ok = true;
            const auto advance = [&](WaveSim& sim, auto& call) {
                const uint64_t t0 = RtClock::now_ns();
                for (uint32_t s = 0; s < WaveBench::kSubsteps; ++s) ok &= sim.step(call);
                return float(double(RtClock::now_ns() - t0) / 1e3 / WaveBench::kSubsteps);
            };
            Frame& r = log[f];
            if (f & 1) r.live_us = advance(live, call_live);
            r.static_us = advance(stat, call_static);
            if (!(f & 1)) r.live_us = advance(live, call_live);
            if (!ok) ++w.call_failures;
            if (!same_bits(stat.field().data(), live.field().data(), WaveSim::kCells)) ++w.parity_failures;
            const uint64_t end = RtClock::now_ns();
            r.generation = gen;
            r.jitter_us = float(double(begin - next) / 1e3);
            r.work_us = float(double(end - begin) / 1e3);
            ++w.frames;
            const uint64_t missed = (end - next) / WaveBench::kPeriodNs;  // whole periods the frame ran past its deadline
            w.dropped += missed;
            next += (missed + 1) * WaveBench::kPeriodNs;
        }
    }
    control.join();
    for (const MorphResult& r : w.attacks) w.sabotage_rejected += r.rejected() && r.code != "morph.sabotage_undetected" && r.active_before == r.active_after;
    std::vector<double> jitter, work, s_us, l_us;
    for (size_t f = 1; f < w.frames; ++f) {
        jitter.push_back(log[f].jitter_us);
        work.push_back(log[f].work_us);
        s_us.push_back(log[f].static_us);
        if (log[f].generation == gen) l_us.push_back(log[f].live_us);
    }
    w.wake_jitter_p99_us = percentile(jitter, 0.99);
    w.wake_jitter_max_us = percentile(jitter, 1.0);
    w.frame_work_p99_us = percentile(work, 0.99);
    w.frame_work_max_us = percentile(work, 1.0);
    w.static_step_p99_us = percentile(s_us, 0.99);
    w.live_step_p99_us = percentile(l_us, 0.99);
    w.static_step_us = median(std::move(s_us));
    w.live_step_us = median(std::move(l_us));
    w.live_variant = e.lease()->variant_name;
    w.field_sha256 = sha256_floats(live.field(), WaveSim::kCells);
    return w;
}
}  // namespace morph_detail

// 0: bit-exact everywhere, every morph published, 5 / 5 attacks rejected, no dropped frame; 1: one of these failed; 2: setup error.
inline int run_morph_bench(bool json, const std::filesystem::path& repo_root) {
    using namespace morph_detail;
    const auto fail = [&](const std::string& why) {
        const std::string s = json ? Json().str("schema", "jot.morph.bench/1").flag("ok", false).str("error", why).done() : "jot morph: " + why;
        std::fprintf(json ? stdout : stderr, "%s\n", s.c_str());
        return 2;
    };
    const auto texts = KernelTexts::load(repo_root);
    if (!texts) return fail(texts.error());
    std::array<std::unique_ptr<MorphEngine>, 3> engine;
    for (size_t f = 0; f < engine.size(); ++f) {
        auto e = texts->engine(Family(f));
        if (!e) return fail(e.error());
        engine[f] = std::move(*e);
    }
    std::vector<BenchPoint> filter, triad;
    uint32_t l2 = 0;
    {
        const auto pin = PcorePinGuard::pin();
        l2 = l2_kib();
        filter = bench_filter(*engine[0], *texts);
        triad = bench_triad(*engine[1], *texts, l2);
    }
    const WaveBench wave = bench_wave(*engine[2], *texts);
    const auto good = [](const BenchPoint& p) { return p.ok(); };
    const auto exact = [](const BenchPoint& p) { return p.parity; };
    const bool ok = std::ranges::all_of(filter, good) && std::ranges::all_of(triad, good) && wave.ok();
    const bool bit_exact = std::ranges::all_of(filter, exact) && std::ranges::all_of(triad, exact) && wave.parity_failures == 0;

    if (json) {
        const auto family = [&](Family f) {
            Json j;
            j.str("baseline_variant", info(f).variant[0]).str("axiom_digest", to_hex(engine[size_t(f)]->axiom_digest()));
            return j;
        };
        const auto results = [](const std::vector<MorphResult>& v) { return json_array(v, [](const MorphResult& r) { return result_json(r).done(); }); };
        Json jf = family(Family::Filter), jt = family(Family::Triad), jw = family(Family::Wave), j;
        jf.raw("points", json_array(filter, [](const BenchPoint& p) { return p.json("selectivity", "mb_s"); }));
        jt.raw("points", json_array(triad, [](const BenchPoint& p) { return p.json("working_set_kib", "gb_s"); }));
        jw.str("live_variant", wave.live_variant).u64("grid", WaveSim::kSide).num("frame_hz", 1e9 / double(WaveBench::kPeriodNs));
        jw.u64("substeps_per_frame", WaveBench::kSubsteps).u64("frames", wave.frames).u64("frames_during_morphs_and_attacks", wave.frames_during_control);
        jw.u64("dropped_frames", wave.dropped).u64("parity_failures", wave.parity_failures).flag("bit_exact", wave.parity_failures == 0);
        jw.num("static_step_us", wave.static_step_us).num("live_step_us", wave.live_step_us).num("speedup", wave.speedup());
        jw.num("static_step_p99_us", wave.static_step_p99_us).num("live_step_p99_us", wave.live_step_p99_us);
        jw.num("wake_jitter_p99_us", wave.wake_jitter_p99_us).num("wake_jitter_max_us", wave.wake_jitter_max_us);
        jw.num("frame_work_p99_us", wave.frame_work_p99_us).num("frame_work_max_us", wave.frame_work_max_us);
        jw.str("field_sha256", wave.field_sha256).raw("morphs", results(wave.morphs));
#ifdef _WIN32
        constexpr const char* kOs = "windows";
#else
        constexpr const char* kOs = "linux";
#endif
        j.str("schema", "jot.morph.bench/1").flag("ok", ok).str("os", kOs).u64("l2_kib", l2).flag("bit_exact", bit_exact);
        j.raw("stream_filter", jf.done()).raw("cache_triad", jt.done()).raw("realtime_wave2d", jw.done()).raw("sabotage", results(wave.attacks));
        j.u64("sabotage_total", wave.attacks.size()).u64("sabotage_rejected", wave.sabotage_rejected).u64("dropped_frames", wave.dropped);
        std::fprintf(stdout, "%s\n", j.done().c_str());
        return ok ? 0 : 1;
    }

    const auto say = [](const std::string& s) { std::fprintf(stdout, "%s\n", s.c_str()); };
    const auto short_name = [](std::string_view v) { return std::string(v.substr(v.find('_', 6) + 1)); };
    const auto point = [&](std::string regime, const char* unit, const BenchPoint& p) {
        say(std::format("  {:<12} static {:>8.1f} {}   live {:>8.1f} {} ({:<8}) {:>5.2f}x  {}  {}", regime, p.static_rate, unit, p.live_rate, unit,
                        short_name(p.live_variant), p.speedup(), p.parity ? "BIT-EXACT" : "MISMATCH",
                        p.morph ? std::format("{}: {:.1f} ms compile + {:.1f} ms verify; {} calls meanwhile, slowest {:.0f} us", p.morph->outcome(),
                                              p.morph->compile_ms, p.morph->verify_ms, p.calls_during_morph, p.max_call_us_during_morph)
                                : std::string("(already active)")));
    };
    say("jot morph --bench  (every candidate: axiom digest, verify_ir, JOT-CERT/6, JOT-HYBRID/8, W^X seal)");
    say(std::format("StreamFilter    1 Mi random f32, static = {}", info(Family::Filter).variant[0]));
    for (const BenchPoint& p : filter) point(std::format("{:.0f} % match", p.regime * 100), "MB/s", p);
    say(std::format("CacheTriad      working set = 3 arrays, L2 = {} KiB, static = {}", l2, info(Family::Triad).variant[0]));
    for (const BenchPoint& p : triad) point(std::format("{:.0f} KiB", p.regime), "GB/s", p);
    say(std::format("RealTimeWave2D  128 x 128, 120 frames/s x {} steps, static = {}", WaveBench::kSubsteps, info(Family::Wave).variant[0]));
    say(std::format("  {:<12} static {:>8.2f} us     live {:>8.2f} us   ({:<8}) {:>5.2f}x  {}", "median step", wave.static_step_us, wave.live_step_us,
                    short_name(wave.live_variant), wave.speedup(), wave.parity_failures == 0 ? "BIT-EXACT" : "MISMATCH"));
    say(std::format("  {} frames ({} during morphs and attacks), {} dropped; wake-up jitter p99 {:.0f} us, max {:.0f} us; frame work p99 {:.0f} us, max {:.0f} us",
                    wave.frames, wave.frames_during_control, wave.dropped, wave.wake_jitter_p99_us, wave.wake_jitter_max_us, wave.frame_work_p99_us,
                    wave.frame_work_max_us));
    for (const MorphResult& r : wave.morphs) {
        say(std::format("  morph  {:<22} {}  {:.1f} ms compile + {:.1f} ms verify, generation {}, WCET <= {} cycles", r.variant, r.outcome(), r.compile_ms, r.verify_ms,
                        r.generation, r.wcet_upper_cycles));
    }
    for (const MorphResult& r : wave.attacks) {
        say(std::format("  attack {:<22} {}  {} at {}  ({:.1f} ms)", sabotage_name(r.sabotage), r.outcome(), r.code, r.where, r.total_ms));
    }
    say(std::format("RESULT: {}  (sabotage rejected {} / {}, dropped frames {}, outputs {})", ok ? "OK" : "FAILED", wave.sabotage_rejected, wave.attacks.size(),
                    wave.dropped, bit_exact ? "bit-exact" : "DIFFER"));
    return ok ? 0 : 1;
}


// =====================================================================================
// 7. jot morph --demo: loopback HTTP/1.1 server
// =====================================================================================
// Reachable from this machine only (bound to 127.0.0.1), and by its own page only: a Host that is not a loopback name (DNS
// rebinding) or a foreign Origin is refused. One request per connection, bounded header and body sizes, an overall read deadline
// per request, a fixed worker pool with a bounded queue. Requests name kernels and attacks from fixed lists; none carries code.
namespace morph_detail {

#ifdef _WIN32
using Socket = SOCKET;
inline constexpr Socket kNoSocket = INVALID_SOCKET;
inline void close_socket(Socket s) noexcept { closesocket(s); }
inline bool set_blocking(Socket s, bool on) noexcept {
    u_long nonblocking = on ? 0 : 1;
    return ioctlsocket(s, FIONBIO, &nonblocking) == 0;
}
struct NetStartup {
    WSADATA data{};
    const bool ok = WSAStartup(MAKEWORD(2, 2), &data) == 0;
    NetStartup() = default;
    NetStartup(const NetStartup&) = delete;
    NetStartup& operator=(const NetStartup&) = delete;
    ~NetStartup() {
        if (ok) WSACleanup();
    }
};
#else
using Socket = int;
inline constexpr Socket kNoSocket = -1;
inline void close_socket(Socket s) noexcept { ::close(s); }
inline bool set_blocking(Socket s, bool on) noexcept {
    const int fl = fcntl(s, F_GETFL, 0);
    return fl >= 0 && fcntl(s, F_SETFL, on ? fl & ~O_NONBLOCK : fl | O_NONBLOCK) == 0;
}
struct NetStartup {
    const bool ok = true;
};
#endif

inline bool wait_readable(Socket s, int timeout_ms) noexcept {
#ifdef _WIN32
    WSAPOLLFD p{s, POLLRDNORM, 0};
    return WSAPoll(&p, 1, timeout_ms) > 0;
#else
    pollfd p{s, POLLIN, 0};
    return ::poll(&p, 1, timeout_ms) > 0;
#endif
}
// A peer that stops reading costs at most the send timeout set at accept.
inline bool send_all(Socket s, std::string_view d) noexcept {
    while (!d.empty()) {
#ifdef _WIN32
        const int n = ::send(s, d.data(), int(std::min<size_t>(d.size(), 1 << 20)), 0);
#else
        const ssize_t n = ::send(s, d.data(), std::min<size_t>(d.size(), 1 << 20), MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        d.remove_prefix(size_t(n));
    }
    return true;
}
inline void set_io_timeouts(Socket s) noexcept {
#ifdef _WIN32
    const DWORD ms = 2000;
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    const timeval tv{2, 0};
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
}

// 127.0.0.1:port, listening. `port` 0 is replaced with the port the OS chose.
inline std::expected<Socket, std::string> listen_loopback(uint16_t& port) {
#ifdef _WIN32
    const Socket s = WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
#else
    const Socket s = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#endif
    if (s == kNoSocket) return std::unexpected(std::string("cannot create a socket"));
    const int on = 1;
#ifdef _WIN32
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&on), sizeof(on));  // no other process may share the port
#else
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));  // only skips TIME_WAIT on Linux
#endif
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    if (::bind(s, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) != 0 || ::listen(s, 64) != 0 ||
        ::getsockname(s, reinterpret_cast<sockaddr*>(&a), &len) != 0 || !set_blocking(s, false)) {
        close_socket(s);
        return std::unexpected(std::format("cannot listen on 127.0.0.1:{} (is the port in use?)", port));
    }
    port = ntohs(a.sin_port);
    return s;
}

inline std::string lower(std::string_view s) {
    std::string o(s);
    for (char& c : o) c = c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c;
    return o;
}
inline std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

using Params = std::vector<std::pair<std::string, std::string>>;
inline const std::string* find_param(const Params& p, std::string_view key) noexcept {
    const std::string* hit = nullptr;  // the last one wins
    for (const auto& [k, v] : p) {
        if (k == key) hit = &v;
    }
    return hit;
}
// "a=b&c=d" with %XX and '+'. False: malformed.
inline bool parse_query(std::string_view q, Params& out) {
    const auto decode = [](std::string_view s) -> std::optional<std::string> {
        std::string o;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '+') o += ' ';
            else if (s[i] != '%') o += s[i];
            else {
                unsigned v = 0;
                if (i + 2 >= s.size() || std::from_chars(s.data() + i + 1, s.data() + i + 3, v, 16).ptr != s.data() + i + 3) return std::nullopt;
                o += char(v);
                i += 2;
            }
        }
        return o;
    };
    while (!q.empty()) {
        const std::string_view item = q.substr(0, q.find('&'));
        q.remove_prefix(std::min(q.size(), item.size() + 1));
        if (item.empty()) continue;
        const size_t eq = item.find('=');
        auto k = decode(item.substr(0, eq)), v = decode(eq == std::string_view::npos ? std::string_view() : item.substr(eq + 1));
        if (!k || !v) return false;
        out.emplace_back(std::move(*k), std::move(*v));
    }
    return true;
}
// One flat JSON object whose values are strings, numbers, true, false or null (null: the key is dropped). False: anything else.
inline bool parse_flat_json(std::string_view s, Params& out) {
    size_t i = 0;
    const auto skip = [&] {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    };
    const auto eat = [&](char c) {
        skip();
        return i < s.size() && s[i] == c && (++i, true);
    };
    const auto string = [&]() -> std::optional<std::string> {
        if (!eat('"')) return std::nullopt;
        std::string o;
        for (; i < s.size() && s[i] != '"'; ++i) {
            if (static_cast<unsigned char>(s[i]) < 0x20) return std::nullopt;
            if (s[i] != '\\') {
                o += s[i];
                continue;
            }
            if (++i >= s.size() || (s[i] != '"' && s[i] != '\\' && s[i] != '/')) return std::nullopt;  // no key or name needs another escape
            o += s[i];
        }
        if (i >= s.size()) return std::nullopt;
        ++i;
        return o;
    };
    if (!eat('{')) return false;
    if (!eat('}')) {
        do {
            auto k = string();
            if (!k || !eat(':')) return false;
            skip();
            if (i < s.size() && s[i] == '"') {
                auto v = string();
                if (!v) return false;
                out.emplace_back(std::move(*k), std::move(*v));
                continue;
            }
            const size_t b = i;
            while (i < s.size() && (s[i] == '.' || s[i] == '+' || s[i] == '-' || (s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'z') || s[i] == 'E')) ++i;
            const std::string_view v = s.substr(b, i - b);
            double number = 0;
            if (v == "null") continue;
            if (v != "true" && v != "false" && (v.empty() || std::from_chars(v.data(), v.data() + v.size(), number).ptr != v.data() + v.size())) return false;
            out.emplace_back(std::move(*k), std::string(v));
        } while (eat(','));
        if (!eat('}')) return false;
    }
    skip();
    return i == s.size();
}

struct HttpRequest {
    std::string method, path, body;
    Params params;  // query string, then body
};
struct HttpResponse {
    int status = 200;
    std::string body;
    const char* type = "application/json";
};
inline HttpResponse http_error(int status, std::string_view why) {
    return HttpResponse{status, Json().flag("ok", false).u64("status", uint64_t(status)).str("error", why).done()};
}

// Reads and checks one request. nullopt: the peer went away or sent nothing in time (no answer); an HttpResponse: refuse it.
inline std::optional<std::expected<HttpRequest, HttpResponse>> read_request(Socket s, uint16_t port) {
    constexpr size_t kMaxHeader = 16 * 1024, kMaxBody = 64 * 1024;
    using Refuse = std::unexpected<HttpResponse>;
    const uint64_t deadline = RtClock::now_ns() + 3'000'000'000ull;  // for the whole request
    std::string in;
    const auto more = [&] {
        const uint64_t now = RtClock::now_ns();
        if (now >= deadline || !wait_readable(s, int((deadline - now) / 1'000'000) + 1)) return false;
        char buf[4096];
        const auto n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        in.append(buf, size_t(n));
        return true;
    };
    size_t head_end = 0;
    while ((head_end = in.find("\r\n\r\n")) == std::string::npos) {
        if (in.size() > kMaxHeader) return Refuse(http_error(431, "header too large"));
        if (!more()) return std::nullopt;
    }
    if (head_end > kMaxHeader) return Refuse(http_error(431, "header too large"));

    HttpRequest r;
    std::string_view head = std::string_view(in).substr(0, head_end);
    const auto line = [&] {
        const std::string_view l = head.substr(0, head.find("\r\n"));
        head.remove_prefix(std::min(head.size(), l.size() + 2));
        return l;
    };
    const std::string_view first = line();
    const size_t sp1 = first.find(' '), sp2 = first.rfind(' ');
    if (sp1 == std::string_view::npos || sp2 <= sp1 + 1 || !first.substr(sp2 + 1).starts_with("HTTP/1.") || first[sp1 + 1] != '/') {
        return Refuse(http_error(400, "malformed request line"));
    }
    r.method = first.substr(0, sp1);
    const std::string_view target = first.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t q = target.find('?');
    r.path = target.substr(0, q);
    if (q != std::string_view::npos && !parse_query(target.substr(q + 1), r.params)) return Refuse(http_error(400, "malformed query string"));

    size_t length = 0;
    bool have_length = false;
    while (!head.empty()) {
        const std::string_view l = line();
        const size_t colon = l.find(':');
        if (colon == std::string_view::npos || colon == 0) return Refuse(http_error(400, "malformed header"));
        const std::string name = lower(l.substr(0, colon));
        const std::string_view value = trim(l.substr(colon + 1));
        if (name == "host") {
            const std::string host = lower(value.substr(0, value.rfind(':')));
            if (host != "127.0.0.1" && host != "localhost") return Refuse(http_error(403, "Host is not a loopback name"));
        } else if (name == "origin") {
            const std::string o = lower(value);
            if (o != std::format("http://127.0.0.1:{}", port) && o != std::format("http://localhost:{}", port)) {
                return Refuse(http_error(403, "cross-origin request"));
            }
        } else if (name == "transfer-encoding") {
            return Refuse(http_error(501, "Transfer-Encoding is not supported"));
        } else if (name == "content-length") {
            const auto c = std::from_chars(value.data(), value.data() + value.size(), length);
            if (have_length || value.empty() || c.ec != std::errc() || c.ptr != value.data() + value.size()) return Refuse(http_error(400, "bad Content-Length"));
            have_length = true;
        }
    }
    if (length > kMaxBody) return Refuse(http_error(413, "body too large"));
    while (in.size() < head_end + 4 + length) {
        if (!more()) return std::nullopt;
    }
    r.body = in.substr(head_end + 4, length);
    const std::string_view body = trim(r.body);
    if (!body.empty() && !(body.front() == '{' ? parse_flat_json(body, r.params) : parse_query(body, r.params))) {
        return Refuse(http_error(400, "the body is neither a flat JSON object nor form data"));
    }
    return r;
}
inline void send_response(Socket s, const HttpResponse& r) {
    const char* const reason = r.status == 200   ? "OK"
                               : r.status == 400 ? "Bad Request"
                               : r.status == 403 ? "Forbidden"
                               : r.status == 404 ? "Not Found"
                               : r.status == 405 ? "Method Not Allowed"
                               : r.status == 503 ? "Service Unavailable"
                                                 : "Error";
    // The page is self-contained: the policy allows its own inline script and style and requests to this server, nothing else.
    const std::string head = std::format(
        "HTTP/1.1 {} {}\r\nContent-Type: {}; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\n"
        "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n\r\n",
        r.status, reason, r.type, r.body.size());
    if (!send_all(s, head) || !send_all(s, r.body)) return;
    // Let the peer read everything before the socket disappears: a close with unread input resets the connection.
#ifdef _WIN32
    ::shutdown(s, SD_SEND);
#else
    ::shutdown(s, SHUT_WR);
#endif
    char sink[1024];
    for (int i = 0; i < 64 && wait_readable(s, 250); ++i) {
        if (::recv(s, sink, sizeof(sink), 0) <= 0) break;
    }
}

// ---- the demo itself ----
class MorphDemo {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr uint64_t kFrameHz = 60, kPeriodNs = 1'000'000'000ull / kFrameHz;
    static constexpr uint32_t kSubsteps = 8;
    static constexpr size_t kHistory = 240, kFramesPerSample = 5;
    static constexpr uint32_t kMinKib = 64, kMaxKib = 32768;
    static constexpr size_t kFilterN = size_t(1) << 18;
    static constexpr float kAlpha = 1.5f;

    static std::expected<std::unique_ptr<MorphDemo>, std::string> create(KernelTexts texts, uint16_t port) {
        auto d = std::unique_ptr<MorphDemo>(new MorphDemo(std::move(texts), port));
        std::array<std::string, 3> errs;
        std::array<std::thread, 3> workers;
        for (size_t f = 0; f < workers.size(); ++f) {
            workers[f] = std::thread([&t = d->texts_, &eng = d->engine_[f], &err = errs[f], f] {
                auto r = t.engine(Family(f));
                if (r) eng = std::move(*r);
                else err = std::move(r.error());
            });
        }
        for (std::thread& th : workers) th.join();
        for (size_t f = 0; f < errs.size(); ++f) {
            if (!errs[f].empty()) return std::unexpected(std::move(errs[f]));
        }
        return d;
    }

    // Serves until POST /api/shutdown or `duration_sec` (0: no limit) has passed.
    void serve(Socket listener, uint32_t duration_sec, Clock::time_point since) {
        std::thread frames([this] { foreground(); });
        std::vector<std::thread> pool;
        for (int i = 0; i < 4; ++i) pool.emplace_back([this] { http_worker(); });
        Clock::time_point tick = Clock::now();
        while (!stop_.load()) {
            const Clock::time_point now = Clock::now();
            if (duration_sec != 0 && now - since >= std::chrono::seconds(duration_sec)) break;
            if (now >= tick) {
                auto_morph();
                tick = now + std::chrono::milliseconds(50);
            }
            if (!wait_readable(listener, 20)) continue;
            const Socket s = ::accept(listener, nullptr, nullptr);
            if (s == kNoSocket) continue;
            if (!set_blocking(s, true)) {
                close_socket(s);
                continue;
            }
            set_io_timeouts(s);
            {
                const std::lock_guard lock(conn_mu_);
                if (conns_.size() < 64) {
                    conns_.push_back(s);
                    conn_cv_.notify_one();
                    continue;
                }
            }
            close_socket(s);  // overloaded
        }
        stop_.store(true);
        {
            const std::lock_guard lock(conn_mu_);
            conn_cv_.notify_all();
        }
        for (std::thread& t : pool) t.join();
        frames.join();
        for (const Socket s : conns_) close_socket(s);
    }
    std::pair<bool, std::string> result() {  // no output differed and no call was refused; the summary line
        const Telemetry t = telemetry();
        return {t.parity_failures == 0 && t.call_failures == 0,
                std::format("frames {}, dropped {}, parity failures {}, morphs {}, attacks {} ({} rejected)", t.frame, t.dropped, t.parity_failures, morphs_.load(),
                            attacks_.load(), attacks_rejected_.load())};
    }

private:
    struct Sample {
        uint64_t t_ns = 0, generation = 0;
        double work = 0;  // bytes / cells per call
        float static_us = 0, live_us = 0;  // per call
        uint8_t workload = 0;
    };
    struct Telemetry {  // trivially copyable: published by the foreground through a triple buffer
        uint64_t t_ns = 0, frame = 0, dropped = 0, parity_failures = 0, call_failures = 0, generation = 0;
        uint64_t checksum_static = 0, checksum_live = 0;
        double observed_selectivity = 0, frame_work_us = 0, frame_work_max_us = 0, wake_jitter_max_us = 0;
        uint32_t working_set_kib = 0, l2_kib = 0;
        uint8_t workload = uint8_t(Family::Wave);
        uint64_t samples = 0;  // ever taken; the ring holds the last kHistory
        std::array<Sample, kHistory> history{};
    };
    struct WaveFrame {
        uint64_t frame = 0, generation = 0;
        std::array<float, WaveSim::kCells> cell{};
    };

    MorphDemo(KernelTexts texts, uint16_t port) : texts_(std::move(texts)), port_(port) {
        fill_uniform(in_, 0x9E3779B97F4A7C15ull);
        fill_uniform(a_, 0xD1B54A32D192ED03ull);
        fill_uniform(b_, 0x2545F4914F6CDD1Dull);
    }
    MorphEngine& engine(Family f) noexcept { return *engine_[size_t(f)]; }
    Telemetry telemetry() {
        const std::lock_guard lock(telemetry_mu_);  // the triple buffer has one reader at a time; the writer never waits
        telemetry_buf_.acquire_latest();
        return telemetry_buf_.read_slot();
    }

    // ---- 60 frames/s: no lock, no allocation. Every frame advances both wave simulations; the selected workload is timed ----
    void foreground() {
        const PcorePinGuard pin = enter_frame_loop();
        const auto now_t = std::make_unique<Telemetry>();
        Telemetry& t = *now_t;
        t.l2_kib = l2_kib();
        DropSchedule drops;
        if (!drops.settle([&](std::span<const GenericArg> a) { return engine(Family::Wave).invoke_baseline(a); }, wave_static_, wave_live_)) ++t.call_failures;
        std::array<float, kFramesPerSample> s_us{}, l_us{};
        size_t pending = 0;
        uint64_t next = RtClock::now_ns() + kPeriodNs;
        while (!stop_.load(std::memory_order_relaxed)) {
            const uint64_t begin = RtClock::wait_until_ns(next, 200'000);
            const Family f = workload_.load(std::memory_order_relaxed);
            const uint32_t kib = working_set_kib_.load(std::memory_order_relaxed);
            const float threshold = 1.0f - selectivity_.load(std::memory_order_relaxed);
            const bool live_first = (t.frame & 1) != 0;
            uint64_t gen = 0;
            bool ok = true;
            // Times `count` calls of each path, alternating which one goes first; microseconds per call.
            const auto pair_us = [&](Family fam, size_t count, auto&& once_static, auto&& once_live) {
                MorphEngine& e = engine(fam);
                const auto call_static = [&](std::span<const GenericArg> a) { return e.invoke_baseline(a); };
                const auto call_live = [&](std::span<const GenericArg> a) { return e.invoke(a, &gen); };
                const auto timed = [&](auto& call, auto& once) {
                    const uint64_t t0 = RtClock::now_ns();
                    for (size_t k = 0; k < count; ++k) ok &= once(call);
                    return float(double(RtClock::now_ns() - t0) / 1e3 / double(count));
                };
                std::pair<float, float> us;
                if (live_first) us.second = timed(call_live, once_live);
                us.first = timed(call_static, once_static);
                if (!live_first) us.second = timed(call_live, once_live);
                return us;
            };

            drops.at_frame(t.frame, 80, wave_static_, wave_live_);
            std::pair<float, float> us = pair_us(
                Family::Wave, kSubsteps, [&](auto& c) { return wave_static_.step(c); }, [&](auto& c) { return wave_live_.step(c); });
            bool parity = same_bits(wave_static_.field().data(), wave_live_.field().data(), WaveSim::kCells);
            WaveFrame& w = wave_buf_.write_slot();
            w.frame = t.frame;
            w.generation = gen;
            std::copy_n(wave_live_.field().data(), WaveSim::kCells, w.cell.data());
            wave_buf_.publish();
            double work = double(WaveSim::kCells);
            if (f == Family::Wave) {
                t.checksum_static = checksum64(wave_static_.field().data(), WaveSim::kCells);
                t.checksum_live = checksum64(wave_live_.field().data(), WaveSim::kCells);
            } else if (f == Family::Filter) {
                uint64_t cs = 0, cl = 0;
                us = pair_us(
                    f, 1, [&](auto& c) { return keep(run_filter(c, in_, out_static_, threshold), cs); },
                    [&](auto& c) { return keep(run_filter(c, in_, out_live_, threshold), cl); });
                const size_t n = std::min<size_t>(cs, kFilterN);
                parity &= cs == cl && same_bits(out_static_.data(), out_live_.data(), n);
                t.observed_selectivity = double(cl) / double(kFilterN);
                t.checksum_static = checksum64(out_static_.data(), n);
                t.checksum_live = checksum64(out_live_.data(), std::min<size_t>(cl, kFilterN));
                work = double(kFilterN * sizeof(float));
            } else {
                const size_t n = triad_elems(kib);
                us = pair_us(
                    f, std::max<uint32_t>(1, 4096 / kib), [&](auto& c) { return run_triad(c, n, out_static_, a_, b_, kAlpha); },
                    [&](auto& c) { return run_triad(c, n, out_live_, a_, b_, kAlpha); });
                parity &= same_bits(out_static_.data(), out_live_.data(), n);
                const size_t head = std::min<size_t>(n, 65536);
                t.checksum_static = checksum64(out_static_.data(), head);
                t.checksum_live = checksum64(out_live_.data(), head);
                work = double(12 * n);
            }

            const uint64_t end = RtClock::now_ns();
            if (!parity) ++t.parity_failures;
            if (!ok) ++t.call_failures;
            if (uint8_t(f) != t.workload || kib != t.working_set_kib || gen != t.generation) pending = 0;  // one sample, one configuration
            t.workload = uint8_t(f);
            t.working_set_kib = kib;
            t.generation = gen;
            s_us[pending] = us.first;
            l_us[pending] = us.second;
            if (++pending == kFramesPerSample) {
                pending = 0;
                std::ranges::nth_element(s_us, s_us.begin() + kFramesPerSample / 2);
                std::ranges::nth_element(l_us, l_us.begin() + kFramesPerSample / 2);
                t.history[size_t(t.samples++ % kHistory)] = Sample{end, gen, work, s_us[kFramesPerSample / 2], l_us[kFramesPerSample / 2], uint8_t(f)};
            }
            t.t_ns = end;
            t.frame_work_us = double(end - begin) / 1e3;
            t.frame_work_max_us = std::max(t.frame_work_max_us, t.frame_work_us);
            t.wake_jitter_max_us = std::max(t.wake_jitter_max_us, double(begin - next) / 1e3);
            const uint64_t missed = (end - next) / kPeriodNs;  // whole periods past the frame's deadline
            t.dropped += missed;
            next += (missed + 1) * kPeriodNs;
            ++t.frame;
            telemetry_buf_.write_slot() = t;
            telemetry_buf_.publish();
        }
    }
    static bool keep(const std::optional<uint64_t>& r, uint64_t& out) noexcept {
        out = r.value_or(0);
        return r.has_value();
    }

    // ---- the policy ----
    size_t wanted_variant(Family f, const Telemetry& t) const noexcept {
        return f == Family::Filter ? filter_policy(t.observed_selectivity) : f == Family::Triad ? triad_policy(t.working_set_kib, t.l2_kib) : 2;
    }
    void auto_morph() {
        if (auto_pending_.valid()) {
            if (auto_pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
            const MorphResult r = auto_pending_.get();
            if (r.swapped) ++morphs_;
            else auto_backoff_ = Clock::now() + std::chrono::seconds(5);
        }
        const Telemetry t = telemetry();
        // The first seconds show the static baseline on both sides; then the telemetry must describe the current regime.
        if (!auto_morph_.load() || t.frame < 2 * kFrameHz || Clock::now() < auto_backoff_) return;
        const Family f = workload_.load();
        if (uint8_t(f) != t.workload || (f == Family::Triad && t.working_set_kib != working_set_kib_.load())) return;
        const size_t v = wanted_variant(f, t);
        if (v == auto_last_wanted_ && f == auto_last_family_ && engine(f).lease()->variant_name != info(f).variant[v]) {
            auto_pending_ = engine(f).submit_morph_async(info(f).variant[v], texts_.of(f, v));
        }
        auto_last_wanted_ = v;  // wanted twice in a row, 50 ms apart: a moving slider does not start a morph per step
        auto_last_family_ = f;
    }

    // ---- HTTP ----
    void http_worker() {
        for (;;) {
            Socket s = kNoSocket;
            {
                std::unique_lock lock(conn_mu_);
                conn_cv_.wait(lock, [&] { return stop_.load() || !conns_.empty(); });
                if (conns_.empty()) return;
                s = conns_.front();
                conns_.pop_front();
            }
            bool stop = false;
            try {
                if (const auto r = read_request(s, port_)) send_response(s, *r ? handle(**r, stop) : r->error());
            } catch (const std::exception&) {  // e.g. bad_alloc: this connection is dropped, the server goes on
            }
            close_socket(s);
            if (stop) stop_.store(true);  // after the answer is out; the accept loop looks at it every 20 ms
        }
    }
    HttpResponse handle(const HttpRequest& r, bool& stop) {
        struct Route {
            std::string_view path;
            bool post;
        };
        static constexpr Route kRoutes[] = {{"/", false},          {"/api/state", false},    {"/api/wave", false},
                                            {"/api/regime", true}, {"/api/sabotage", true}, {"/api/shutdown", true}};
        const auto it = std::ranges::find(kRoutes, std::string_view(r.path), &Route::path);
        if (it == std::end(kRoutes)) return http_error(404, "no such resource");
        if (r.method != (it->post ? "POST" : "GET")) return http_error(405, it->post ? "use POST" : "use GET");
        if (r.path == "/") {
            HttpResponse page{200, {}, "text/html"};
            for (const std::string_view part : kMorphDashboard) page.body += part;
            return page;
        }
        if (r.path == "/api/state") return HttpResponse{200, state_json()};
        if (r.path == "/api/wave") return HttpResponse{200, wave_json()};
        if (r.path == "/api/regime") return regime(r.params);
        if (r.path == "/api/sabotage") return sabotage(r.params);
        stop = true;
        return HttpResponse{200, Json().flag("ok", true).flag("shutting_down", true).done()};
    }

    HttpResponse regime(const Params& p) {
        // Everything is checked before anything changes.
        std::optional<Family> family;
        std::optional<size_t> variant;
        std::optional<double> selectivity, kib;
        std::optional<bool> automatic;
        const auto number = [](const std::string& s) -> std::optional<double> {
            double v = 0;
            const auto c = std::from_chars(s.data(), s.data() + s.size(), v);
            if (c.ec != std::errc() || c.ptr != s.data() + s.size() || !std::isfinite(v)) return std::nullopt;
            return v;
        };
        if (const std::string* s = find_param(p, "workload")) {
            for (size_t f = 0; f < kFamilies.size(); ++f) {
                if (lower(*s) == kFamilies[f].id || lower(*s) == lower(kFamilies[f].label)) family = Family(f);
            }
            if (!family) return http_error(400, "workload: filter, triad or wave2d");
        }
        if (const std::string* s = find_param(p, "selectivity")) {
            selectivity = number(*s);
            if (!selectivity || *selectivity < 0.0 || *selectivity > 1.0) return http_error(400, "selectivity: a number in 0.01 .. 0.99");
        }
        if (const std::string* s = find_param(p, "working_set_kib")) {
            kib = number(*s);
            if (!kib || *kib < 1.0 || *kib > 1e9) return http_error(400, "working_set_kib: a number in 64 .. 32768");
        }
        if (const std::string* s = find_param(p, "auto_morph")) {
            if (*s != "true" && *s != "false" && *s != "1" && *s != "0") return http_error(400, "auto_morph: true or false");
            automatic = *s == "true" || *s == "1";
        }
        if (const std::string* s = find_param(p, "variant")) {
            Family of{};
            for (size_t f = 0; f < kFamilies.size(); ++f) {
                for (size_t v = 0; v < kFamilies[f].variants; ++v) {
                    const std::string_view name = kFamilies[f].variant[v];
                    if (*s == name || *s == name.substr(6)) {  // with or without "morph_"
                        variant = v;
                        of = Family(f);
                    }
                }
            }
            if (!variant) return http_error(400, "variant: not one of the kernels/morph units");
            if (family && *family != of) return http_error(400, "variant: belongs to another workload");
            family = of;
        }

        if (selectivity) selectivity_.store(float(std::clamp(*selectivity, 0.01, 0.99)));
        if (kib) working_set_kib_.store(uint32_t(std::clamp(*kib, double(kMinKib), double(kMaxKib))));
        if (family) workload_.store(*family);
        if (automatic || variant) auto_morph_.store(automatic.value_or(false));  // a variant chosen by hand stays
        Json j;
        j.flag("ok", true);
        if (variant) {
            const MorphResult r = attempt(*family, *variant, SabotageKind::None);
            if (r.swapped) ++morphs_;
            j.raw("morph", result_json(r).done());
        }
        const Family f = workload_.load();
        j.str("workload", info(f).id).num("selectivity", double(selectivity_.load())).u64("working_set_kib", working_set_kib_.load());
        j.flag("auto_morph", auto_morph_.load()).str("active_variant", engine(f).lease()->variant_name).u64("active_generation", engine(f).active_generation());
        return HttpResponse{200, j.done()};
    }
    HttpResponse sabotage(const Params& p) {
        const std::string* s = find_param(p, "kind");
        if (!s) s = find_param(p, "sabotage");
        const auto kind = s ? parse_sabotage(*s) : std::nullopt;
        if (!kind) return http_error(400, "kind: syscall, nv_clobber, wcet_blowup, axiom_weaken or cert_tamper");
        // Only the wave family promises a cycle budget, so an attack on the budget needs a wave candidate.
        const Family f = *kind == SabotageKind::WcetExceed ? Family::Wave : workload_.load();
        size_t v = 0;
        {
            const auto active = engine(f).lease();
            for (size_t k = 0; k < info(f).variants; ++k) {
                if (active->variant_name == info(f).variant[k]) v = k;
            }
        }
        const uint64_t dropped_before = telemetry().dropped;
        const MorphResult r = attempt(f, v, *kind);
        ++attacks_;
        const bool rejected = r.rejected() && r.code != "morph.sabotage_undetected";
        if (rejected) ++attacks_rejected_;
        const Telemetry t = telemetry();
        Json j;
        j.str("schema", "jot.morph.sabotage/1").str("kind", sabotage_name(*kind)).flag("rejected", rejected).str("code", r.code).str("where", r.where);
        j.str("pc", r.where.starts_with("pc=") ? std::string_view(r.where).substr(3) : std::string_view()).str("message", r.message);
        j.flag("active_generation_unchanged", r.active_before == r.active_after).u64("active_generation", r.active_after).str("target_family", info(f).id);
        j.u64("dropped_frames", t.dropped).u64("dropped_frames_during_attack", t.dropped - dropped_before).u64("parity_failures", t.parity_failures);
        j.raw("attempt", result_json(r).done());
        return HttpResponse{200, j.done()};
    }
    MorphResult attempt(Family f, size_t v, SabotageKind k) { return engine(f).submit_morph_async(info(f).variant[v], texts_.of(f, v), k).get(); }

    std::string wave_json() {
        static constexpr float kUnit = 0.001f;
        const std::lock_guard lock(wave_mu_);
        wave_buf_.acquire_latest();
        const WaveFrame& w = wave_buf_.read_slot();
        std::string v = "[";
        v.reserve(WaveSim::kCells * 6);
        char buf[16];
        for (const float x : w.cell) {
            const auto c = std::to_chars(buf, buf + sizeof(buf), int(std::clamp(std::lround(x / kUnit), -99999l, 99999l)));
            v.append(buf, c.ptr) += ',';
        }
        v.back() = ']';
        return Json()
            .str("schema", "jot.morph.wave/1")
            .u64("h", WaveSim::kSide)
            .u64("w", WaveSim::kSide)
            .u64("frame", w.frame)
            .u64("generation", w.generation)
            .num("unit", double(kUnit))
            .raw("values", v)
            .done();
    }

    std::string state_json() {
        const Telemetry t = telemetry();
        const Family f = Family(t.workload);
        const uint64_t oldest = t.samples > kHistory ? t.samples - kHistory : 0;
        const auto rate = [](const Sample& s, float us) { return us > 0 ? s.work / double(us) / kFamilies[s.workload].unit_div : 0.0; };
        std::string history = "[";
        std::vector<double> s_us, l_us, s_rate, l_rate;  // of the newest samples of this configuration
        for (uint64_t i = oldest; i < t.samples; ++i) {
            const Sample& s = t.history[size_t(i % kHistory)];
            if (s.workload != t.workload) continue;
            if (history.size() > 1) history += ',';
            history += std::format("[{},{:.3f},{:.3f},{:.2f},{:.2f},{}]", (s.t_ns - start_ns_) / 1'000'000, s.static_us, s.live_us, rate(s, s.static_us),
                                   rate(s, s.live_us), s.generation);
            if (i + 12 < t.samples || s.generation != t.generation) continue;
            s_us.push_back(s.static_us);
            l_us.push_back(s.live_us);
            s_rate.push_back(rate(s, s.static_us));
            l_rate.push_back(rate(s, s.live_us));
        }
        history += ']';
        const double static_us = median(s_us), live_us = median(l_us);

        Json slot;
        {
            const auto a = engine(f).lease();
            slot.u64("generation", a->generation).str("variant", a->variant_name).str("axiom_digest", to_hex(a->axiom_digest));
            slot.str("cert_digest", to_hex(a->cert.cert_digest)).str("ir_root", to_hex(a->ir_root)).str("wx_mode", morph_wx_mode(a->exec.address()));
            slot.u64("code_bytes", a->code_bytes).u64("instructions", a->cert.listing.size()).num("compile_ms", a->compile_ms);
            slot.num("verify_ms", a->verify_ms).num("seal_ms", a->seal_ms).u64("wcet_upper_cycles", a->wcet_upper_cycles);
            slot.u64("wcet_budget_cycles", a->contract.wcet_budget).str("disasm_preview", a->disasm_preview);
        }
        struct Event {
            size_t family;
            MorphAuditEvent e;
        };
        std::vector<Event> audit;
        for (size_t k = 0; k < engine_.size(); ++k) {
            for (MorphAuditEvent& e : engine_[k]->audit_log()) audit.push_back(Event{k, std::move(e)});
        }
        std::ranges::sort(audit, {}, [](const Event& e) { return e.e.t_ns; });
        if (audit.size() > 40) audit.erase(audit.begin(), audit.end() - 40);
        const auto variants = [&](size_t k) {
            return json_array(std::span(kFamilies[k].variant).first(kFamilies[k].variants), [](const char* v) { return json_str(v); });
        };
        Json families;
        for (size_t k = 0; k < kFamilies.size(); ++k) {
            const auto a = engine_[k]->lease();
            families.raw(kFamilies[k].id, Json()
                                              .str("label", kFamilies[k].label)
                                              .str("unit", kFamilies[k].unit)
                                              .raw("variants", variants(k))
                                              .str("active_variant", a->variant_name)
                                              .u64("active_generation", a->generation)
                                              .str("axiom_digest", to_hex(a->axiom_digest))
                                              .done());
        }

        Json j;
        j.str("schema", "jot.morph.state/1").u64("uptime_ms", (RtClock::now_ns() - start_ns_) / 1'000'000).str("workload", info(f).id).str("workload_label", info(f).label);
        j.num("selectivity", double(selectivity_.load())).num("observed_selectivity", t.observed_selectivity).u64("working_set_kib", working_set_kib_.load());
        j.u64("l2_kib", t.l2_kib).flag("auto_morph", auto_morph_.load()).u64("frame", t.frame).u64("frame_hz", kFrameHz).u64("dropped_frames", t.dropped);
        j.num("frame_work_us", t.frame_work_us).num("frame_work_max_us", t.frame_work_max_us).num("wake_jitter_max_us", t.wake_jitter_max_us);
        j.str("parity", t.parity_failures == 0 && t.call_failures == 0 ? "BIT-EXACT" : "MISMATCH").u64("parity_failures", t.parity_failures);
        j.u64("call_failures", t.call_failures).str("checksum_static", std::format("{:016x}", t.checksum_static)).str("checksum_live", std::format("{:016x}", t.checksum_live));
        j.str("unit", info(f).unit).str("static_variant", info(f).variant[0]).num("static_rate", median(s_rate)).num("live_rate", median(l_rate));
        j.num("static_us", static_us).num("live_us", live_us).num("speedup", live_us > 0 ? static_us / live_us : 1.0).u64("generation", t.generation);
        j.u64("morphs", morphs_.load()).u64("sabotage_attempts", attacks_.load()).u64("sabotage_rejected", attacks_rejected_.load());
        j.raw("active_slot", slot.done()).raw("families", families.done());
        j.raw("history_columns", R"(["t_ms","static_us","live_us","static_rate","live_rate","generation"])").raw("history", history);
        j.raw("audit", json_array(audit, [&](const Event& e) {
            return result_json(e.e).str("family", kFamilies[e.family].id).num("t_ms", (double(e.e.t_ns) - double(start_ns_)) / 1e6).done();
        }));
        return j.done();
    }

    const KernelTexts texts_;
    const uint16_t port_;
    const uint64_t start_ns_ = RtClock::now_ns();
    std::array<std::unique_ptr<MorphEngine>, 3> engine_;

    std::atomic<Family> workload_{Family::Wave};
    std::atomic<float> selectivity_{0.5f};
    std::atomic<uint32_t> working_set_kib_{16384};
    std::atomic<bool> auto_morph_{true}, stop_{false};
    std::atomic<uint64_t> morphs_{0}, attacks_{0}, attacks_rejected_{0};

    // foreground thread only
    WaveSim wave_static_, wave_live_;
    F32Buf in_{kFilterN}, a_{triad_elems(kMaxKib)}, b_{triad_elems(kMaxKib)}, out_static_{triad_elems(kMaxKib)}, out_live_{triad_elems(kMaxKib)};

    RtTripleBuffer<Telemetry> telemetry_buf_;
    RtTripleBuffer<WaveFrame> wave_buf_;
    std::mutex telemetry_mu_, wave_mu_;  // serialize the readers

    // accept loop only
    std::future<MorphResult> auto_pending_;
    Clock::time_point auto_backoff_{};
    size_t auto_last_wanted_ = ~size_t(0);
    Family auto_last_family_ = Family::Wave;

    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    std::deque<Socket> conns_;
};
}  // namespace morph_detail

// Port 0: any free port. duration_sec 0: until POST /api/shutdown. 0: clean shutdown, bit-exact outputs; 1: an output differed; 2: setup
// error. The listening line comes first: requests sent while the baselines are being verified wait in the listen backlog.
inline int run_morph_demo(uint16_t port, uint32_t duration_sec, const std::filesystem::path& repo_root) {
    using namespace morph_detail;
    const auto fail = [](const std::string& why) {
        std::fprintf(stderr, "jot morph: %s\n", why.c_str());
        return 2;
    };
    auto texts = KernelTexts::load(repo_root);
    if (!texts) return fail(texts.error());
    const NetStartup net;
    if (!net.ok) return fail("the socket library is not available");
    const auto listener = listen_loopback(port);
    if (!listener) return fail(listener.error());
    struct Closer {
        Socket s;
        ~Closer() { close_socket(s); }
    } const closer{*listener};
    std::fprintf(stdout, "JOT MORPH DEMO LISTENING http://127.0.0.1:%u/\n", unsigned(port));
    std::fflush(stdout);
    const auto since = MorphDemo::Clock::now();
    auto demo = MorphDemo::create(std::move(*texts), port);
    if (!demo) return fail(demo.error());
    (*demo)->serve(*listener, duration_sec, since);
    const auto [clean, summary] = (*demo)->result();
    std::fprintf(stdout, "JOT MORPH DEMO STOPPED (%s)\n", summary.c_str());
    std::fflush(stdout);
    return clean ? 0 : 1;
}

// v0.5.3 (M-5 / D-2b): General-purpose certified morph swap for arbitrary user @units.
// Pins the baseline unit's canonical JOT-AXIOM/1 digest, verifies & seals Generation 1, then runs the full zero-trust
// morph gate (JOT-AXIOM/1 digest match -> verify_ir -> compile -> JOT-CERT/6 -> JOT-HYBRID/8 -> W^X RW->RX seal -> atomic swap)
// on the candidate unit. Exit codes: 0 = SWAPPED, 1 = REJECTED (active generation unchanged), 2 = I/O or baseline error.
inline int run_morph_swap(const std::filesystem::path& baseline_path, const std::filesystem::path& candidate_path, bool json) {
    using namespace morph_detail;
    const auto emit_err = [&](const std::string& msg) -> int {
        if (json) {
            Json j;
            j.str("schema", "jot.morph.swap/1")
                .str("verdict", "ERROR")
                .flag("swapped", false)
                .str("baseline", baseline_path.string())
                .str("candidate", candidate_path.string())
                .str("error", msg);
            std::fprintf(stdout, "%s\n", j.done().c_str());
            std::fflush(stdout);
        } else {
            std::fprintf(stderr, "jot morph --swap: %s\n", msg.c_str());
        }
        return 2;
    };
    const auto read_all = [](const std::filesystem::path& p) -> std::expected<std::string, std::string> {
        std::ifstream f(p, std::ios::binary);
        if (!f) return std::unexpected(std::format("cannot read '{}'", p.string()));
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    auto base_txt = read_all(baseline_path);
    if (!base_txt) return emit_err(base_txt.error());
    auto cand_txt = read_all(candidate_path);
    if (!cand_txt) return emit_err(cand_txt.error());

    auto engine = MorphEngine::create(baseline_path.filename().string(), *base_txt);
    if (!engine) return emit_err("baseline rejected: " + engine.error());

    const MorphResult r = (*engine)->try_morph_source(candidate_path.filename().string(), *cand_txt, SabotageKind::None);
    const std::string ax_hex = to_hex((*engine)->axiom_digest());
    const std::string cand_ax_hex = to_hex(r.axiom_digest);
    const std::string ir_hex = to_hex(r.ir_root);
    const std::string cert_hex = to_hex(r.cert_digest);
    if (json) {
        Json j;
        j.str("schema", "jot.morph.swap/1")
            .str("verdict", r.outcome())
            .flag("swapped", r.swapped)
            .str("baseline", baseline_path.string())
            .str("candidate", candidate_path.string())
            .u64("generation", r.generation)
            .u64("active_before", r.active_before)
            .u64("active_after", r.active_after)
            .str("axiom_digest", ax_hex)
            .str("candidate_axiom_digest", cand_ax_hex)
            .str("ir_root", ir_hex)
            .str("cert_digest", cert_hex)
            .u64("code_bytes", r.code_bytes)
            .u64("wcet_upper_cycles", r.wcet_upper_cycles)
            .num("compile_ms", r.compile_ms)
            .num("verify_ms", r.verify_ms)
            .num("seal_ms", r.seal_ms)
            .num("total_ms", r.total_ms)
            .str("code", r.code)
            .str("where", r.where)
            .str("message", r.message);
        std::fprintf(stdout, "%s\n", j.done().c_str());
        std::fflush(stdout);
    } else if (r.swapped) {
        std::fprintf(stdout, "SWAPPED %s -> %s (generation %llu -> %llu, axiom=%s.., cert=%s.., %.2f ms)\n",
                     baseline_path.string().c_str(), candidate_path.string().c_str(),
                     static_cast<unsigned long long>(r.active_before), static_cast<unsigned long long>(r.active_after),
                     ax_hex.substr(0, 16).c_str(), cert_hex.substr(0, 16).c_str(), r.total_ms);
        std::fflush(stdout);
    } else {
        std::fprintf(stdout, "REJECTED %s (%s %s: %s; active generation unchanged: %llu)\n",
                     candidate_path.string().c_str(), r.code.c_str(), r.where.c_str(), r.message.c_str(),
                     static_cast<unsigned long long>(r.active_after));
        std::fflush(stdout);
    }
    return r.swapped ? 0 : 1;
}

}  // namespace jot

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
