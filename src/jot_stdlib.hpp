// jot_stdlib.hpp -- Phase 2.3 / Slice 2.3C: zero-overhead C++23 handles over the six verified stdlib units
//
//   StdlibKernels   parses the six stdlib/*.jots units, compiles them with the untrusted wave compiler, certifies
//                   them with the Minimal TCB (JOT-CERT/5), runs the 3-tier hybrid verifier (JOT-HYBRID/7; served
//                   from a ProofCache when one is given, after a zero-trust re-certification of the cached bytes) and
//                   maps each one W^X read-execute (ExecutableUnit::load re-verifies the exact bytes it maps). Every
//                   call below goes through ffi_call_wave_generic with the unit's own verify_ir()-minted IrContract,
//                   so the arena / borrow / pow2 / align / disjointness preconditions are enforced per call.
//   JotVecU64       VecHdr { len, cap } + Data (Cap u64, VA reserved for max_bytes = 262144) in a ScopedVaArena:
//                   push_filter(in, min_val) appends every in[i] >= min_val while len < min(cap, Cap).
//   JotStr          find_utf8(hay, needle): strict UTF-8 validation of both + first byte offset of needle in hay.
//                   expected<optional<size_t>>: value = found offset, nullopt = valid but not found, error = invalid
//                   UTF-8 (utf8.invalid) or a gate rejection.
//   JotHashMapU64   power-of-two HashSlot { state, key, val } table (24-byte slots, VA reserved for 65536 slots):
//                   insert_batch / lookup_batch / erase_batch through the hashmap unit's modes 0 / 1 / 2.
//   JotRingBufU64   RingHdr { head, tail } + power-of-two Buf: enqueue_batch / dequeue_batch, len(), cap().
//   JotSortU64      sort_in_place(slice): in-place Shell sort (N <= 4096, 64-byte aligned), returns the shift count.
//   JotRadixSortU64 sort_in_place(arena, slice): LSD radix sort (N <= 65536) with its Tmp / Hist scratch in a transient
//                   ArenaScope of `arena`; returns the number of 8-bit passes executed (byte lanes in which keys differ).
//
// Handles hold ArenaSlices bound to the scope that was innermost when they were created: after that ArenaScope
// exits, every call fails closed in the ingress gate with borrow.expired_scope (the handle never dereferences
// the released memory itself). Handles are not internally synchronized.
#pragma once

#include "jot_arena.hpp"
#include "jot_cache.hpp"
#include "jot_hybrid_verify.hpp"
#include "jot_ir.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_tcb.hpp"
#include "jot_x64_encoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jot {

// ---- @type layouts of the stdlib units (bound to the verified IrContract element sizes at load) ----------------
struct VecHdrU64 {
    uint64_t len = 0;
    uint64_t cap = 0;
};
struct RingHdrU64 {
    uint64_t head = 0;
    uint64_t tail = 0;
};
struct HashSlotU64 {
    uint64_t state = 0;  // 0 = Empty, 1 = Occupied, 2 = Tombstone
    uint64_t key = 0;
    uint64_t val = 0;
};
static_assert(sizeof(VecHdrU64) == 16 && alignof(VecHdrU64) == 8);
static_assert(sizeof(RingHdrU64) == 16 && alignof(RingHdrU64) == 8);
static_assert(sizeof(HashSlotU64) == 24 && alignof(HashSlotU64) == 8);

enum class StdlibId : uint8_t { Vec = 0, Str = 1, HashMap = 2, RingBuf = 3, Sort = 4, RadixSort = 5 };
// The Phase 2.3 containers (StdlibKernels::units, ids 0..4). The radix sort (Opt-C2) is loaded beside them.
inline constexpr size_t kStdlibUnits = 5;

struct StdlibUnitSpec {
    StdlibId id;
    std::string_view file;
    std::string_view label;
    std::string_view params;  // expected @axiom parameter names, comma separated (bound at load)
};
inline constexpr std::array<StdlibUnitSpec, kStdlibUnits> kStdlibSpecs{{
    {StdlibId::Vec, "vec_push_filter_u64.jots", "Vec<u64>", "Cap,Hdr,Data,N,In,min_val"},
    {StdlibId::Str, "str_utf8_search.jots", "Str (UTF-8 search)", "HayLen,Hay,NeedLen,Need"},
    {StdlibId::HashMap, "hashmap_u64.jots", "HashMap<u64,u64>", "Cap,Table,N,Keys,Vals,mode"},
    {StdlibId::RingBuf, "ringbuf_u64.jots", "RingBuf<u64>", "Cap,Hdr,Buf,N,Items,mode"},
    {StdlibId::Sort, "sort_shell_u64.jots", "Sort<u64> (Shell)", "N,A"},
}};
inline constexpr StdlibUnitSpec kRadixSortSpec{StdlibId::RadixSort, "sort_radix_u64.jots", "RadixSort<u64> (LSD)", "N,A,Tmp,Hist"};

// Container limits (the units' own req proof.size / arena.reserve_va bounds).
inline constexpr uint64_t kVecMaxCap = 32768;          // Data: max_bytes = 262144
inline constexpr uint64_t kHashMaxCap = 65536;         // Table: max_bytes = 1572864
inline constexpr uint64_t kRingMaxCap = 32768;         // Buf: max_bytes = 262144
inline constexpr uint64_t kSortMaxN = 4096;            // A: N <= 4096
inline constexpr uint64_t kRadixMaxN = 65536;          // A, Tmp: N <= 65536, max_bytes = 524288
inline constexpr uint64_t kRadixBuckets = 256;         // Hist: max_bytes = 2048
inline constexpr uint64_t kStrInvalid = ~uint64_t(0) - 1;
inline constexpr uint64_t kStrNotFound = ~uint64_t(0);
inline constexpr uint64_t kHashMiss = ~uint64_t(0);

struct StdlibUnit {
    StdlibUnitSpec spec{};
    std::filesystem::path path;
    UnitIR ir;
    Digest merkle{};
    IrContract contract;
    CompiledKernel kernel;
    std::vector<FunctionSpan> fn_spans;
    VerificationCertificate cert;
    HybridVerifyReport hybrid;
    bool cache_hit = false;
    ExecutableUnit exe;
    double compile_us = 0, certify_us = 0, hybrid_us = 0, load_us = 0;

    std::expected<uint64_t, std::string> call(std::span<const GenericArg> args) const {
        auto r = ffi_call_wave_generic(exe, contract, args);
        if (!r) return std::unexpected(r.error());
        return r->gpr_bits;
    }
};

namespace stdlib_detail {

inline double us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

inline std::expected<std::string, std::string> read_text(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return std::unexpected(std::format("cannot open {}", p.string()));
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Binds a unit's contract / certificate / hybrid report to its code bytes and maps it W^X; "" on success.
inline std::string finish_unit(StdlibUnit& u) {
    const std::string_view file = u.spec.file;
    std::string names;
    for (const auto& p : u.contract.params) names += (names.empty() ? "" : ",") + p.name;
    if (names != u.spec.params) return std::format("{}: parameters ({}) != expected ({})", file, names, u.spec.params);
    if (u.contract.ir_hash != u.merkle || u.merkle != merkle_root(u.ir)) return std::format("{}: IrContract is not derived from this IR", file);
    // ir_hash alone does not bind the remaining fields: the contract_mac (HMAC minted only by verify_ir in this
    // process) must authenticate every field the gate trusts, and those fields must equal a fresh verify_ir() of
    // exactly this IR (an adopted copy with stripped borrow / arena / pow2 preconditions is refused).
    if (!ct_memeq(compute_contract_mac(u.contract), u.contract.contract_mac)) {
        return std::format("{}: IrContract MAC does not authenticate its fields (edited contract)", file);
    }
    if (const IrCheckResult fresh = verify_ir(u.ir); !fresh.ok || !same_contract(fresh.contract, u.contract)) {
        return std::format("{}: IrContract differs from the verify_ir() contract of this IR", file);
    }
    if (!u.cert.verified || u.cert.sha256_ir != u.merkle || u.cert.sha256_code != sha256(u.kernel.code)) {
        return std::format("{}: Minimal TCB certificate is not VERIFIED for this IR / code", file);
    }
    const HybridVerifyReport& h = u.hybrid;
    if (!h.verified || !hybrid_report_intact(h) || h.sha256_ir != u.merkle || h.sha256_code != u.cert.sha256_code ||
        h.cert_digest != u.cert.cert_digest) {
        return std::format("{}: hybrid verifier (JOT-HYBRID/7) verdict is not VERIFIED for exactly this IR / code / certificate", file);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto exe = ExecutableUnit::load(u.kernel.code, u.cert, u.kernel.abi, std::max<uint32_t>(32, u.contract.min_align));
    if (!exe) return std::format("{}: W^X load: {}", file, exe.error());
    u.exe = std::move(*exe);
    u.load_us = us_since(t0);
    return {};
}

inline std::expected<StdlibUnit, std::string> build_unit(const StdlibUnitSpec& spec, const std::filesystem::path& dir, ProofCache* cache) {
    using clock = std::chrono::steady_clock;
    StdlibUnit u;
    u.spec = spec;
    u.path = dir / spec.file;
    auto src = read_text(u.path);
    if (!src) return std::unexpected(src.error());
    auto t0 = clock::now();
    auto ir = parse_jots(*src);
    if (!ir) return std::unexpected(std::format("{}: parse error: {}", spec.file, ir.error().str()));
    u.ir = std::move(*ir);
    u.merkle = merkle_root(u.ir);
    const IrCheckResult irc = verify_ir(u.ir);
    if (!irc.ok) return std::unexpected(std::format("{}: the Minimal TCB rejects the IR (verify_ir)", spec.file));
    u.contract = irc.contract;
    auto cu = compile_wave_unit(u.ir);
    if (!cu) return std::unexpected(std::format("{}: wave compiler: {}", spec.file, cu.error()));
    u.kernel = std::move(cu->kernel);
    u.fn_spans = std::move(cu->fn_spans);
    u.compile_us = us_since(t0);
    t0 = clock::now();
    u.cert = certify_unit(u.ir, u.kernel.code, u.fn_spans);
    u.certify_us = us_since(t0);
    if (!u.cert.verified) return std::unexpected(std::format("{}: Minimal TCB certificate REJECTED", spec.file));
    t0 = clock::now();
    bool served = false;
    if (cache) {
        // zero trust: a cached report is used only for exactly these code bytes under a fresh certificate of THIS IR
        if (auto e = cache->get(ProofCache::cache_key(u.merkle), u.merkle)) {
            const VerificationCertificate fresh = certify_unit(u.ir, e->code, u.fn_spans);
            if (fresh.verified && fresh.cert_digest == u.cert.cert_digest && e->code == u.kernel.code && e->hybrid.verified) {
                u.hybrid = std::move(e->hybrid);
                served = true;
            }
        }
    }
    if (!served) {
        u.hybrid = verify_hybrid(u.ir, u.kernel.code, u.cert);
        if (cache && u.hybrid.verified) {
            CacheEntry ce;
            ce.ir_root = u.merkle;
            ce.unit_name = u.kernel.unit_name;
            ce.template_name = u.kernel.template_name;
            ce.abi = uint32_t(u.kernel.abi);
            ce.code = u.kernel.code;
            ce.cert = u.cert;
            ce.hybrid = u.hybrid;
            for (const auto& pe : u.kernel.provenance) ce.provenance.push_back({pe.pc_offset, pe.layer2_op, pe.layer0_axiom, pe.asm_desc});
            (void)cache->put(std::move(ce));
        }
    }
    u.cache_hit = served;
    u.hybrid_us = us_since(t0);
    if (auto why = finish_unit(u); !why.empty()) return std::unexpected(why);
    return u;
}

// Region-argument view of read-only caller memory for a region_mut parameter that the unit provably leaves unchanged
// in the selected mode (hashmap Vals in modes 0 / 2, ringbuf Items in mode 0): the JOT-HYBRID/7 Tier 1 container
// oracle checks that every such byte is unchanged on every machine run, so no store ever reaches this memory.
template <class T>
inline GenericArg unmodified_mut(std::span<const T> s, uint32_t align) {
    return GenericArg::region_mut(const_cast<T*>(s.data()), s.size(), align);
}

}  // namespace stdlib_detail

// =====================================================================================
// StdlibKernels: compile + certify + hybrid-verify + W^X load all six units
// =====================================================================================
struct StdlibKernels {
    std::array<StdlibUnit, kStdlibUnits> units;
    StdlibUnit radix_sort;  // sort_radix_u64 (not loaded when adopt() was given no radix unit)

    const StdlibUnit& unit(StdlibId id) const { return id == StdlibId::RadixSort ? radix_sort : units[size_t(id)]; }

    // `dir` holds stdlib/*.jots. With a ProofCache, verified reports are served / stored under the JOT-CACHE/5 key.
    static std::expected<StdlibKernels, std::string> build(const std::filesystem::path& dir, ProofCache* cache = nullptr) {
        StdlibKernels k;
        for (size_t i = 0; i < kStdlibUnits; ++i) {
            auto u = stdlib_detail::build_unit(kStdlibSpecs[i], dir, cache);
            if (!u) return std::unexpected(u.error());
            k.units[i] = std::move(*u);
        }
        auto r = stdlib_detail::build_unit(kRadixSortSpec, dir, cache);
        if (!r) return std::unexpected(r.error());
        k.radix_sort = std::move(*r);
        return std::move(k).check_layouts();
    }

    // Adopts units that a caller already compiled, certified and hybrid-verified (e.g. jot bench's pipelines), in
    // kStdlibSpecs order: every binding (contract <- IR, certificate <- IR + code, hybrid report <- IR + code +
    // certificate) is re-checked before the unit is mapped W^X. Without a radix unit, JotRadixSortU64 refuses every call.
    static std::expected<StdlibKernels, std::string> adopt(std::array<StdlibUnit, kStdlibUnits>&& units,
                                                           std::optional<StdlibUnit> radix = std::nullopt) {
        StdlibKernels k;
        for (size_t i = 0; i < kStdlibUnits; ++i) {
            k.units[i] = std::move(units[i]);
            k.units[i].spec = kStdlibSpecs[i];
            if (auto why = stdlib_detail::finish_unit(k.units[i]); !why.empty()) return std::unexpected(why);
        }
        if (radix) {
            k.radix_sort = std::move(*radix);
            k.radix_sort.spec = kRadixSortSpec;
            if (auto why = stdlib_detail::finish_unit(k.radix_sort); !why.empty()) return std::unexpected(why);
        }
        return std::move(k).check_layouts();
    }

private:
    std::expected<StdlibKernels, std::string> check_layouts() && {
        StdlibKernels& k = *this;
        // the C++ layouts of the handles == the layout-verified @type element sizes of the contracts
        auto elem = [&](StdlibId id, size_t p) { return k.unit(id).contract.params[p].elem_size; };
        if (elem(StdlibId::Vec, 1) != sizeof(VecHdrU64) || elem(StdlibId::RingBuf, 1) != sizeof(RingHdrU64) ||
            elem(StdlibId::HashMap, 1) != sizeof(HashSlotU64)) {
            return std::unexpected(std::string("stdlib @type layouts do not match VecHdrU64 / RingHdrU64 / HashSlotU64"));
        }
        return std::move(k);
    }
};

// =====================================================================================
// JotVecU64
// =====================================================================================
class JotVecU64 {
public:
    // A vector of capacity `cap` (<= 32768) in the innermost scope of `arena`; Data reserves the unit's full
    // arena.reserve_va(max_bytes = 262144) VA window at 64-byte alignment.
    static std::expected<JotVecU64, std::string> create(ScopedVaArena& arena, const StdlibKernels& k, uint64_t cap) {
        if (cap == 0 || cap > kVecMaxCap) return std::unexpected(std::format("JotVecU64: capacity {} outside [1, {}]", cap, kVecMaxCap));
        JotVecU64 v;
        v.k_ = &k.unit(StdlibId::Vec);
        auto hdr = arena.alloc<VecHdrU64>(1, 8);
        if (!hdr) return std::unexpected(hdr.error());
        auto data = arena.alloc<uint64_t>(size_t(cap), 64, size_t(kVecMaxCap));
        if (!data) return std::unexpected(data.error());
        v.hdr_ = *hdr;
        v.data_ = *data;
        v.hdr_[0] = VecHdrU64{0, cap};
        return v;
    }

    // Appends every in[i] >= min_val while len < cap; returns the number appended.
    std::expected<uint64_t, std::string> push_filter(std::span<const uint64_t> in, uint64_t min_val) {
        const std::array<GenericArg, 6> args{GenericArg::u64(data_.count),     GenericArg::from_arena_mut(hdr_),
                                             GenericArg::from_arena_mut(data_), GenericArg::u64(in.size()),
                                             GenericArg::region(in.data(), in.size(), 8), GenericArg::u64(min_val)};
        return k_->call(args);
    }

    uint64_t len() const noexcept { return hdr_[0].len; }
    uint64_t cap() const noexcept { return hdr_[0].cap; }
    // The appended elements, clamped to the vector's capacity (a header len above Cap -- e.g. a saturated or
    // externally edited header -- never exposes elements past capacity or past the arena slice).
    std::span<const uint64_t> data() const noexcept {
        const uint64_t n = std::min({len(), cap(), uint64_t(data_.count)});
        return std::span<const uint64_t>(data_.ptr, size_t(n));
    }
    const ArenaSlice<VecHdrU64>& header_slice() const noexcept { return hdr_; }
    const ArenaSlice<uint64_t>& data_slice() const noexcept { return data_; }

private:
    const StdlibUnit* k_ = nullptr;
    ArenaSlice<VecHdrU64> hdr_;
    ArenaSlice<uint64_t> data_;
};

// =====================================================================================
// JotStr
// =====================================================================================
class JotStr {
public:
    // First byte offset of `needle` in `hay` when both are valid UTF-8 (0 for an empty needle); nullopt when valid
    // and not found; an error for invalid UTF-8 (utf8.invalid) or a gate rejection.
    static std::expected<std::optional<size_t>, std::string> find_utf8(const StdlibKernels& k, std::string_view hay,
                                                                       std::string_view needle) {
        // req region.disjoint(Hay, Need): a needle that is a view into the haystack is searched through a copy
        std::string own;
        const auto hb = reinterpret_cast<uintptr_t>(hay.data()), nb = reinterpret_cast<uintptr_t>(needle.data());
        if (!needle.empty() && !hay.empty() && nb < hb + hay.size() && hb < nb + needle.size()) {
            own.assign(needle);
            needle = own;
        }
        const std::array<GenericArg, 4> args{
            GenericArg::u64(hay.size()), GenericArg::region(reinterpret_cast<const uint8_t*>(hay.data()), hay.size(), 1),
            GenericArg::u64(needle.size()), GenericArg::region(reinterpret_cast<const uint8_t*>(needle.data()), needle.size(), 1)};
        auto r = k.unit(StdlibId::Str).call(args);
        if (!r) return std::unexpected(r.error());
        if (*r == kStrInvalid) return std::unexpected(std::string("utf8.invalid: haystack or needle is not well-formed UTF-8"));
        if (*r == kStrNotFound) return std::optional<size_t>{};
        return std::optional<size_t>{size_t(*r)};
    }
};

// =====================================================================================
// JotHashMapU64
// =====================================================================================
class JotHashMapU64 {
public:
    // A table of `cap` slots (a power of two <= 65536) reserving the unit's arena.reserve_va(max_bytes = 1572864)
    // VA window at 64-byte alignment. A non-power-of-two capacity is created as asked and rejected by the gate's
    // proof.pow2(Cap) check on every call (proof.pow2_violation).
    static std::expected<JotHashMapU64, std::string> create(ScopedVaArena& arena, const StdlibKernels& k, uint64_t cap) {
        if (cap == 0 || cap > kHashMaxCap) return std::unexpected(std::format("JotHashMapU64: capacity {} outside [1, {}]", cap, kHashMaxCap));
        JotHashMapU64 m;
        m.k_ = &k.unit(StdlibId::HashMap);
        auto t = arena.alloc<HashSlotU64>(size_t(cap), 64, size_t(kHashMaxCap));
        if (!t) return std::unexpected(t.error());
        m.table_ = *t;
        return m;
    }

    // Inserts / updates keys[i] -> vals[i] (later duplicates win); returns the number inserted or updated
    // (a new key is dropped when the table is full).
    std::expected<uint64_t, std::string> insert_batch(std::span<const uint64_t> keys, std::span<const uint64_t> vals) {
        if (vals.size() != keys.size()) return std::unexpected(std::string("JotHashMapU64::insert_batch: keys / vals length mismatch"));
        return run(keys, stdlib_detail::unmodified_mut(vals, 8), 0);
    }
    // out[i] = value of keys[i] or u64_max; returns the number found.
    std::expected<uint64_t, std::string> lookup_batch(std::span<const uint64_t> keys, std::span<uint64_t> out) {
        if (out.size() != keys.size()) return std::unexpected(std::string("JotHashMapU64::lookup_batch: keys / out length mismatch"));
        return run(keys, GenericArg::region_mut(out.data(), out.size(), 8), 1);
    }
    // Erases every keys[i] (tombstones); returns the number erased.
    std::expected<uint64_t, std::string> erase_batch(std::span<const uint64_t> keys) {
        if (scratch_.size() < keys.size()) scratch_.resize(keys.size());
        return run(keys, stdlib_detail::unmodified_mut(std::span<const uint64_t>(scratch_.data(), keys.size()), 8), 2);
    }

    uint64_t capacity() const noexcept { return table_.count; }
    std::span<const HashSlotU64> slots() const noexcept { return std::span<const HashSlotU64>(table_.ptr, table_.count); }
    const ArenaSlice<HashSlotU64>& table_slice() const noexcept { return table_; }

private:
    std::expected<uint64_t, std::string> run(std::span<const uint64_t> keys, GenericArg vals, uint64_t mode) {
        const std::array<GenericArg, 6> args{GenericArg::u64(table_.count), GenericArg::from_arena_mut(table_), GenericArg::u64(keys.size()),
                                             GenericArg::region(keys.data(), keys.size(), 8), vals, GenericArg::u64(mode)};
        return k_->call(args);
    }

    const StdlibUnit* k_ = nullptr;
    ArenaSlice<HashSlotU64> table_;
    std::vector<uint64_t> scratch_;
};

// =====================================================================================
// JotRingBufU64
// =====================================================================================
class JotRingBufU64 {
public:
    // A queue of `cap` slots (a power of two <= 32768); Buf reserves arena.reserve_va(max_bytes = 262144).
    static std::expected<JotRingBufU64, std::string> create(ScopedVaArena& arena, const StdlibKernels& k, uint64_t cap) {
        if (cap == 0 || cap > kRingMaxCap) return std::unexpected(std::format("JotRingBufU64: capacity {} outside [1, {}]", cap, kRingMaxCap));
        JotRingBufU64 q;
        q.k_ = &k.unit(StdlibId::RingBuf);
        auto hdr = arena.alloc<RingHdrU64>(1, 8);
        if (!hdr) return std::unexpected(hdr.error());
        auto buf = arena.alloc<uint64_t>(size_t(cap), 64, size_t(kRingMaxCap));
        if (!buf) return std::unexpected(buf.error());
        q.hdr_ = *hdr;
        q.buf_ = *buf;
        return q;
    }

    // Enqueues min(items.size(), free) items in order; returns the number enqueued.
    std::expected<uint64_t, std::string> enqueue_batch(std::span<const uint64_t> items) {
        return run(stdlib_detail::unmodified_mut(items, 8), items.size(), 0);
    }
    // Dequeues min(out.size(), len()) items into out[0..k); returns k.
    std::expected<uint64_t, std::string> dequeue_batch(std::span<uint64_t> out) {
        return run(GenericArg::region_mut(out.data(), out.size(), 8), out.size(), 1);
    }

    uint64_t len() const noexcept {
        const uint64_t used = hdr_[0].tail - hdr_[0].head;
        return used < buf_.count ? used : buf_.count;
    }
    uint64_t cap() const noexcept { return buf_.count; }
    const RingHdrU64& header() const noexcept { return hdr_[0]; }

private:
    std::expected<uint64_t, std::string> run(GenericArg items, size_t n, uint64_t mode) {
        const std::array<GenericArg, 6> args{GenericArg::u64(buf_.count), GenericArg::from_arena_mut(hdr_), GenericArg::from_arena_mut(buf_),
                                             GenericArg::u64(n), items, GenericArg::u64(mode)};
        return k_->call(args);
    }

    const StdlibUnit* k_ = nullptr;
    ArenaSlice<RingHdrU64> hdr_;
    ArenaSlice<uint64_t> buf_;
};

// =====================================================================================
// JotSortU64
// =====================================================================================
struct JotSortU64 {
    // Sorts slice[0..count) ascending in place (count <= 4096); returns the Shell-sort shift count.
    static std::expected<uint64_t, std::string> sort_in_place(const StdlibKernels& k, const ArenaSlice<uint64_t>& slice) {
        if (slice.count > kSortMaxN) return std::unexpected(std::format("JotSortU64: {} elements > req proof.size(N <= {})", slice.count, kSortMaxN));
        const std::array<GenericArg, 2> args{GenericArg::u64(slice.count), GenericArg::from_arena_mut(slice)};
        return k.unit(StdlibId::Sort).call(args);
    }
    // Plain (non-arena) memory: 64-byte aligned (req proof.align(A, 64)), at most 4096 elements.
    static std::expected<uint64_t, std::string> sort_in_place(const StdlibKernels& k, std::span<uint64_t> a) {
        if (a.size() > kSortMaxN) return std::unexpected(std::format("JotSortU64: {} elements > req proof.size(N <= {})", a.size(), kSortMaxN));
        const std::array<GenericArg, 2> args{GenericArg::u64(a.size()), GenericArg::region_mut(a.data(), a.size(), 64)};
        return k.unit(StdlibId::Sort).call(args);
    }
};

// =====================================================================================
// JotRadixSortU64
// =====================================================================================
class JotRadixSortU64 {
public:
    explicit JotRadixSortU64(const StdlibKernels& k) : k_(&k) {}

    // Sorts data[0..count) ascending (count <= 65536) and returns the number of radix passes executed: 0..8, one per byte
    // lane in which at least two keys differ. `data` must be a slice with the unit's arena.reserve_va(A, max_bytes =
    // 524288, align = 64) reservation, i.e. arena.alloc<uint64_t>(n, 64, kRadixMaxN). Tmp and Hist live in an ArenaScope
    // of `arena` that ends with the call: their memory is zeroed and reclaimed on every path.
    std::expected<uint64_t, std::string> sort_in_place(ScopedVaArena& arena, const ArenaSlice<uint64_t>& data) const {
        return sort_in_place(*k_, arena, data);
    }
    static std::expected<uint64_t, std::string> sort_in_place(const StdlibKernels& k, ScopedVaArena& arena, const ArenaSlice<uint64_t>& data) {
        const StdlibUnit& u = k.unit(StdlibId::RadixSort);
        if (!u.exe.loaded()) return std::unexpected(std::string("JotRadixSortU64: these StdlibKernels were adopted without the sort_radix_u64 unit"));
        if (data.count > kRadixMaxN) {
            return std::unexpected(std::format("JotRadixSortU64: {} elements > req proof.size(N <= {})", data.count, kRadixMaxN));
        }
        const ArenaScope scope = arena.enter_scope();
        const auto hist = arena.alloc<uint64_t>(size_t(kRadixBuckets), 64);
        if (!hist) return std::unexpected(hist.error());
        const auto tmp = arena.alloc<uint64_t>(data.count, 64, size_t(kRadixMaxN));
        if (!tmp) return std::unexpected(tmp.error());
        const std::array<GenericArg, 4> args{GenericArg::u64(data.count), GenericArg::from_arena_mut(data), GenericArg::from_arena_mut(*tmp),
                                             GenericArg::from_arena_mut(*hist)};
        return u.call(args);
    }

private:
    const StdlibKernels* k_;
};

}  // namespace jot
