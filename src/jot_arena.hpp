// jot_arena.hpp -- Phase 2.3 hardware-guarded virtual-address scoped arena (namespace jot)
//
//   ScopedVaArena   one contiguous VA reservation bracketed by two never-committed guard pages:
//                     [guard_lo: 1 page, no access | reserved VA: reserve_bytes | guard_hi: 1 page, no access]
//                   Windows: VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS) + on-demand VirtualAlloc(MEM_COMMIT,
//                   PAGE_READWRITE); Linux: mmap(PROT_NONE) + on-demand mprotect(PROT_READ | PROT_WRITE).
//                   Pages are committed monotonically and never inside the guard pages, so any access
//                   just below the base or at / past base + reserve_bytes faults in hardware.
//   ArenaScope      RAII lifetime: enter_scope() pushes (scope_gen, bump watermark); destruction invalidates
//                   scope_gen in the process-wide live registry, zeroes the released bytes up to the highest byte that
//                   was ever live (no cross-scope information leak) and rewinds the bump cursor to the watermark.
//   ArenaSlice<T>   { ptr, count, capacity, align, arena_id, scope_gen, va_max_bytes }: an allocation bound to
//                   the generation that was innermost when it was made (the arena's root generation at top
//                   level, valid until the arena itself is destroyed).
//   verify_live()   O(1) mutex-guarded check that (arena_id, scope_gen) names a live arena and an active,
//                   non-exited generation of it -- consumed by ffi_call_wave_generic (borrow.expired_scope).
//   verify_region_fast()  verify_live() + allocation-slot containment in one query. A per-thread 8-entry cache of
//                   allocation slots, each copied out of the registry under its mutex together with g_arena_epoch,
//                   answers repeated queries without locking. Every registry mutation bumps g_arena_epoch before it
//                   releases the mutex (hence before any page is zeroed, reused or unmapped), and a cached slot is
//                   consulted only while the epoch still equals the one it was read under: a cache hit returns
//                   exactly what the locked lookup would, and only successful lookups are ever cached.
//
// The arena object itself is single-owner (not internally synchronized); only the live registry is shared
// across threads. This header never includes jot_runtime_win64.hpp: GenericArg converts from the
// ArenaArgDesc that ArenaSlice<T>::as_shared_arg() / as_exclusive_arg() return (GenericArg::from_arena_desc).
#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace jot {

inline constexpr size_t kArenaMinReserve = 4096;
inline constexpr size_t kArenaMaxReserve = size_t(1) << 30;
inline constexpr size_t kArenaMaxAlign = 4096;

// Region-argument view of an arena slice, convertible to GenericArg (jot_runtime_win64.hpp) without this
// header depending on the runtime: any type G with `static G from_arena_desc(const ArenaArgDesc&)`.
struct ArenaArgDesc {
    bool exclusive = false;   // true: RegionMut (exclusive borrow), false: RegionRO (shared borrow)
    uint64_t raw = 0;         // element pointer address
    size_t elem_size = 0;
    size_t count = 0;
    uint32_t align = 1;
    uint64_t arena_id = 0;
    uint64_t scope_gen = 0;
    size_t va_max_bytes = 0;

    template <class G>
        requires requires(const ArenaArgDesc& d) {
            { G::from_arena_desc(d) } -> std::same_as<G>;
        }
    operator G() const {
        return G::from_arena_desc(*this);
    }
};

template <class T>
struct ArenaSlice {
    T* ptr = nullptr;
    size_t count = 0;          // live elements (zero-initialized when allocated / grown)
    size_t capacity = 0;       // elements the VA reservation holds (va_max_bytes / sizeof(T))
    uint32_t align = 1;        // allocation alignment (power of two)
    uint64_t arena_id = 0;     // owning ScopedVaArena (0: not arena-backed)
    uint64_t scope_gen = 0;    // generation the slice is bound to
    size_t va_max_bytes = 0;   // reserved VA bytes from ptr (in-place growth limit)

    T* data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
    bool empty() const noexcept { return count == 0; }
    size_t size_bytes() const noexcept { return count * sizeof(T); }
    T& operator[](size_t i) const noexcept { return ptr[i]; }
    T* begin() const noexcept { return ptr; }
    T* end() const noexcept { return ptr + count; }
    std::span<T> span() const noexcept { return std::span<T>(ptr, count); }

    ArenaArgDesc as_shared_arg() const noexcept { return desc(false); }
    ArenaArgDesc as_exclusive_arg() const noexcept { return desc(true); }

private:
    ArenaArgDesc desc(bool exclusive) const noexcept {
        return ArenaArgDesc{exclusive, uint64_t(reinterpret_cast<uintptr_t>(ptr)), sizeof(T), count, align, arena_id, scope_gen,
                            va_max_bytes};
    }
};

namespace arena_detail {

// One bump allocation of an arena: [off, off + va_bytes) is its reserved VA slot (no other allocation ever
// overlaps it), [off, off + live_bytes) the committed, zero-initialized-then-live prefix (monotonic: grows
// with grow_slice, never shrinks while the allocation exists), gen the generation it is bound to.
struct AllocRecord {
    size_t off = 0;
    size_t va_bytes = 0;
    size_t live_bytes = 0;
    uint64_t gen = 0;
};

// Version of the process-wide live registry: bumped (release) while the registry mutex is held by EVERY mutation
// (arena creation / destruction, scope entry / exit, allocation, growth). Readers that observe an unchanged epoch
// (acquire) observe a registry that no completed mutation has touched. Starts at 1: epoch 0 is never current.
alignas(64) inline constinit std::atomic<uint64_t> g_arena_epoch{1};

// Declared right after the registry lock_guard: bumps the epoch on every exit path (exceptions included), before
// the mutex is released.
struct EpochBump {
    EpochBump() = default;
    EpochBump(const EpochBump&) = delete;
    EpochBump& operator=(const EpochBump&) = delete;
    ~EpochBump() { g_arena_epoch.fetch_add(1, std::memory_order_release); }
};

// One live allocation slot as the registry recorded it: absolute base address, committed live extent, reserved VA.
// (RegionSlot / RegionCache are plain aggregates without member initializers: MSVC 14.38 rejects constinit on a
// thread_local that holds an array of a class with them; always value-initialize with {}.)
struct RegionSlot {
    uint64_t arena_id;
    uint64_t scope_gen;
    uintptr_t base;
    size_t live_bytes;
    size_t va_reserved_bytes;

    // [addr, addr + len) lies inside the live extent of this slot. The slot owns [base, base + va_reserved_bytes)
    // plus its own first address (an empty slot): base + va_reserved_bytes already belongs to whatever follows.
    bool holds(uintptr_t addr, size_t len) const noexcept {
        const size_t rel = size_t(addr - base);  // addr < base wraps to a huge value and fails the first test
        return (rel < va_reserved_bytes || rel == 0) && rel <= live_bytes && len <= live_bytes - rel;
    }
    size_t va_remaining(uintptr_t addr) const noexcept { return va_reserved_bytes - size_t(addr - base); }
};

// Per-thread slots verified under the registry mutex while g_arena_epoch was `epoch` (one epoch for all entries:
// the first lookup under a newer epoch discards them all). Trivially destructible, so it is never torn down early.
struct RegionCache {
    static constexpr uint32_t kEntries = 8;
    uint64_t epoch;
    uint32_t used;
    uint32_t next;
    RegionSlot slot[kEntries];

    void remember(uint64_t e, const RegionSlot& s) noexcept {
        if (epoch != e) {
            epoch = e;
            used = next = 0;
        }
        slot[next] = s;
        next = (next + 1) % kEntries;
        if (used < kEntries) ++used;
    }
};
inline constinit thread_local RegionCache t_region_cache{};

// Process-wide live state of every arena: whether it is alive, which generations are active (the root
// generation plus the stack of entered, not yet exited scopes), its VA reservation [base, base + reserve)
// and every live allocation slot (sorted by offset: the bump cursor is monotonic between scope rewinds).
struct LiveArenaState {
    bool alive = false;
    std::vector<uint64_t> active_generations;
    uintptr_t base = 0;
    size_t reserve = 0;
    std::vector<AllocRecord> allocs;

    // The allocation slot bound to `gen` whose reserved VA holds offset `off` (an empty slot holds only its own
    // offset; several empty slots may share one offset with the next slot); nullptr: none.
    AllocRecord* slot_at(size_t off, uint64_t gen) noexcept {
        auto it = std::upper_bound(allocs.begin(), allocs.end(), off, [](size_t o, const AllocRecord& r) { return o < r.off; });
        while (it != allocs.begin()) {
            --it;
            const bool holds = off - it->off < it->va_bytes || off == it->off;
            if (!holds) return nullptr;
            if (it->gen == gen) return &*it;
            if (it->off != off) return nullptr;
        }
        return nullptr;
    }
};

class Registry {
public:
    void add_arena(uint64_t id, uint64_t root_gen, uintptr_t base, size_t reserve) {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        LiveArenaState& s = arenas_[id];
        s.alive = true;
        s.active_generations.assign(1, root_gen);
        s.base = base;
        s.reserve = reserve;
        s.allocs.clear();
        gen_owner_[root_gen] = id;
    }
    // Records a new allocation slot (its offset is >= every recorded slot's end). May throw (bad_alloc).
    void add_alloc(uint64_t id, const AllocRecord& r) {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        auto it = arenas_.find(id);
        if (it == arenas_.end() || !it->second.alive) return;
        it->second.allocs.push_back(r);
    }
    // Drops every allocation slot at or above the rewound bump cursor `watermark`.
    void release_allocs(uint64_t id, size_t watermark) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        auto it = arenas_.find(id);
        if (it == arenas_.end()) return;
        auto& v = it->second.allocs;
        while (!v.empty() && v.back().off >= watermark) v.pop_back();
    }
    // The allocation slot that starts exactly at `off` and is bound to `gen` (copied out; false: none).
    bool alloc_at(uint64_t id, size_t off, uint64_t gen, AllocRecord& out) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = arenas_.find(id);
        if (it == arenas_.end() || !it->second.alive) return false;
        const AllocRecord* r = it->second.slot_at(off, gen);
        if (r == nullptr || r->off != off) return false;
        out = *r;
        return true;
    }
    // Raises the live extent of the slot at `off` bound to `gen` to at least `live_bytes` (never past its VA).
    void set_live(uint64_t id, size_t off, uint64_t gen, size_t live_bytes) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        auto it = arenas_.find(id);
        if (it == arenas_.end()) return;
        AllocRecord* r = it->second.slot_at(off, gen);
        if (r == nullptr || r->off != off || live_bytes > r->va_bytes) return;
        if (live_bytes > r->live_bytes) r->live_bytes = live_bytes;
    }
    // [addr, addr + len) lies inside the live (committed) extent of one allocation slot of arena `id` that is
    // bound to the active generation `gen`; reports that slot and the epoch it was read under.
    bool region(uint64_t id, uint64_t gen, uintptr_t addr, size_t len, RegionSlot& out, uint64_t& epoch) {
        std::lock_guard<std::mutex> lock(mu_);
        auto g = gen_owner_.find(gen);
        if (g == gen_owner_.end() || g->second != id) return false;
        auto a = arenas_.find(id);
        if (a == arenas_.end() || !a->second.alive) return false;
        LiveArenaState& s = a->second;
        if (addr < s.base || addr - s.base >= s.reserve) return false;
        const size_t off = size_t(addr - s.base);
        const AllocRecord* r = s.slot_at(off, gen);
        if (r == nullptr) return false;
        const RegionSlot s_out{id, gen, s.base + r->off, r->live_bytes, r->va_bytes};
        if (!s_out.holds(addr, len)) return false;
        out = s_out;
        epoch = g_arena_epoch.load(std::memory_order_relaxed);  // stable: every bump needs mu_
        return true;
    }
    void push_generation(uint64_t id, uint64_t gen) {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        auto it = arenas_.find(id);
        if (it == arenas_.end() || !it->second.alive) return;
        it->second.active_generations.push_back(gen);
        gen_owner_[gen] = id;
    }
    void drop_generation(uint64_t id, uint64_t gen) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        gen_owner_.erase(gen);
        if (auto it = arenas_.find(id); it != arenas_.end()) {
            auto& v = it->second.active_generations;
            for (size_t i = v.size(); i-- > 0;) {
                if (v[i] == gen) {
                    v.erase(v.begin() + std::ptrdiff_t(i));
                    break;
                }
            }
        }
    }
    void kill_arena(uint64_t id) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        const EpochBump bump;
        auto it = arenas_.find(id);
        if (it == arenas_.end()) return;
        it->second.alive = false;
        for (uint64_t g : it->second.active_generations) gen_owner_.erase(g);
        arenas_.erase(it);  // ids are never reused: absence == dead
    }
    bool live(uint64_t id, uint64_t gen) {
        std::lock_guard<std::mutex> lock(mu_);
        auto g = gen_owner_.find(gen);
        if (g == gen_owner_.end() || g->second != id) return false;
        auto a = arenas_.find(id);
        return a != arenas_.end() && a->second.alive;
    }

private:
    std::mutex mu_;
    std::unordered_map<uint64_t, LiveArenaState> arenas_;
    std::unordered_map<uint64_t, uint64_t> gen_owner_;  // active generation -> owning arena id
};

inline Registry& registry() {
    static Registry r;
    return r;
}

inline uint64_t next_arena_id() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

inline uint64_t next_generation() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

inline size_t os_page_size() {
#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return si.dwPageSize ? size_t(si.dwPageSize) : 4096;
#else
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? size_t(p) : 4096;
#endif
}

// Shared arena state: owned by the ScopedVaArena (and kept addressable by live ArenaScopes, so moving the
// arena or destroying it before a scope never leaves a dangling pointer).
struct Impl {
    struct Frame {
        uint64_t gen = 0;
        size_t watermark = 0;
    };
    uint64_t id = 0;
    uint64_t root_gen = 0;
    std::byte* mapping = nullptr;  // guard_lo
    std::byte* base = nullptr;     // mapping + page
    size_t page = 0;
    size_t reserve = 0;            // page multiple
    size_t total = 0;              // reserve + 2 * page
    size_t committed = 0;          // bytes from base committed read/write (page multiple, monotonic)
    size_t cursor = 0;             // bump offset from base
    size_t live_end = 0;           // <= cursor: no slice was ever live at or past it since those bytes were last zeroed
    bool released = true;
    std::vector<Frame> scopes;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl() { release(); }

    uint64_t current_gen() const noexcept { return scopes.empty() ? root_gen : scopes.back().gen; }

    // Commits [committed, round_up(end, page)) read/write; never reaches guard_hi (end <= reserve).
    bool commit_to(size_t end) noexcept {
        if (end <= committed) return true;
        if (end > reserve) return false;
        const size_t want = ((end + page - 1) / page) * page;
        std::byte* at = base + committed;
        const size_t delta = want - committed;
#ifdef _WIN32
        if (VirtualAlloc(at, delta, MEM_COMMIT, PAGE_READWRITE) == nullptr) return false;
#else
        if (mprotect(at, delta, PROT_READ | PROT_WRITE) != 0) return false;
#endif
        committed = want;
        return true;
    }

    // Zeroes the committed part of [from, to).
    void zero_committed(size_t from, size_t to) noexcept {
        to = to < committed ? to : committed;
        if (from < to) std::memset(base + from, 0, to - from);
    }

    void release() noexcept {
        if (released) return;
        released = true;
        registry().kill_arena(id);
        scopes.clear();
#ifdef _WIN32
        VirtualFree(mapping, 0, MEM_RELEASE);
#else
        munmap(mapping, total);
#endif
        mapping = base = nullptr;
        committed = cursor = live_end = 0;
    }
};

}  // namespace arena_detail

class ScopedVaArena;

// RAII scope: see header comment. Non-copyable; movable (the moved-from scope is inert).
class ArenaScope {
public:
    ArenaScope() = default;
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
    ArenaScope(ArenaScope&& o) noexcept : impl_(std::move(o.impl_)), gen_(std::exchange(o.gen_, 0)) {}
    ArenaScope& operator=(ArenaScope&& o) noexcept {
        if (this != &o) {
            exit();
            impl_ = std::move(o.impl_);
            gen_ = std::exchange(o.gen_, 0);
        }
        return *this;
    }
    ~ArenaScope() { exit(); }

    uint64_t generation() const noexcept { return gen_; }
    bool active() const noexcept {
        if (!impl_ || impl_->released || gen_ == 0) return false;
        for (const auto& f : impl_->scopes) {
            if (f.gen == gen_) return true;
        }
        return false;
    }

    // Exits the scope now (idempotent). Exiting an outer scope also exits every scope nested in it.
    void exit() noexcept {
        if (!impl_) return;
        const std::shared_ptr<arena_detail::Impl> impl = std::move(impl_);
        const uint64_t gen = std::exchange(gen_, 0);
        if (impl->released || gen == 0) return;
        auto& st = impl->scopes;
        size_t k = st.size();
        while (k > 0 && st[k - 1].gen != gen) --k;
        if (k == 0) return;  // already exited (an enclosing scope exited first)
        const size_t watermark = st[k - 1].watermark;
        for (size_t i = st.size(); i-- > k - 1;) arena_detail::registry().drop_generation(impl->id, st[i].gen);
        arena_detail::registry().release_allocs(impl->id, watermark);
        st.resize(k - 1);
        // bytes reserved for growth but never live were never handed out: only [watermark, live_end) holds released data
        impl->zero_committed(watermark, impl->live_end);
        impl->live_end = std::min(impl->live_end, watermark);
        impl->cursor = watermark;
    }

private:
    friend class ScopedVaArena;
    ArenaScope(std::shared_ptr<arena_detail::Impl> impl, uint64_t gen) noexcept : impl_(std::move(impl)), gen_(gen) {}

    std::shared_ptr<arena_detail::Impl> impl_;
    uint64_t gen_ = 0;
};

class ScopedVaArena {
public:
    ScopedVaArena() = default;
    ScopedVaArena(const ScopedVaArena&) = delete;
    ScopedVaArena& operator=(const ScopedVaArena&) = delete;
    ScopedVaArena(ScopedVaArena&&) noexcept = default;
    ScopedVaArena& operator=(ScopedVaArena&& o) noexcept {
        if (this != &o) {
            destroy();
            impl_ = std::move(o.impl_);
        }
        return *this;
    }
    ~ScopedVaArena() { destroy(); }

    static std::expected<ScopedVaArena, std::string> reserve(size_t reserve_bytes) {
        if (reserve_bytes < kArenaMinReserve || reserve_bytes > kArenaMaxReserve) {
            return std::unexpected(std::format("arena.reserve_va: {} bytes outside [{}, {}]", reserve_bytes, kArenaMinReserve,
                                               kArenaMaxReserve));
        }
        auto impl = std::make_shared<arena_detail::Impl>();
        impl->page = arena_detail::os_page_size();
        impl->reserve = ((reserve_bytes + impl->page - 1) / impl->page) * impl->page;
        impl->total = impl->reserve + 2 * impl->page;
#ifdef _WIN32
        void* m = VirtualAlloc(nullptr, impl->total, MEM_RESERVE, PAGE_NOACCESS);
        if (m == nullptr) return std::unexpected(std::format("arena.reserve_va: VirtualAlloc(MEM_RESERVE) failed ({})", GetLastError()));
#else
        void* m = mmap(nullptr, impl->total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return std::unexpected(std::string("arena.reserve_va: mmap(PROT_NONE) failed"));
#endif
        impl->mapping = static_cast<std::byte*>(m);
        impl->base = impl->mapping + impl->page;
        impl->released = false;
        impl->id = arena_detail::next_arena_id();
        impl->root_gen = arena_detail::next_generation();
        try {
            arena_detail::registry().add_arena(impl->id, impl->root_gen, reinterpret_cast<uintptr_t>(impl->base), impl->reserve);
        } catch (...) {
            return std::unexpected(std::string("arena.reserve_va: live registry insertion failed"));
        }
        ScopedVaArena a;
        a.impl_ = std::move(impl);
        return a;
    }

    // (arena_id, scope_gen) names a live arena and one of its active generations.
    static bool verify_live(uint64_t arena_id, uint64_t scope_gen) noexcept {
        if (arena_id == 0 || scope_gen == 0) return false;
        try {
            return arena_detail::registry().live(arena_id, scope_gen);
        } catch (...) {
            return false;
        }
    }

    // verify_live(arena_id, scope_gen) AND [addr, addr + byte_len) lies inside [base, base + reserve_bytes) of that
    // arena, within the committed live extent of one allocation slot bound to scope_gen. On success returns the
    // reserved VA bytes actually available from addr to the end of that slot (the trusted bound for va_max_bytes);
    // nullopt otherwise.
    static std::optional<size_t> verify_region(uint64_t arena_id, uint64_t scope_gen, uintptr_t addr, size_t byte_len) noexcept {
        size_t avail = 0;
        if (!verify_region_fast(arena_id, scope_gen, addr, byte_len, avail)) return std::nullopt;
        return avail;
    }

    // verify_region() as one query: no lock when this thread already verified the slot under the current epoch,
    // one locked lookup otherwise. False (out_va_remaining untouched) covers an expired scope as well as a range
    // outside the allocation: verify_live() tells them apart.
    static bool verify_region_fast(uint64_t arena_id, uint64_t scope_gen, uintptr_t addr, size_t byte_len,
                                   size_t& out_va_remaining) noexcept {
        const uint64_t now = arena_detail::g_arena_epoch.load(std::memory_order_acquire);
        const arena_detail::RegionCache& c = arena_detail::t_region_cache;
        if (c.epoch == now) {
            for (uint32_t i = 0; i < c.used; ++i) {
                const arena_detail::RegionSlot& s = c.slot[i];
                if (s.arena_id == arena_id && s.scope_gen == scope_gen && s.holds(addr, byte_len)) {
                    out_va_remaining = s.va_remaining(addr);
                    return true;
                }
            }
        }
        return verify_region_locked(arena_id, scope_gen, addr, byte_len, out_va_remaining);
    }

    bool valid() const noexcept { return impl_ && !impl_->released; }
    explicit operator bool() const noexcept { return valid(); }
    uint64_t id() const noexcept { return valid() ? impl_->id : 0; }
    uint64_t root_generation() const noexcept { return valid() ? impl_->root_gen : 0; }
    uint64_t current_generation() const noexcept { return valid() ? impl_->current_gen() : 0; }
    size_t scope_depth() const noexcept { return valid() ? impl_->scopes.size() : 0; }
    size_t page_size() const noexcept { return valid() ? impl_->page : 0; }
    size_t reserved_bytes() const noexcept { return valid() ? impl_->reserve : 0; }
    size_t committed_bytes() const noexcept { return valid() ? impl_->committed : 0; }
    size_t used_bytes() const noexcept { return valid() ? impl_->cursor : 0; }
    std::byte* base() const noexcept { return valid() ? impl_->base : nullptr; }
    std::byte* guard_lo() const noexcept { return valid() ? impl_->mapping : nullptr; }
    std::byte* guard_hi() const noexcept { return valid() ? impl_->base + impl_->reserve : nullptr; }

    // Pushes a new generation and the current bump watermark. Inert (generation 0) on an invalid arena.
    ArenaScope enter_scope() {
        if (!valid()) return ArenaScope();
        const uint64_t gen = arena_detail::next_generation();
        impl_->scopes.push_back({gen, impl_->cursor});
        try {
            arena_detail::registry().push_generation(impl_->id, gen);
        } catch (...) {
            impl_->scopes.pop_back();
            throw;
        }
        return ArenaScope(impl_, gen);
    }

    // Bump-allocates `count` zeroed elements in the innermost active scope (root generation at top level).
    // va_reserve_cap (elements, >= count, 0 = count) reserves VA for in-place growth: only count * sizeof(T)
    // bytes are committed now; grow_slice() commits the rest at the same base pointer.
    template <class T>
    std::expected<ArenaSlice<T>, std::string> alloc(size_t count, size_t align = alignof(T), size_t va_reserve_cap = 0) {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                      "ScopedVaArena never runs constructors / destructors: T must be trivially copyable and destructible");
        static_assert(sizeof(T) > 0);
        if (!valid()) return std::unexpected(std::string("arena.alloc: arena is moved-from or destroyed"));
        if (align == 0 || (align & (align - 1)) != 0 || align < alignof(T) || align > kArenaMaxAlign) {
            return std::unexpected(std::format("arena.alloc: alignment {} must be a power of two in [{}, {}]", align, alignof(T),
                                               kArenaMaxAlign));
        }
        const size_t cap = va_reserve_cap == 0 ? count : va_reserve_cap;
        if (cap < count) return std::unexpected(std::format("arena.alloc: va_reserve_cap {} < count {}", cap, count));
        if (cap > kArenaMaxReserve / sizeof(T)) {
            return std::unexpected(std::format("arena.alloc: {} x {} bytes overflows the arena", cap, sizeof(T)));
        }
        arena_detail::Impl& a = *impl_;
        const size_t bytes = count * sizeof(T), va_bytes = cap * sizeof(T);
        const size_t off = (a.cursor + (align - 1)) & ~(align - 1);
        if (off < a.cursor || off > a.reserve || va_bytes > a.reserve - off) {
            return std::unexpected(std::format("arena.alloc: {} bytes at offset {} exceed the {}-byte reservation", va_bytes, off,
                                               a.reserve));
        }
        if (!a.commit_to(off + bytes)) {
            return std::unexpected(std::format("arena.alloc: committing {} bytes failed", off + bytes));
        }
        a.zero_committed(off, off + bytes);  // the rest of the slot is zeroed by grow_slice() when it becomes live
        try {
            arena_detail::registry().add_alloc(a.id, arena_detail::AllocRecord{off, va_bytes, bytes, a.current_gen()});
        } catch (...) {
            return std::unexpected(std::string("arena.alloc: live registry insertion failed"));
        }
        a.cursor = off + va_bytes;
        a.live_end = std::max(a.live_end, off + bytes);
        ArenaSlice<T> s;
        s.ptr = reinterpret_cast<T*>(a.base + off);
        s.count = count;
        s.capacity = cap;
        s.align = uint32_t(align);
        s.arena_id = a.id;
        s.scope_gen = a.current_gen();
        s.va_max_bytes = va_bytes;
        return s;
    }

    // Grows `s` in place to new_count (<= s.capacity) elements at the same base pointer: commits the
    // additional pages and zeroes the new elements. The slice must be live, belong to this arena and describe
    // exactly one recorded allocation slot (its own reserved VA: growth never reaches a neighboring allocation).
    // Only bytes past the slot's live high-water mark are zeroed, so growing a stale copy of a slice never
    // overwrites elements that another copy already grew and wrote.
    template <class T>
    std::expected<void, std::string> grow_slice(ArenaSlice<T>& s, size_t new_count) {
        if (!valid()) return std::unexpected(std::string("arena.grow: arena is moved-from or destroyed"));
        arena_detail::Impl& a = *impl_;
        if (s.arena_id != a.id || !verify_live(s.arena_id, s.scope_gen)) {
            return std::unexpected(std::string("borrow.expired_scope: arena.grow on a slice of an exited scope or another arena"));
        }
        const uintptr_t p = reinterpret_cast<uintptr_t>(s.ptr), b = reinterpret_cast<uintptr_t>(a.base);
        if (p < b || p - b > a.cursor || s.va_max_bytes > a.cursor - (p - b) || s.va_max_bytes % sizeof(T) != 0 ||
            s.capacity != s.va_max_bytes / sizeof(T) || s.count > s.capacity) {
            return std::unexpected(std::string("arena.grow: slice metadata does not describe a reservation of this arena"));
        }
        const size_t off = size_t(p - b);
        arena_detail::AllocRecord rec;
        bool found = false;
        try {
            found = arena_detail::registry().alloc_at(a.id, off, s.scope_gen, rec);
        } catch (...) {
            found = false;
        }
        if (!found || s.va_max_bytes != rec.va_bytes) {
            return std::unexpected(std::string("arena.grow: slice capacity does not match its own reserved allocation slot"));
        }
        if (new_count < s.count) return std::unexpected(std::format("arena.grow: cannot shrink {} -> {}", s.count, new_count));
        if (new_count > s.capacity) {
            return std::unexpected(std::format("arena.grow: {} elements exceed the reserved VA capacity {}", new_count, s.capacity));
        }
        const size_t new_bytes = new_count * sizeof(T);
        if (!a.commit_to(off + new_bytes)) return std::unexpected(std::string("arena.grow: commit failed"));
        const size_t keep = std::max(s.count * sizeof(T), rec.live_bytes);
        if (new_bytes > keep) std::memset(a.base + off + keep, 0, new_bytes - keep);
        arena_detail::registry().set_live(a.id, off, s.scope_gen, new_bytes);
        a.live_end = std::max(a.live_end, off + new_bytes);
        s.count = new_count;
        return {};
    }

private:
    // Cache miss or registry changed: the authoritative lookup, remembered for this thread when it succeeds.
    static bool verify_region_locked(uint64_t arena_id, uint64_t scope_gen, uintptr_t addr, size_t byte_len,
                                     size_t& out_va_remaining) noexcept {
        if (arena_id == 0 || scope_gen == 0) return false;
        try {
            arena_detail::RegionSlot s{};
            uint64_t epoch = 0;
            if (!arena_detail::registry().region(arena_id, scope_gen, addr, byte_len, s, epoch)) return false;
            arena_detail::t_region_cache.remember(epoch, s);
            out_va_remaining = s.va_remaining(addr);
            return true;
        } catch (...) {
            return false;
        }
    }

    void destroy() noexcept {
        if (impl_) impl_->release();
        impl_.reset();
    }

    std::shared_ptr<arena_detail::Impl> impl_;
};

}  // namespace jot
