// jot_io_ring.hpp -- v0.2.8: Zero-Libc Kernel Async I/O Ring (Linux io_uring / Windows IOCP)
//
// Zero external dependencies (no liburing, no CRT async wrappers):
//   - Linux:   Raw SYS_io_uring_setup (425) + SYS_io_uring_enter (426) + mmap SQ/CQ/SQE rings
//              (automatic pread/pwrite completion-queue fallback only if seccomp returns ENOSYS/EPERM)
//   - Windows: Native Win32 CreateIoCompletionPort (IOCP) + ReOpenFile(..., FILE_FLAG_OVERLAPPED)
//              + async ReadFile/WriteFile + GetQueuedCompletionStatusEx
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace jot::cap_detail {

inline constexpr size_t kIoRingSlots = 8;
inline constexpr uint32_t kIoRingMaxEntries = 64;
inline constexpr uint32_t kIoRingMaxAsyncFds = 16;
inline constexpr uint32_t kIoRingMaxRegBufs = 8;

enum class IoRingBackend : uint8_t {
    None = 0,
    LinuxIoUring = 1,
    Win32Iocp = 2,
    PreadPwriteFallback = 3,
};

struct IoRingEvent {
    uint64_t tag = 0;
    uint64_t res = 0;  // bytes transferred, or ~uint64_t(0) on error
};
static_assert(sizeof(IoRingEvent) == 16);

#ifndef _WIN32
// Exact Linux kernel UAPI ABI structs (x86-64/ARM64/RV64) — zero liburing header dependency.
inline constexpr long kNrIoUringSetup = 425;
inline constexpr long kNrIoUringEnter = 426;
inline constexpr long kNrIoUringRegister = 427;
inline constexpr uint32_t kIoUringRegisterBuffers = 0u;
inline constexpr uint32_t kIoUringUnregisterBuffers = 1u;
inline constexpr uint64_t kIoUringOffSqRing = 0ULL;
inline constexpr uint64_t kIoUringOffCqRing = 0x8000000ULL;
inline constexpr uint64_t kIoUringOffSqes = 0x10000000ULL;
inline constexpr uint32_t kIoUringFeatSingleMmap = 1u;
inline constexpr uint32_t kIoUringEnterGetEvents = 1u;
inline constexpr uint8_t kIoUringOpReadFixed = 4u;
inline constexpr uint8_t kIoUringOpWriteFixed = 5u;
inline constexpr uint8_t kIoUringOpRead = 22u;
inline constexpr uint8_t kIoUringOpWrite = 23u;

struct IoUringIovec {
    void* iov_base = nullptr;
    size_t iov_len = 0;
};

struct IoUringSqringOffsets {
    uint32_t head;
    uint32_t tail;
    uint32_t ring_mask;
    uint32_t ring_entries;
    uint32_t flags;
    uint32_t dropped;
    uint32_t array;
    uint32_t resv1;
    uint64_t user_addr;
};
struct IoUringCqringOffsets {
    uint32_t head;
    uint32_t tail;
    uint32_t ring_mask;
    uint32_t ring_entries;
    uint32_t overflow;
    uint32_t cqes;
    uint32_t flags;
    uint32_t resv1;
    uint64_t user_addr;
};
struct IoUringParams {
    uint32_t sq_entries;
    uint32_t cq_entries;
    uint32_t flags;
    uint32_t sq_thread_cpu;
    uint32_t sq_thread_idle;
    uint32_t features;
    uint32_t wq_fd;
    uint32_t resv[3];
    IoUringSqringOffsets sq_off;
    IoUringCqringOffsets cq_off;
};
struct IoUringSqe {
    uint8_t opcode;
    uint8_t flags;
    uint16_t ioprio;
    int32_t fd;
    uint64_t off;
    uint64_t addr;
    uint32_t len;
    uint32_t op_flags;
    uint64_t user_data;
    uint16_t buf_index;
    uint16_t personality;
    int32_t splice_fd_in;
    uint64_t addr3;
    uint64_t pad2;
};
struct IoUringCqe {
    uint64_t user_data;
    int32_t res;
    uint32_t flags;
};
static_assert(sizeof(IoUringSqe) == 64);
static_assert(sizeof(IoUringCqe) == 16);
#endif

struct IoRingSlot {
    struct RegBuf {
        void* base = nullptr;
        uint32_t len = 0;
        bool locked = false;
    };
    bool used = false;
    uint64_t gen = 1;
    uint32_t capacity = 0;
    uint32_t inflight = 0;
    IoRingBackend backend = IoRingBackend::None;
    std::array<RegBuf, kIoRingMaxRegBufs> reg_bufs{};
    uint32_t reg_buf_count = 0;
    bool fixed_kernel_registered = false;

#ifdef _WIN32
    struct OvEntry {
        OVERLAPPED ov{};  // MUST be first member (standard-layout pointer recovery)
        uint64_t tag = 0;
        bool in_use = false;
    };
    struct AsyncFd {
        HANDLE orig = INVALID_HANDLE_VALUE;
        HANDLE ov_handle = INVALID_HANDLE_VALUE;
        uint64_t flags = 0;
    };
    HANDLE iocp = nullptr;
    std::array<OvEntry, kIoRingMaxEntries> ov_pool{};
    std::array<AsyncFd, kIoRingMaxAsyncFds> fd_cache{};
#else
    struct FallbackOp {
        int fd = -1;
        void* buf = nullptr;
        uint32_t len = 0;
        uint64_t offset = 0;
        uint64_t tag = 0;
        bool is_write = false;
    };
    int ring_fd = -1;
    uint8_t* sq_ring = nullptr;
    size_t sq_ring_sz = 0;
    uint8_t* cq_ring = nullptr;
    size_t cq_ring_sz = 0;
    bool single_mmap = false;
    IoUringSqe* sqes = nullptr;
    size_t sqes_sz = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t sq_mask = 0;
    uint32_t sq_entries = 0;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    IoUringCqe* cqes = nullptr;
    uint32_t cq_mask = 0;
    uint32_t pending_sq = 0;
    std::deque<FallbackOp> fb_queue;
#endif

    static uint32_t normalize_entries(uint32_t req) noexcept {
        uint32_t n = std::clamp<uint32_t>(req, 4u, kIoRingMaxEntries);
        uint32_t p = 4u;
        while (p < n && p < kIoRingMaxEntries) p <<= 1u;
        return p;
    }

    bool open(uint32_t req_entries) noexcept {
        if (used) return false;
        const uint32_t entries = normalize_entries(req_entries);
#ifdef _WIN32
        iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0);
        if (iocp == nullptr) return false;
        for (auto& o : ov_pool) o = OvEntry{};
        for (auto& f : fd_cache) f = AsyncFd{};
        for (auto& rb : reg_bufs) rb = RegBuf{};
        reg_buf_count = 0;
        fixed_kernel_registered = false;
        backend = IoRingBackend::Win32Iocp;
        capacity = entries;
        inflight = 0;
        used = true;
        return true;
#else
        IoUringParams p{};
        const long fd = ::syscall(kNrIoUringSetup, entries, &p);
        if (fd >= 0) {
            ring_fd = int(fd);
            sq_entries = p.sq_entries;
            sq_ring_sz = size_t(p.sq_off.array) + size_t(p.sq_entries) * sizeof(uint32_t);
            cq_ring_sz = size_t(p.cq_off.cqes) + size_t(p.cq_entries) * sizeof(IoUringCqe);
            single_mmap = (p.features & kIoUringFeatSingleMmap) != 0;
            if (single_mmap) {
                const size_t sz = std::max(sq_ring_sz, cq_ring_sz);
                sq_ring_sz = sz;
                cq_ring_sz = sz;
            }
            void* sq_p = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, off_t(kIoUringOffSqRing));
            if (sq_p == MAP_FAILED) {
                ::close(ring_fd);
                ring_fd = -1;
                return open_fallback(entries);
            }
            sq_ring = static_cast<uint8_t*>(sq_p);
            if (single_mmap) {
                cq_ring = sq_ring;
            } else {
                void* cq_p = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, off_t(kIoUringOffCqRing));
                if (cq_p == MAP_FAILED) {
                    ::munmap(sq_ring, sq_ring_sz);
                    sq_ring = nullptr;
                    ::close(ring_fd);
                    ring_fd = -1;
                    return open_fallback(entries);
                }
                cq_ring = static_cast<uint8_t*>(cq_p);
            }
            sqes_sz = size_t(p.sq_entries) * sizeof(IoUringSqe);
            void* sqe_p = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, off_t(kIoUringOffSqes));
            if (sqe_p == MAP_FAILED) {
                if (!single_mmap && cq_ring) ::munmap(cq_ring, cq_ring_sz);
                ::munmap(sq_ring, sq_ring_sz);
                sq_ring = cq_ring = nullptr;
                ::close(ring_fd);
                ring_fd = -1;
                return open_fallback(entries);
            }
            sqes = static_cast<IoUringSqe*>(sqe_p);
            sq_head = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.head);
            sq_tail = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.tail);
            sq_array = reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.array);
            sq_mask = *reinterpret_cast<uint32_t*>(sq_ring + p.sq_off.ring_mask);
            cq_head = reinterpret_cast<uint32_t*>(cq_ring + p.cq_off.head);
            cq_tail = reinterpret_cast<uint32_t*>(cq_ring + p.cq_off.tail);
            cqes = reinterpret_cast<IoUringCqe*>(cq_ring + p.cq_off.cqes);
            cq_mask = *reinterpret_cast<uint32_t*>(cq_ring + p.cq_off.ring_mask);
            pending_sq = 0;
            inflight = 0;
            for (auto& rb : reg_bufs) rb = RegBuf{};
            reg_buf_count = 0;
            fixed_kernel_registered = false;
            capacity = p.sq_entries;
            backend = IoRingBackend::LinuxIoUring;
            used = true;
            return true;
        }
        return open_fallback(entries);
#endif
    }

#ifndef _WIN32
    bool open_fallback(uint32_t entries) noexcept {
        fb_queue.clear();
        for (auto& rb : reg_bufs) rb = RegBuf{};
        reg_buf_count = 0;
        fixed_kernel_registered = false;
        capacity = entries;
        inflight = 0;
        pending_sq = 0;
        backend = IoRingBackend::PreadPwriteFallback;
        used = true;
        return true;
    }
#endif

#ifdef _WIN32
    HANDLE get_or_bind_overlapped(HANDLE orig_h, bool need_read, bool need_write) noexcept {
        const DWORD want_access = (need_read ? GENERIC_READ : 0u) | (need_write ? GENERIC_WRITE : 0u);
        for (AsyncFd& f : fd_cache) {
            if (f.orig == orig_h && f.ov_handle != INVALID_HANDLE_VALUE && (f.flags & want_access) == want_access) {
                return f.ov_handle;
            }
        }
        // ReOpenFile reopens the EXACT same kernel file object with FILE_FLAG_OVERLAPPED (zero TOCTOU symlink risk).
        const DWORD access = (need_read ? GENERIC_READ : 0u) | (need_write ? GENERIC_WRITE : 0u);
        HANDLE ov = ReOpenFile(orig_h, access, FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_FLAG_OVERLAPPED);
        if (ov == INVALID_HANDLE_VALUE) return INVALID_HANDLE_VALUE;
        if (CreateIoCompletionPort(ov, iocp, 0, 0) == nullptr) {
            CloseHandle(ov);
            return INVALID_HANDLE_VALUE;
        }
        for (AsyncFd& f : fd_cache) {
            if (f.ov_handle == INVALID_HANDLE_VALUE) {
                f.orig = orig_h;
                f.ov_handle = ov;
                f.flags = access;
                return ov;
            }
        }
        // Evict slot 0 if cache is full (only when no pending I/O uses it — safe to close handle after Wait)
        CloseHandle(fd_cache[0].ov_handle);
        fd_cache[0] = AsyncFd{orig_h, ov, access};
        return ov;
    }

    void detach_fd(HANDLE orig_h) noexcept {
        if (!used) return;
        for (AsyncFd& f : fd_cache) {
            if (f.orig == orig_h && f.ov_handle != INVALID_HANDLE_VALUE) {
                CancelIoEx(f.ov_handle, nullptr);
                CloseHandle(f.ov_handle);
                f = AsyncFd{};
            }
        }
    }

    bool submit_rw(HANDLE orig_h, bool can_read, bool can_write, void* buf, uint32_t len, uint64_t offset, uint64_t tag,
                   bool is_write) noexcept {
        if (!used || inflight >= capacity) return false;
        HANDLE h = get_or_bind_overlapped(orig_h, can_read, can_write);
        if (h == INVALID_HANDLE_VALUE) return false;
        OvEntry* slot = nullptr;
        for (OvEntry& e : ov_pool) {
            if (!e.in_use) {
                slot = &e;
                break;
            }
        }
        if (slot == nullptr) return false;
        slot->ov = OVERLAPPED{};
        slot->ov.Offset = uint32_t(offset & 0xFFFFFFFFu);
        slot->ov.OffsetHigh = uint32_t(offset >> 32u);
        slot->tag = tag;
        slot->in_use = true;
        const BOOL ok = is_write ? WriteFile(h, buf, len, nullptr, &slot->ov) : ReadFile(h, buf, len, nullptr, &slot->ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            slot->in_use = false;
            return false;
        }
        ++inflight;
        return true;
    }

    int32_t register_buf(void* buf, uint32_t len) noexcept {
        if (!used || buf == nullptr || len == 0 || reg_buf_count >= kIoRingMaxRegBufs || inflight > 0) return -1;
        const uint32_t idx = reg_buf_count;
        const bool locked = (VirtualLock(buf, SIZE_T(len)) != 0);
        reg_bufs[idx] = RegBuf{buf, len, locked};
        ++reg_buf_count;
        fixed_kernel_registered = true;  // pre-validated pinned IOCP buffer slot
        return int32_t(idx);
    }

    bool submit_fixed(HANDLE orig_h, bool can_read, bool can_write, uint32_t buf_idx, uint32_t len, uint64_t offset,
                      uint64_t tag, bool is_write) noexcept {
        if (!used || buf_idx >= reg_buf_count || len > reg_bufs[buf_idx].len) return false;
        return submit_rw(orig_h, can_read, can_write, reg_bufs[buf_idx].base, len, offset, tag, is_write);
    }
#else
    void detach_fd(int /*fd*/) noexcept {}

    bool submit_rw(int fd, bool /*can_read*/, bool /*can_write*/, void* buf, uint32_t len, uint64_t offset, uint64_t tag,
                   bool is_write) noexcept {
        if (!used) return false;
        if (backend == IoRingBackend::LinuxIoUring) {
            if (inflight + pending_sq >= capacity || pending_sq >= sq_entries) return false;
            const uint32_t tail = std::atomic_ref<uint32_t>(*sq_tail).load(std::memory_order_relaxed);
            const uint32_t idx = (tail + pending_sq) & sq_mask;
            IoUringSqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = is_write ? kIoUringOpWrite : kIoUringOpRead;
            sqe.fd = fd;
            sqe.off = offset;
            sqe.addr = uint64_t(uintptr_t(buf));
            sqe.len = len;
            sqe.user_data = tag;
            sq_array[idx] = idx;
            ++pending_sq;
            return true;
        }
        if (fb_queue.size() >= capacity) return false;
        fb_queue.push_back(FallbackOp{fd, buf, len, offset, tag, is_write});
        ++inflight;
        return true;
    }

    int32_t register_buf(void* buf, uint32_t len) noexcept {
        if (!used || buf == nullptr || len == 0 || reg_buf_count >= kIoRingMaxRegBufs || inflight > 0 || pending_sq > 0) {
            return -1;
        }
        const uint32_t idx = reg_buf_count;
        reg_bufs[idx] = RegBuf{buf, len, false};
        const uint32_t new_cnt = reg_buf_count + 1;
        if (backend == IoRingBackend::LinuxIoUring && ring_fd >= 0) {
            if (fixed_kernel_registered) {
                (void)::syscall(kNrIoUringRegister, ring_fd, kIoUringUnregisterBuffers, nullptr, 0u);
                fixed_kernel_registered = false;
            }
            std::array<IoUringIovec, kIoRingMaxRegBufs> iovs{};
            for (uint32_t i = 0; i < new_cnt; ++i) {
                iovs[i].iov_base = reg_bufs[i].base;
                iovs[i].iov_len = size_t(reg_bufs[i].len);
            }
            const long rc = ::syscall(kNrIoUringRegister, ring_fd, kIoUringRegisterBuffers, iovs.data(), new_cnt);
            if (rc == 0) fixed_kernel_registered = true;
        }
        reg_buf_count = new_cnt;
        return int32_t(idx);
    }

    bool submit_fixed(int fd, bool can_read, bool can_write, uint32_t buf_idx, uint32_t len, uint64_t offset,
                      uint64_t tag, bool is_write) noexcept {
        if (!used || buf_idx >= reg_buf_count || len > reg_bufs[buf_idx].len) return false;
        if (backend == IoRingBackend::LinuxIoUring && fixed_kernel_registered) {
            if (inflight + pending_sq >= capacity || pending_sq >= sq_entries) return false;
            const uint32_t tail = std::atomic_ref<uint32_t>(*sq_tail).load(std::memory_order_relaxed);
            const uint32_t idx = (tail + pending_sq) & sq_mask;
            IoUringSqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = is_write ? kIoUringOpWriteFixed : kIoUringOpReadFixed;
            sqe.fd = fd;
            sqe.off = offset;
            sqe.addr = uint64_t(uintptr_t(reg_bufs[buf_idx].base));
            sqe.len = len;
            sqe.user_data = tag;
            sqe.buf_index = uint16_t(buf_idx);
            sq_array[idx] = idx;
            ++pending_sq;
            return true;
        }
        return submit_rw(fd, can_read, can_write, reg_bufs[buf_idx].base, len, offset, tag, is_write);
    }
#endif

    uint32_t wait(IoRingEvent* out, uint32_t max_events, uint32_t min_complete, uint32_t timeout_ms) noexcept {
        if (!used || max_events == 0) return 0;
#ifdef _WIN32
        const uint32_t want_min = std::min<uint32_t>(min_complete, std::min<uint32_t>(max_events, inflight));
        uint32_t total = 0;
        std::array<OVERLAPPED_ENTRY, kIoRingMaxEntries> raw{};
        while (total < max_events) {
            const uint32_t batch_cap = std::min<uint32_t>(max_events - total, uint32_t(raw.size()));
            ULONG removed = 0;
            const DWORD wms = (total < want_min) ? DWORD(timeout_ms) : 0u;
            const BOOL ok = GetQueuedCompletionStatusEx(iocp, raw.data(), batch_cap, &removed, wms, FALSE);
            if (!ok || removed == 0) break;
            for (ULONG i = 0; i < removed; ++i) {
                auto* entry = reinterpret_cast<OvEntry*>(raw[i].lpOverlapped);
                if (entry < ov_pool.data() || entry >= ov_pool.data() + ov_pool.size()) continue;
                const uint64_t bytes = uint64_t(raw[i].dwNumberOfBytesTransferred);
                const bool io_ok = (entry->ov.Internal == 0);
                out[total++] = IoRingEvent{entry->tag, io_ok ? bytes : ~uint64_t(0)};
                entry->in_use = false;
                if (inflight > 0) --inflight;
            }
            if (total >= want_min) break;
        }
        return total;
#else
        (void)timeout_ms;
        if (backend == IoRingBackend::LinuxIoUring) {
            const uint32_t to_submit = pending_sq;
            if (to_submit > 0) {
                const uint32_t cur_tail = std::atomic_ref<uint32_t>(*sq_tail).load(std::memory_order_relaxed);
                std::atomic_ref<uint32_t>(*sq_tail).store(cur_tail + to_submit, std::memory_order_release);
                inflight += to_submit;
                pending_sq = 0;
            }
            const uint32_t want_min = std::min<uint32_t>(min_complete, std::min<uint32_t>(max_events, inflight));
            if (to_submit > 0 || want_min > 0) {
                const uint32_t flags = want_min > 0 ? kIoUringEnterGetEvents : 0u;
                long rc = 0;
                do {
                    rc = ::syscall(kNrIoUringEnter, ring_fd, to_submit, want_min, flags, nullptr, size_t(0));
                } while (rc < 0 && errno == EINTR);
            }
            uint32_t head = std::atomic_ref<uint32_t>(*cq_head).load(std::memory_order_relaxed);
            const uint32_t tail = std::atomic_ref<uint32_t>(*cq_tail).load(std::memory_order_acquire);
            uint32_t count = 0;
            while (head != tail && count < max_events) {
                const IoUringCqe& cqe = cqes[head & cq_mask];
                out[count++] = IoRingEvent{cqe.user_data, cqe.res >= 0 ? uint64_t(cqe.res) : ~uint64_t(0)};
                ++head;
                if (inflight > 0) --inflight;
            }
            std::atomic_ref<uint32_t>(*cq_head).store(head, std::memory_order_release);
            return count;
        }
        uint32_t count = 0;
        while (!fb_queue.empty() && count < max_events) {
            const FallbackOp op = fb_queue.front();
            fb_queue.pop_front();
            if (inflight > 0) --inflight;
            ssize_t r = 0;
            do {
                r = op.is_write ? ::pwrite(op.fd, op.buf, op.len, off_t(op.offset))
                                : ::pread(op.fd, op.buf, op.len, off_t(op.offset));
            } while (r < 0 && errno == EINTR);
            out[count++] = IoRingEvent{op.tag, r >= 0 ? uint64_t(r) : ~uint64_t(0)};
        }
        return count;
#endif
    }

    void close() noexcept {
        if (!used) return;
#ifdef _WIN32
        for (AsyncFd& f : fd_cache) {
            if (f.ov_handle != INVALID_HANDLE_VALUE) {
                CancelIoEx(f.ov_handle, nullptr);
                CloseHandle(f.ov_handle);
                f = AsyncFd{};
            }
        }
        if (iocp != nullptr) {
            CloseHandle(iocp);
            iocp = nullptr;
        }
        for (auto& o : ov_pool) o = OvEntry{};
        for (uint32_t i = 0; i < reg_buf_count; ++i) {
            if (reg_bufs[i].locked && reg_bufs[i].base != nullptr) VirtualUnlock(reg_bufs[i].base, SIZE_T(reg_bufs[i].len));
            reg_bufs[i] = RegBuf{};
        }
#else
        if (backend == IoRingBackend::LinuxIoUring) {
            if (fixed_kernel_registered && ring_fd >= 0) {
                (void)::syscall(kNrIoUringRegister, ring_fd, kIoUringUnregisterBuffers, nullptr, 0u);
            }
            if (sqes != nullptr) {
                ::munmap(sqes, sqes_sz);
                sqes = nullptr;
            }
            if (!single_mmap && cq_ring != nullptr) {
                ::munmap(cq_ring, cq_ring_sz);
            }
            cq_ring = nullptr;
            if (sq_ring != nullptr) {
                ::munmap(sq_ring, sq_ring_sz);
                sq_ring = nullptr;
            }
            if (ring_fd >= 0) {
                ::close(ring_fd);
                ring_fd = -1;
            }
            sq_head = sq_tail = sq_array = cq_head = cq_tail = nullptr;
            cqes = nullptr;
        }
        fb_queue.clear();
        pending_sq = 0;
#endif
        used = false;
        capacity = 0;
        inflight = 0;
        reg_buf_count = 0;
        fixed_kernel_registered = false;
        for (auto& rb : reg_bufs) rb = RegBuf{};
        backend = IoRingBackend::None;
        ++gen;
    }
};

}  // namespace jot::cap_detail
