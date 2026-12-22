// jot_cuda_runtime.hpp -- Phase 4.2 zero-SDK CUDA driver runtime (dynamic libcuda.so.1 / nvcuda.dll)
//
// No CUDA SDK header or import library is used: the handful of driver-API entry points jot needs are declared here with
// their stable C ABI and resolved at run time (dlopen + dlsym on Linux / WSL, LoadLibraryA + GetProcAddress on Windows).
// On a machine without an NVIDIA driver CudaDriver::instance().available() is false and every entry point reports a
// clean error: nothing aborts, nothing is linked.
//
//   CudaDriver      process-wide driver handle: cuInit, device 0 + its primary context, device facts (sm, SMs, memory)
//   CudaBuffer<T>   RAII device allocation (cuMemAlloc / cuMemFree) with synchronous and stream-ordered copies
//   CudaPinned<T>   RAII page-locked host staging buffer (cuMemAllocHost) for asynchronous copies
//   CudaStream      RAII CUstream;  CudaEvent: RAII CUevent with elapsed-time measurement
//   CudaKernel      a module loaded from CERTIFIED PTX only: load_verified_ptx() re-runs the independent JOT-PTX-CERT/1
//                   verifier on the exact bytes and refuses an unverified kernel, a tampered certificate or a PTX /
//                   certificate digest mismatch before the driver ever sees the text (CU_JIT_MAX_REGISTERS = the
//                   certified register budget); launch() enforces the certified block and the @axiom contract
//                   (argument kinds, proof.size bounds, CudaBuffer sizes vs. region element counts)
//   GpuRtBridge<T>  Phase 4.1 integration: a GPU producer stage (enqueue -> async DtoH into pinned memory -> event
//                   timing -> RtTripleBuffer<T>::publish) feeding a lock-free hard-real-time reader
//
// Environment: JOT_CUDA_DISABLE=1 forces the CPU-only path (available() == false) for testing the fallback.
#pragma once

#include "jot_ptx_compiler.hpp"
#include "jot_ptx_tcb.hpp"
#include "jot_realtime.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
#include <dlfcn.h>
#endif

namespace jot {

// ---- the driver-API C ABI (cuda.h, CUDA 11+; every entry point below has been stable since CUDA 11.0) -------------
namespace cu {
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using CUevent = struct CUevent_st*;

inline constexpr CUresult kSuccess = 0;
inline constexpr CUresult kErrorNotReady = 600;
// CUdevice_attribute
inline constexpr int kAttrMaxThreadsPerBlock = 1;
inline constexpr int kAttrMaxSharedPerBlock = 8;
inline constexpr int kAttrWarpSize = 10;
inline constexpr int kAttrMaxRegsPerBlock = 12;
inline constexpr int kAttrClockRateKHz = 13;
inline constexpr int kAttrMultiprocessorCount = 16;
inline constexpr int kAttrCcMajor = 75;
inline constexpr int kAttrCcMinor = 76;
// CUjit_option
inline constexpr int kJitMaxRegisters = 0;
inline constexpr int kJitErrorLogBuffer = 5;
inline constexpr int kJitErrorLogBufferSizeBytes = 6;
// cuStreamCreate / cuEventCreate flags
inline constexpr unsigned kStreamNonBlocking = 1;
inline constexpr unsigned kEventDefault = 0;
}  // namespace cu

struct CudaDeviceInfo {
    int ordinal = 0;
    std::string name;
    int cc_major = 0, cc_minor = 0;
    int sm_count = 0;
    int max_threads_per_block = 0;
    int max_shared_per_block = 0;
    int max_regs_per_block = 0;
    int warp_size = 0;
    int clock_khz = 0;
    size_t total_mem = 0;
    int driver_version = 0;  // 12040 = CUDA 12.4
    std::string sm() const { return std::format("sm_{}{}", cc_major, cc_minor); }
};

class CudaDriver {
public:
    // Driver-API entry points (resolved at run time; all non-null iff available()).
    struct Api {
        cu::CUresult (*cuInit)(unsigned) = nullptr;
        cu::CUresult (*cuDriverGetVersion)(int*) = nullptr;
        cu::CUresult (*cuGetErrorName)(cu::CUresult, const char**) = nullptr;
        cu::CUresult (*cuGetErrorString)(cu::CUresult, const char**) = nullptr;
        cu::CUresult (*cuDeviceGetCount)(int*) = nullptr;
        cu::CUresult (*cuDeviceGet)(cu::CUdevice*, int) = nullptr;
        cu::CUresult (*cuDeviceGetName)(char*, int, cu::CUdevice) = nullptr;
        cu::CUresult (*cuDeviceGetAttribute)(int*, int, cu::CUdevice) = nullptr;
        cu::CUresult (*cuDeviceTotalMem)(size_t*, cu::CUdevice) = nullptr;                         // _v2
        cu::CUresult (*cuDevicePrimaryCtxRetain)(cu::CUcontext*, cu::CUdevice) = nullptr;
        cu::CUresult (*cuDevicePrimaryCtxRelease)(cu::CUdevice) = nullptr;                          // _v2
        cu::CUresult (*cuCtxSetCurrent)(cu::CUcontext) = nullptr;
        cu::CUresult (*cuCtxSynchronize)() = nullptr;
        cu::CUresult (*cuModuleLoadDataEx)(cu::CUmodule*, const void*, unsigned, int*, void**) = nullptr;
        cu::CUresult (*cuModuleGetFunction)(cu::CUfunction*, cu::CUmodule, const char*) = nullptr;
        cu::CUresult (*cuModuleUnload)(cu::CUmodule) = nullptr;
        cu::CUresult (*cuMemAlloc)(cu::CUdeviceptr*, size_t) = nullptr;                             // _v2
        cu::CUresult (*cuMemFree)(cu::CUdeviceptr) = nullptr;                                       // _v2
        cu::CUresult (*cuMemAllocHost)(void**, size_t) = nullptr;                                   // _v2
        cu::CUresult (*cuMemFreeHost)(void*) = nullptr;
        cu::CUresult (*cuMemcpyHtoD)(cu::CUdeviceptr, const void*, size_t) = nullptr;               // _v2
        cu::CUresult (*cuMemcpyDtoH)(void*, cu::CUdeviceptr, size_t) = nullptr;                     // _v2
        cu::CUresult (*cuMemcpyHtoDAsync)(cu::CUdeviceptr, const void*, size_t, cu::CUstream) = nullptr;  // _v2
        cu::CUresult (*cuMemcpyDtoHAsync)(void*, cu::CUdeviceptr, size_t, cu::CUstream) = nullptr;        // _v2
        cu::CUresult (*cuMemsetD8)(cu::CUdeviceptr, unsigned char, size_t) = nullptr;               // _v2
        cu::CUresult (*cuStreamCreate)(cu::CUstream*, unsigned) = nullptr;
        cu::CUresult (*cuStreamDestroy)(cu::CUstream) = nullptr;                                    // _v2
        cu::CUresult (*cuStreamSynchronize)(cu::CUstream) = nullptr;
        cu::CUresult (*cuEventCreate)(cu::CUevent*, unsigned) = nullptr;
        cu::CUresult (*cuEventDestroy)(cu::CUevent) = nullptr;                                      // _v2
        cu::CUresult (*cuEventRecord)(cu::CUevent, cu::CUstream) = nullptr;
        cu::CUresult (*cuEventSynchronize)(cu::CUevent) = nullptr;
        cu::CUresult (*cuEventElapsedTime)(float*, cu::CUevent, cu::CUevent) = nullptr;
        cu::CUresult (*cuLaunchKernel)(cu::CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, cu::CUstream,
                                       void**, void**) = nullptr;
    };

    static CudaDriver& instance() {
        static CudaDriver d;
        return d;
    }
    CudaDriver(const CudaDriver&) = delete;
    CudaDriver& operator=(const CudaDriver&) = delete;

    bool available() const noexcept { return available_; }
    const std::string& status() const noexcept { return status_; }  // "ok", or why the GPU path is unavailable
    const CudaDeviceInfo& device() const noexcept { return info_; }
    const Api& api() const noexcept { return api_; }
    const char* library() const noexcept { return lib_name_; }

    std::string error_text(cu::CUresult rc) const {
        const char* n = nullptr;
        const char* s = nullptr;
        if (api_.cuGetErrorName) api_.cuGetErrorName(rc, &n);
        if (api_.cuGetErrorString) api_.cuGetErrorString(rc, &s);
        return std::format("{} ({}): {}", n ? n : "CUDA_ERROR", rc, s ? s : "unknown error");
    }
    // Binds the primary context to the calling thread (every runtime object calls this before driver work).
    std::expected<void, std::string> make_current() const {
        if (!available_) return std::unexpected("cuda.unavailable: " + status_);
        if (const cu::CUresult rc = api_.cuCtxSetCurrent(ctx_); rc != cu::kSuccess) return std::unexpected("cuCtxSetCurrent: " + error_text(rc));
        return {};
    }
    std::expected<void, std::string> check(cu::CUresult rc, std::string_view what) const {
        if (rc == cu::kSuccess) return {};
        return std::unexpected(std::format("{}: {}", what, error_text(rc)));
    }

private:
    CudaDriver() { load(); }
    ~CudaDriver() {
        // The primary context is released; the library stays mapped (unloading a driver at exit races its own threads).
        if (available_ && api_.cuDevicePrimaryCtxRelease) api_.cuDevicePrimaryCtxRelease(dev_);
    }

    void* sym(const char* name) const {
#if defined(_WIN32)
        return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(lib_), name));
#else
        return ::dlsym(lib_, name);
#endif
    }
    template <class F>
    bool bind(F& fn, const char* name) {
        void* p = sym(name);
        if (!p) {
            status_ = std::format("{} has no entry point {}", lib_name_, name);
            return false;
        }
        static_assert(sizeof(F) == sizeof(void*));
        std::memcpy(&fn, &p, sizeof p);  // object pointer -> function pointer, the dlsym / GetProcAddress contract
        return true;
    }

    static bool env_disabled() {
#if defined(_WIN32)
        char buf[8] = {};
        const DWORD n = ::GetEnvironmentVariableA("JOT_CUDA_DISABLE", buf, DWORD(sizeof buf));
        return n > 0 && n < sizeof buf && std::string_view(buf, n) != "0";
#else
        const char* off = std::getenv("JOT_CUDA_DISABLE");
        return off && off[0] && std::string_view(off) != "0";
#endif
    }

    void load() {
        if (env_disabled()) {
            status_ = "disabled by JOT_CUDA_DISABLE";
            return;
        }
#if defined(_WIN32)
        lib_name_ = "nvcuda.dll";
        lib_ = reinterpret_cast<void*>(::LoadLibraryA(lib_name_));
#else
        lib_name_ = "libcuda.so.1";
        lib_ = ::dlopen(lib_name_, RTLD_NOW | RTLD_LOCAL);
#endif
        if (!lib_) {
            status_ = std::format("{} not found (no NVIDIA driver): CPU-only", lib_name_);
            return;
        }
        Api& a = api_;
        const bool ok = bind(a.cuInit, "cuInit") && bind(a.cuDriverGetVersion, "cuDriverGetVersion") && bind(a.cuGetErrorName, "cuGetErrorName") &&
                        bind(a.cuGetErrorString, "cuGetErrorString") && bind(a.cuDeviceGetCount, "cuDeviceGetCount") &&
                        bind(a.cuDeviceGet, "cuDeviceGet") && bind(a.cuDeviceGetName, "cuDeviceGetName") &&
                        bind(a.cuDeviceGetAttribute, "cuDeviceGetAttribute") && bind(a.cuDeviceTotalMem, "cuDeviceTotalMem_v2") &&
                        bind(a.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
                        bind(a.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") && bind(a.cuCtxSetCurrent, "cuCtxSetCurrent") &&
                        bind(a.cuCtxSynchronize, "cuCtxSynchronize") && bind(a.cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
                        bind(a.cuModuleGetFunction, "cuModuleGetFunction") && bind(a.cuModuleUnload, "cuModuleUnload") &&
                        bind(a.cuMemAlloc, "cuMemAlloc_v2") && bind(a.cuMemFree, "cuMemFree_v2") && bind(a.cuMemAllocHost, "cuMemAllocHost_v2") &&
                        bind(a.cuMemFreeHost, "cuMemFreeHost") && bind(a.cuMemcpyHtoD, "cuMemcpyHtoD_v2") &&
                        bind(a.cuMemcpyDtoH, "cuMemcpyDtoH_v2") && bind(a.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") &&
                        bind(a.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") && bind(a.cuMemsetD8, "cuMemsetD8_v2") &&
                        bind(a.cuStreamCreate, "cuStreamCreate") && bind(a.cuStreamDestroy, "cuStreamDestroy_v2") &&
                        bind(a.cuStreamSynchronize, "cuStreamSynchronize") && bind(a.cuEventCreate, "cuEventCreate") &&
                        bind(a.cuEventDestroy, "cuEventDestroy_v2") && bind(a.cuEventRecord, "cuEventRecord") &&
                        bind(a.cuEventSynchronize, "cuEventSynchronize") && bind(a.cuEventElapsedTime, "cuEventElapsedTime") &&
                        bind(a.cuLaunchKernel, "cuLaunchKernel");
        if (!ok) {
            api_ = Api{};
            return;
        }
        if (const cu::CUresult rc = a.cuInit(0); rc != cu::kSuccess) {
            status_ = "cuInit: " + error_text(rc);
            return;
        }
        int count = 0;
        if (a.cuDeviceGetCount(&count) != cu::kSuccess || count <= 0) {
            status_ = "no CUDA device";
            return;
        }
        if (const cu::CUresult rc = a.cuDeviceGet(&dev_, 0); rc != cu::kSuccess) {
            status_ = "cuDeviceGet: " + error_text(rc);
            return;
        }
        char name[256] = {};
        a.cuDeviceGetName(name, int(sizeof name) - 1, dev_);
        info_.name = name;
        a.cuDriverGetVersion(&info_.driver_version);
        a.cuDeviceGetAttribute(&info_.cc_major, cu::kAttrCcMajor, dev_);
        a.cuDeviceGetAttribute(&info_.cc_minor, cu::kAttrCcMinor, dev_);
        a.cuDeviceGetAttribute(&info_.sm_count, cu::kAttrMultiprocessorCount, dev_);
        a.cuDeviceGetAttribute(&info_.max_threads_per_block, cu::kAttrMaxThreadsPerBlock, dev_);
        a.cuDeviceGetAttribute(&info_.max_shared_per_block, cu::kAttrMaxSharedPerBlock, dev_);
        a.cuDeviceGetAttribute(&info_.max_regs_per_block, cu::kAttrMaxRegsPerBlock, dev_);
        a.cuDeviceGetAttribute(&info_.warp_size, cu::kAttrWarpSize, dev_);
        a.cuDeviceGetAttribute(&info_.clock_khz, cu::kAttrClockRateKHz, dev_);
        a.cuDeviceTotalMem(&info_.total_mem, dev_);
        if (info_.cc_major * 10 + info_.cc_minor < 75) {
            status_ = std::format("{} is {}: jot PTX targets sm_75+", info_.name, info_.sm());
            return;
        }
        if (const cu::CUresult rc = a.cuDevicePrimaryCtxRetain(&ctx_, dev_); rc != cu::kSuccess) {
            status_ = "cuDevicePrimaryCtxRetain: " + error_text(rc);
            return;
        }
        if (const cu::CUresult rc = a.cuCtxSetCurrent(ctx_); rc != cu::kSuccess) {
            a.cuDevicePrimaryCtxRelease(dev_);
            status_ = "cuCtxSetCurrent: " + error_text(rc);
            return;
        }
        available_ = true;
        status_ = "ok";
    }

    void* lib_ = nullptr;
    const char* lib_name_ = "";
    Api api_{};
    bool available_ = false;
    std::string status_ = "not loaded";
    cu::CUdevice dev_ = 0;
    cu::CUcontext ctx_ = nullptr;
    CudaDeviceInfo info_{};
};

// ---- RAII resources ------------------------------------------------------------------------------------------------
class CudaStream {
public:
    CudaStream() = default;
    static std::expected<CudaStream, std::string> create() {
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return std::unexpected(c.error());
        CudaStream s;
        if (auto c = d.check(d.api().cuStreamCreate(&s.s_, cu::kStreamNonBlocking), "cuStreamCreate"); !c) return std::unexpected(c.error());
        return s;
    }
    CudaStream(CudaStream&& o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
    CudaStream& operator=(CudaStream&& o) noexcept {
        if (this != &o) {
            reset();
            s_ = std::exchange(o.s_, nullptr);
        }
        return *this;
    }
    ~CudaStream() { reset(); }
    cu::CUstream get() const noexcept { return s_; }
    std::expected<void, std::string> synchronize() const {
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return c;
        return d.check(d.api().cuStreamSynchronize(s_), "cuStreamSynchronize");
    }

private:
    void reset() noexcept {
        if (s_) {
            const CudaDriver& d = CudaDriver::instance();
            if (d.make_current()) d.api().cuStreamDestroy(s_);
            s_ = nullptr;
        }
    }
    cu::CUstream s_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() = default;
    static std::expected<CudaEvent, std::string> create() {
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return std::unexpected(c.error());
        CudaEvent e;
        if (auto c = d.check(d.api().cuEventCreate(&e.e_, cu::kEventDefault), "cuEventCreate"); !c) return std::unexpected(c.error());
        return e;
    }
    CudaEvent(CudaEvent&& o) noexcept : e_(std::exchange(o.e_, nullptr)) {}
    CudaEvent& operator=(CudaEvent&& o) noexcept {
        if (this != &o) {
            reset();
            e_ = std::exchange(o.e_, nullptr);
        }
        return *this;
    }
    ~CudaEvent() { reset(); }
    cu::CUevent get() const noexcept { return e_; }
    std::expected<void, std::string> record(cu::CUstream s) const {
        const CudaDriver& d = CudaDriver::instance();
        return d.check(d.api().cuEventRecord(e_, s), "cuEventRecord");
    }
    std::expected<void, std::string> synchronize() const {
        const CudaDriver& d = CudaDriver::instance();
        return d.check(d.api().cuEventSynchronize(e_), "cuEventSynchronize");
    }
    // milliseconds from `start` to this event (both recorded and complete)
    std::expected<float, std::string> elapsed_ms_since(const CudaEvent& start) const {
        const CudaDriver& d = CudaDriver::instance();
        float ms = 0;
        if (auto c = d.check(d.api().cuEventElapsedTime(&ms, start.e_, e_), "cuEventElapsedTime"); !c) return std::unexpected(c.error());
        return ms;
    }

private:
    void reset() noexcept {
        if (e_) {
            const CudaDriver& d = CudaDriver::instance();
            if (d.make_current()) d.api().cuEventDestroy(e_);
            e_ = nullptr;
        }
    }
    cu::CUevent e_ = nullptr;
};

template <class T>
    requires std::is_trivially_copyable_v<T>
class CudaBuffer {
public:
    CudaBuffer() = default;
    static std::expected<CudaBuffer, std::string> create(size_t count) {
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return std::unexpected(c.error());
        CudaBuffer b;
        b.n_ = count;
        if (count == 0) return b;  // an empty region: a null device pointer is never dereferenced (the guards are certified)
        if (count > SIZE_MAX / sizeof(T)) return std::unexpected("cuMemAlloc: size overflow");
        if (auto c = d.check(d.api().cuMemAlloc(&b.p_, count * sizeof(T)), "cuMemAlloc"); !c) return std::unexpected(c.error());
        return b;
    }
    static std::expected<CudaBuffer, std::string> from(std::span<const T> host) {
        auto b = create(host.size());
        if (!b) return b;
        if (auto c = b->upload(host); !c) return std::unexpected(c.error());
        return b;
    }
    CudaBuffer(CudaBuffer&& o) noexcept : p_(std::exchange(o.p_, 0)), n_(std::exchange(o.n_, 0)) {}
    CudaBuffer& operator=(CudaBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            p_ = std::exchange(o.p_, 0);
            n_ = std::exchange(o.n_, 0);
        }
        return *this;
    }
    ~CudaBuffer() { reset(); }

    cu::CUdeviceptr ptr() const noexcept { return p_; }
    size_t size() const noexcept { return n_; }
    size_t bytes() const noexcept { return n_ * sizeof(T); }

    std::expected<void, std::string> upload(std::span<const T> host, size_t at = 0) {
        if (at > n_ || host.size() > n_ - at) return std::unexpected("CudaBuffer::upload out of range");
        if (host.empty()) return {};
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return c;
        return d.check(d.api().cuMemcpyHtoD(p_ + at * sizeof(T), host.data(), host.size_bytes()), "cuMemcpyHtoD");
    }
    std::expected<void, std::string> download(std::span<T> host, size_t at = 0) const {
        if (at > n_ || host.size() > n_ - at) return std::unexpected("CudaBuffer::download out of range");
        if (host.empty()) return {};
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return c;
        return d.check(d.api().cuMemcpyDtoH(host.data(), p_ + at * sizeof(T), host.size_bytes()), "cuMemcpyDtoH");
    }
    std::expected<void, std::string> upload_async(std::span<const T> pinned, cu::CUstream s, size_t at = 0) {
        if (at > n_ || pinned.size() > n_ - at) return std::unexpected("CudaBuffer::upload_async out of range");
        if (pinned.empty()) return {};
        const CudaDriver& d = CudaDriver::instance();
        return d.check(d.api().cuMemcpyHtoDAsync(p_ + at * sizeof(T), pinned.data(), pinned.size_bytes(), s), "cuMemcpyHtoDAsync");
    }
    std::expected<void, std::string> download_async(std::span<T> pinned, cu::CUstream s, size_t at = 0) const {
        if (at > n_ || pinned.size() > n_ - at) return std::unexpected("CudaBuffer::download_async out of range");
        if (pinned.empty()) return {};
        const CudaDriver& d = CudaDriver::instance();
        return d.check(d.api().cuMemcpyDtoHAsync(pinned.data(), p_ + at * sizeof(T), pinned.size_bytes(), s), "cuMemcpyDtoHAsync");
    }
    std::expected<void, std::string> fill_bytes(unsigned char v) {
        if (n_ == 0) return {};
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return c;
        return d.check(d.api().cuMemsetD8(p_, v, bytes()), "cuMemsetD8");
    }

private:
    void reset() noexcept {
        if (p_) {
            const CudaDriver& d = CudaDriver::instance();
            if (d.make_current()) d.api().cuMemFree(p_);
            p_ = 0;
        }
        n_ = 0;
    }
    cu::CUdeviceptr p_ = 0;
    size_t n_ = 0;
};

template <class T>
    requires std::is_trivially_copyable_v<T>
class CudaPinned {
public:
    CudaPinned() = default;
    static std::expected<CudaPinned, std::string> create(size_t count) {
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return std::unexpected(c.error());
        CudaPinned b;
        b.n_ = count;
        if (count == 0) return b;
        if (count > SIZE_MAX / sizeof(T)) return std::unexpected("cuMemAllocHost: size overflow");
        void* p = nullptr;
        if (auto c = d.check(d.api().cuMemAllocHost(&p, count * sizeof(T)), "cuMemAllocHost"); !c) return std::unexpected(c.error());
        b.p_ = static_cast<T*>(p);
        return b;
    }
    CudaPinned(CudaPinned&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
    CudaPinned& operator=(CudaPinned&& o) noexcept {
        if (this != &o) {
            reset();
            p_ = std::exchange(o.p_, nullptr);
            n_ = std::exchange(o.n_, 0);
        }
        return *this;
    }
    ~CudaPinned() { reset(); }
    T* data() noexcept { return p_; }
    const T* data() const noexcept { return p_; }
    size_t size() const noexcept { return n_; }
    std::span<T> span() noexcept { return {p_, n_}; }
    std::span<const T> span() const noexcept { return {p_, n_}; }

private:
    void reset() noexcept {
        if (p_) {
            const CudaDriver& d = CudaDriver::instance();
            if (d.make_current()) d.api().cuMemFreeHost(p_);
            p_ = nullptr;
        }
        n_ = 0;
    }
    T* p_ = nullptr;
    size_t n_ = 0;
};

// ---- kernel arguments ------------------------------------------------------------------------------------------------
struct CudaArg {
    enum class Kind : uint8_t { U64, I64, U32, I32, F32, F64, Ptr } kind = Kind::U64;
    uint64_t bits = 0;
    uint64_t bytes = UINT64_MAX;  // Ptr: bytes available from the pointer (UINT64_MAX: unknown, raw pointer)
    static CudaArg u64(uint64_t v) { return {Kind::U64, v}; }
    static CudaArg i64(int64_t v) { return {Kind::I64, uint64_t(v)}; }
    static CudaArg u32(uint32_t v) { return {Kind::U32, v}; }
    static CudaArg i32(int32_t v) { return {Kind::I32, uint64_t(uint32_t(v))}; }
    static CudaArg f32(float v) { return {Kind::F32, std::bit_cast<uint32_t>(v)}; }
    static CudaArg f64(double v) { return {Kind::F64, std::bit_cast<uint64_t>(v)}; }
    static CudaArg ptr(cu::CUdeviceptr p, uint64_t bytes = UINT64_MAX) { return {Kind::Ptr, p, bytes}; }
    template <class T>
    static CudaArg buffer(const CudaBuffer<T>& b, size_t at = 0) {
        return {Kind::Ptr, b.ptr() + at * sizeof(T), at <= b.size() ? uint64_t(b.size() - at) * sizeof(T) : 0};
    }
};

// Phase 4.4.5: byte size of a PTX region element type (nullopt: unknown -- the launch is refused rather than guessed).
inline std::optional<uint64_t> ptx_elem_bytes(std::string_view e) {
    if (e == "f64" || e == "u64" || e == "i64") return 8;
    if (e == "f32" || e == "u32" || e == "i32") return 4;
    if (e == "f16" || e == "bf16" || e == "u16" || e == "i16") return 2;
    if (e == "u8" || e == "i8" || e == "bool") return 1;
    return std::nullopt;
}

// ---- a module loaded from certified PTX only -------------------------------------------------------------------------
class CudaKernel {
public:
    CudaKernel() = default;
    CudaKernel(CudaKernel&& o) noexcept
        : mod_(std::exchange(o.mod_, nullptr)), fn_(std::exchange(o.fn_, nullptr)), cert_(std::move(o.cert_)), params_(std::move(o.params_)),
          disjoint_(std::move(o.disjoint_)), jit_log_(std::move(o.jit_log_)) {}
    CudaKernel& operator=(CudaKernel&& o) noexcept {
        if (this != &o) {
            reset();
            mod_ = std::exchange(o.mod_, nullptr);
            fn_ = std::exchange(o.fn_, nullptr);
            cert_ = std::move(o.cert_);
            params_ = std::move(o.params_);
            disjoint_ = std::move(o.disjoint_);
            jit_log_ = std::move(o.jit_log_);
        }
        return *this;
    }
    ~CudaKernel() { reset(); }

    // The only way to obtain a CudaKernel. The PTX text is re-verified by the independent TCB under `policy`; the fresh
    // certificate must be verified, intact, bound to these exact bytes and equal (cert_digest) to the one presented.
    static std::expected<CudaKernel, std::string> load_verified_ptx(const PtxCertificate& presented, std::string_view ptx, const PtxPolicy& policy) {
        if (!presented.verified) return std::unexpected("cuda.refused_unverified: the presented JOT-PTX-CERT/1 certificate is not VERIFIED");
        if (!ptx_certificate_intact(presented)) return std::unexpected("cuda.refused_tampered: the presented certificate digest does not match its fields");
        if (!ptx_certificate_binds(presented, ptx)) return std::unexpected("cuda.refused_digest_mismatch: sha256(ptx) differs from the certificate");
        PtxCertificate fresh = verify_ptx_kernel(ptx, policy);
        if (!fresh.verified) {
            std::string why = "cuda.refused_unverified: the TCB rejects this PTX:";
            for (const Diagnostic& d : fresh.diagnostics) why += std::format(" [{} {}: {}]", d.code, d.where, d.message);
            return std::unexpected(why);
        }
        if (fresh.cert_digest != presented.cert_digest) return std::unexpected("cuda.refused_digest_mismatch: re-verification yields a different certificate");
        if (fresh.disjoint_digest != presented.disjoint_digest || !ptx_disjoint_mac_valid(presented)) {
            return std::unexpected("cuda.refused_contract: the disjoint region contract differs from the certified disjoint_digest");
        }
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return std::unexpected(c.error());
        CudaKernel k;
        k.cert_ = std::move(fresh);
        const std::string text(ptx);  // the driver needs a NUL-terminated image
        std::array<char, 8192> log{};
        int opts[3] = {cu::kJitErrorLogBuffer, cu::kJitErrorLogBufferSizeBytes, cu::kJitMaxRegisters};
        void* vals[3] = {log.data(), reinterpret_cast<void*>(uintptr_t(log.size() - 1)), reinterpret_cast<void*>(uintptr_t(policy.max_regs))};
        const cu::CUresult rc = d.api().cuModuleLoadDataEx(&k.mod_, text.c_str(), 3, opts, vals);
        if (rc != cu::kSuccess) {
            k.mod_ = nullptr;
            return std::unexpected(std::format("cuModuleLoadDataEx: {}{}{}", d.error_text(rc), log[0] ? " | JIT: " : "", log.data()));
        }
        k.jit_log_ = log.data();
        if (auto c = d.check(d.api().cuModuleGetFunction(&k.fn_, k.mod_, k.cert_.entry.c_str()), "cuModuleGetFunction"); !c) return std::unexpected(c.error());
        return k;
    }
    // The launch contract (`b.params`: kinds, region extents, proof.size bounds) is what launch() enforces; it is trusted
    // only when it is exactly the contract the certificate was issued under (params_digest, bound into cert_digest and
    // re-derived by the TCB from the @axiom signature). Dropped, reordered or relaxed metadata is refused here.
    static std::expected<CudaKernel, std::string> load_verified_ptx(const PtxBuildResult& b) {
        if (b.params.size() != b.cert.param_count) {
            return std::unexpected(std::format("cuda.refused_contract: {} parameter descriptions for a certified kernel with {} .param", b.params.size(),
                                               b.cert.param_count));
        }
        if (b.cert.params_digest == Digest{} || ptx_params_digest(b.params) != b.cert.params_digest) {
            return std::unexpected("cuda.refused_contract: the launch contract metadata differs from the certified params_digest");
        }
        if (b.policy.params_digest != b.cert.params_digest) {
            return std::unexpected("cuda.refused_contract: the verification policy binds a different launch contract");
        }
        if (compute_ptx_disjoint_digest(b.policy.disjoint) != b.cert.disjoint_digest || !ptx_disjoint_mac_valid(b.cert)) {
            return std::unexpected("cuda.refused_contract: the disjoint region contract differs from the certified disjoint_digest");
        }
        auto k = load_verified_ptx(b.cert, b.ptx, b.policy);
        if (k) {
            k->params_ = b.params;
            k->disjoint_ = b.policy.disjoint;
        }
        return k;
    }

    const PtxCertificate& certificate() const noexcept { return cert_; }
    const std::string& jit_log() const noexcept { return jit_log_; }

    // Launches on `stream` (nullptr: the legacy default stream). A grid with a zero dimension is an empty launch.
    // Refused before the driver sees it: a block other than the certified one, a wrong argument count / kind, a u64 above
    // its req proof.size bound (cuda.contract_violation) or a CudaBuffer smaller than the region's declared element count
    // (cuda.region_too_small; raw CudaArg::ptr arguments carry no size and are the caller's responsibility).
    std::expected<void, std::string> launch(const PtxLaunchDims& L, std::span<const CudaArg> args, cu::CUstream stream = nullptr) const {
        if (!fn_) return std::unexpected("cuda.no_kernel");
        for (int k = 0; k < 3; ++k) {
            if (L.block_dim[size_t(k)] != cert_.block_dim[size_t(k)]) {
                return std::unexpected(std::format("cuda.bad_launch: block {}x{}x{} differs from the certified {}x{}x{}", L.block_dim[0], L.block_dim[1], L.block_dim[2],
                                                   cert_.block_dim[0], cert_.block_dim[1], cert_.block_dim[2]));
            }
        }
        if (args.size() != cert_.param_count) return std::unexpected(std::format("cuda.bad_args: {} arguments for {} parameters", args.size(), cert_.param_count));
        // Phase 4.4.5: a kernel loaded without its certified launch contract (the 3-argument load_verified_ptx) cannot have its
        // argument kinds, proof.size bounds or region extents checked: it launches only when it has no parameter at all.
        if (params_.empty() && cert_.param_count != 0) {
            return std::unexpected("cuda.refused_contract: kernel loaded without its certified launch contract (use load_verified_ptx(PtxBuildResult))");
        }
        if (!params_.empty()) {
            for (size_t i = 0; i < args.size(); ++i) {
                using PK = PtxParamInfo::Kind;
                using AK = CudaArg::Kind;
                const PK p = params_[i].kind;
                const AK a = args[i].kind;
                const bool ok = (p == PK::Region || p == PK::RegionMut) ? a == AK::Ptr
                                : p == PK::U64                          ? a == AK::U64
                                : p == PK::I64                          ? a == AK::I64
                                : p == PK::U32                          ? a == AK::U32
                                : p == PK::I32                          ? a == AK::I32
                                : p == PK::F32                          ? a == AK::F32
                                                                        : a == AK::F64;
                if (!ok) return std::unexpected(std::format("cuda.bad_args: argument {} ({}) has the wrong kind", i, params_[i].name));
            }
            // the @axiom contract the static proofs (shared-memory bounds, WCET trip counts) were made under:
            // every u64 within its proof.size bound, every sized region at least its declared element count
            std::map<std::string, uint64_t, std::less<>> vals;
            for (size_t i = 0; i < args.size(); ++i) {
                if (params_[i].kind != PtxParamInfo::Kind::U64) continue;
                if (args[i].bits > params_[i].max_value) {
                    return std::unexpected(std::format("cuda.contract_violation: {} = {} exceeds req proof.size({} <= {})", params_[i].name, args[i].bits,
                                                       params_[i].name, params_[i].max_value));
                }
                vals[params_[i].name] = args[i].bits;
            }
            for (size_t i = 0; i < args.size(); ++i) {
                const PtxParamInfo& p = params_[i];
                if (!p.is_region() || args[i].bytes == UINT64_MAX) continue;
                const auto n = ptx_eval_count(p.count, vals);
                const auto esz = ptx_elem_bytes(p.elem);  // Phase 4.4.5: the exact element size (1 / 2 / 4 / 8 B)
                if (!esz) {
                    return std::unexpected(std::format("cuda.bad_args: region {} has element type '{}' of no known size", p.name, p.elem));
                }
                if (!n || *n > args[i].bytes / *esz) {
                    return std::unexpected(std::format("cuda.region_too_small: {} needs {} x {} ({} elements), the buffer has {} B", p.name, p.count, p.elem,
                                                       n ? std::to_string(*n) : std::string("?"), args[i].bytes));
                }
            }
        }
        if (L.grid_dim[0] == 0 || L.grid_dim[1] == 0 || L.grid_dim[2] == 0) return {};
        // Phase 4.7.5B: req region.disjoint / region.disjoint_all -- before any work reaches the device (an empty grid runs
        // nothing), the declared extents [ptr, ptr + count * elem) of each pair must not overlap (an empty extent overlaps nothing)
        std::map<std::string, uint64_t, std::less<>> sizes;
        for (size_t i = 0; i < args.size() && i < params_.size(); ++i) {
            if (params_[i].kind == PtxParamInfo::Kind::U64) sizes[params_[i].name] = args[i].bits;
        }
        for (const auto& [x, y] : disjoint_) {
            uint64_t lo[2]{}, hi[2]{};
            bool known = true;
            for (int s = 0; s < 2; ++s) {
                const std::string& nm = s == 0 ? x : y;
                size_t i = 0;
                while (i < params_.size() && params_[i].name != nm) ++i;
                const auto n = i < params_.size() ? ptx_eval_count(params_[i].count, sizes) : std::nullopt;
                const auto esz = i < params_.size() ? ptx_elem_bytes(params_[i].elem) : std::nullopt;
                if (!n || !esz || (*esz != 0 && *n > UINT64_MAX / *esz) || args[i].bits > UINT64_MAX - *n * *esz) {
                    known = false;
                    break;
                }
                lo[s] = args[i].bits;
                hi[s] = args[i].bits + *n * *esz;
            }
            if (!known) return std::unexpected(std::format("cuda.contract_violation: the extents of {} and {} (req region.disjoint) cannot be bounded", x, y));
            if (lo[0] < hi[0] && lo[1] < hi[1] && lo[0] < hi[1] && lo[1] < hi[0]) {
                return std::unexpected(std::format("cuda.contract_violation: regions {} and {} overlap (req region.disjoint)", x, y));
            }
        }
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return c;
        std::vector<uint64_t> store(args.size());
        std::vector<void*> ptrs(args.size());
        for (size_t i = 0; i < args.size(); ++i) {
            store[i] = args[i].bits;  // little-endian: a 4-byte parameter reads the low half
            ptrs[i] = &store[i];
        }
        return d.check(d.api().cuLaunchKernel(fn_, L.grid_dim[0], L.grid_dim[1], L.grid_dim[2], L.block_dim[0], L.block_dim[1], L.block_dim[2], 0, stream, ptrs.data(), nullptr),
                       "cuLaunchKernel");
    }
    std::expected<void, std::string> launch(const PtxLaunchDims& L, std::initializer_list<CudaArg> args, cu::CUstream stream = nullptr) const {
        return launch(L, std::span<const CudaArg>(args.begin(), args.size()), stream);
    }

private:
    void reset() noexcept {
        if (mod_) {
            const CudaDriver& d = CudaDriver::instance();
            if (d.make_current()) d.api().cuModuleUnload(mod_);
            mod_ = nullptr;
        }
        fn_ = nullptr;
    }
    cu::CUmodule mod_ = nullptr;
    cu::CUfunction fn_ = nullptr;
    PtxCertificate cert_{};
    std::vector<PtxParamInfo> params_;
    std::vector<std::pair<std::string, std::string>> disjoint_;  // req region.disjoint pairs of the build's policy
    std::string jit_log_;
};

// Launch shape for CUDA arguments (the u64 parameters named by gpu.grid are read from `args`).
inline std::expected<PtxLaunchDims, std::string> ptx_launch_dims(const PtxBuildResult& r, std::span<const CudaArg> args) {
    std::vector<PtxEmuArg> e;
    e.reserve(args.size());
    for (const CudaArg& a : args) {
        PtxEmuArg x;
        x.kind = a.kind == CudaArg::Kind::U64 ? PtxEmuArg::Kind::U64 : a.kind == CudaArg::Kind::U32 ? PtxEmuArg::Kind::U32 : PtxEmuArg::Kind::S64;
        x.bits = a.bits;
        e.push_back(x);
    }
    return ptx_launch_dims(r, std::span<const PtxEmuArg>(e));
}

// ---- Phase 4.1 bridge: GPU producer -> RtTripleBuffer<T> -> hard-real-time reader ----------------------------------
// One frame per step(): `enqueue(stream, frame_device_ptr)` enqueues the GPU work that leaves a complete T at
// frame_device_ptr; the bridge appends an async DtoH copy into page-locked memory, times the step with CUevents,
// waits for the stream, copies the frame into the triple buffer's private back slot and publishes it. The reader side
// (acquire_latest / read_slot) is the wait-free Phase 4.1 protocol, untouched by the GPU.
template <class T>
    requires std::is_trivially_copyable_v<T>
class GpuRtBridge {
public:
    static std::expected<GpuRtBridge, std::string> create(const T& initial = T{}) {
        GpuRtBridge b;
        b.tb_ = std::make_unique<RtTripleBuffer<T>>(initial);
        auto s = CudaStream::create();
        if (!s) return std::unexpected(s.error());
        b.stream_ = std::move(*s);
        auto e0 = CudaEvent::create();
        auto e1 = CudaEvent::create();
        if (!e0) return std::unexpected(e0.error());
        if (!e1) return std::unexpected(e1.error());
        b.start_ = std::move(*e0);
        b.stop_ = std::move(*e1);
        auto dev = CudaBuffer<unsigned char>::create(sizeof(T));
        if (!dev) return std::unexpected(dev.error());
        b.frame_ = std::move(*dev);
        auto pin = CudaPinned<unsigned char>::create(sizeof(T));
        if (!pin) return std::unexpected(pin.error());
        b.pinned_ = std::move(*pin);
        if (auto c = b.frame_.upload(std::span<const unsigned char>(reinterpret_cast<const unsigned char*>(&initial), sizeof(T))); !c) {
            return std::unexpected(c.error());
        }
        return b;
    }

    cu::CUstream stream() const noexcept { return stream_.get(); }
    cu::CUdeviceptr frame_ptr() const noexcept { return frame_.ptr(); }

    // Producer thread. Returns the GPU time of the step (enqueued work + readback) in milliseconds.
    template <class Enqueue>
    std::expected<float, std::string> step(Enqueue&& enqueue) {
        const CudaDriver& d = CudaDriver::instance();
        if (auto c = d.make_current(); !c) return std::unexpected(c.error());
        if (auto c = start_.record(stream_.get()); !c) return std::unexpected(c.error());
        if (auto c = enqueue(stream_.get(), frame_.ptr()); !c) return std::unexpected(c.error());
        if (auto c = frame_.download_async(pinned_.span(), stream_.get()); !c) return std::unexpected(c.error());
        if (auto c = stop_.record(stream_.get()); !c) return std::unexpected(c.error());
        if (auto c = stop_.synchronize(); !c) return std::unexpected(c.error());
        auto ms = stop_.elapsed_ms_since(start_);
        if (!ms) return ms;
        std::memcpy(static_cast<void*>(&tb_->write_slot()), pinned_.data(), sizeof(T));
        tb_->publish();
        published_.fetch_add(1, std::memory_order_release);
        return *ms;
    }

    // Reader thread (wait-free).
    bool acquire_latest() noexcept { return tb_->acquire_latest(); }
    const T& read_slot() const noexcept { return tb_->read_slot(); }
    // Phase 4.4.5: atomic, so a reader thread may poll the count while the producer steps
    uint64_t published() const noexcept { return published_.load(std::memory_order_acquire); }

    GpuRtBridge(GpuRtBridge&& o) noexcept
        : tb_(std::move(o.tb_)), stream_(std::move(o.stream_)), start_(std::move(o.start_)), stop_(std::move(o.stop_)),
          frame_(std::move(o.frame_)), pinned_(std::move(o.pinned_)), published_(o.published_.load(std::memory_order_relaxed)) {}
    GpuRtBridge& operator=(GpuRtBridge&& o) noexcept {
        if (this != &o) {
            tb_ = std::move(o.tb_);
            stream_ = std::move(o.stream_);
            start_ = std::move(o.start_);
            stop_ = std::move(o.stop_);
            frame_ = std::move(o.frame_);
            pinned_ = std::move(o.pinned_);
            published_.store(o.published_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return *this;
    }

private:
    GpuRtBridge() = default;
    std::unique_ptr<RtTripleBuffer<T>> tb_;
    CudaStream stream_;
    CudaEvent start_, stop_;
    CudaBuffer<unsigned char> frame_;
    CudaPinned<unsigned char> pinned_;
    std::atomic<uint64_t> published_{0};
};

}  // namespace jot
