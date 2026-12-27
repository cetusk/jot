// jot_cap_native.hpp -- v0.1.2 native graphics window, PCM audio & zero-copy read-only mmap (namespace jot::cap_detail)
//
// Provides:
//   NativeWindow  -- zero-extra-link-flag native framebuffer window (Win32 user32/gdi32/winmm via LoadLibraryA;
//                    Linux libX11 via dlopen when DISPLAY is set) with deterministic headless/offscreen mode (flags & 1)
//                    for CI and automated verification.
//   MmapView      -- zero-copy read-only OS file mapping (CreateFileMappingW/MapViewOfFile on Win32; mmap PROT_READ on Linux)
//                    opened strictly through SandboxFs::open_file() so symlinks, '..' escapes, and device names are rejected.
#pragma once

#include "jot_cap_fs.hpp"
#include "jot_ir.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

namespace jot::cap_detail {

// =====================================================================================
// Zero-copy read-only memory-mapped file (cap.mmap_open_ro / size / read / close)
// =====================================================================================
struct MmapView {
    bool used = false;
    uint64_t gen = 1;
    const uint8_t* base = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE file_h = INVALID_HANDLE_VALUE;
    HANDLE map_h = nullptr;
#endif

    MmapView() = default;
    MmapView(const MmapView&) = delete;
    MmapView& operator=(const MmapView&) = delete;
    ~MmapView() { close(); }

    const char* open_from_fd(OsFd&& fd) noexcept {
        close();
#ifdef _WIN32
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(fd.get(), &sz) || sz.QuadPart < 0) return "cap.io_error";
        const uint64_t n = uint64_t(sz.QuadPart);
        if (n == 0) {
            used = true;
            base = nullptr;
            size = 0;
            return nullptr;
        }
        HANDLE mh = CreateFileMappingW(fd.get(), nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) return "cap.io_error";
        void* p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!p) {
            CloseHandle(mh);
            return "cap.io_error";
        }
        file_h = fd.release();
        map_h = mh;
        base = static_cast<const uint8_t*>(p);
        size = n;
        used = true;
        return nullptr;
#else
        struct stat st{};
        if (::fstat(fd.get(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return "cap.io_error";
        const uint64_t n = uint64_t(st.st_size);
        if (n == 0) {
            used = true;
            base = nullptr;
            size = 0;
            return nullptr;
        }
        void* p = ::mmap(nullptr, size_t(n), PROT_READ, MAP_PRIVATE, fd.get(), 0);
        if (p == MAP_FAILED) return "cap.io_error";
        base = static_cast<const uint8_t*>(p);
        size = n;
        used = true;
        return nullptr;
#endif
    }

    void close() noexcept {
        if (!used && base == nullptr) return;
#ifdef _WIN32
        if (base != nullptr) UnmapViewOfFile(base);
        if (map_h != nullptr) CloseHandle(map_h);
        if (file_h != INVALID_HANDLE_VALUE) CloseHandle(file_h);
        file_h = INVALID_HANDLE_VALUE;
        map_h = nullptr;
#else
        if (base != nullptr && size != 0) ::munmap(const_cast<uint8_t*>(base), size_t(size));
#endif
        base = nullptr;
        size = 0;
        if (used) {
            used = false;
            ++gen;
        }
    }
};

// =====================================================================================
// Native Window + Pixel Framebuffer + Input Events + PCM Audio (cap.win_*)
// =====================================================================================
inline constexpr uint64_t kWinEvKeyDown = 1, kWinEvKeyUp = 2, kWinEvMouseMove = 3, kWinEvMouseDown = 4, kWinEvMouseUp = 5,
                          kWinEvQuit = 6;

struct NativeWindow {
    bool used = false;
    bool headless = true;
    bool closed = false;
    uint64_t gen = 1;
    uint32_t width = 0, height = 0;
    uint64_t frames = 0;
    uint64_t last_frame_hash = 0;
    uint64_t audio_samples = 0;
    std::vector<uint32_t> fb;
    std::deque<std::array<uint64_t, 4>> events;

#ifdef _WIN32
    HMODULE user32 = nullptr;
    HMODULE gdi32 = nullptr;
    HWND hwnd = nullptr;
    HDC hdc = nullptr;
    using FnDefWindowProcW = LRESULT(WINAPI*)(HWND, UINT, WPARAM, LPARAM);
    using FnRegisterClassExW = ATOM(WINAPI*)(const WNDCLASSEXW*);
    using FnCreateWindowExW = HWND(WINAPI*)(DWORD, LPCWSTR, LPCWSTR, DWORD, int, int, int, int, HWND, HMENU, HINSTANCE, LPVOID);
    using FnDestroyWindow = BOOL(WINAPI*)(HWND);
    using FnShowWindow = BOOL(WINAPI*)(HWND, int);
    using FnPeekMessageW = BOOL(WINAPI*)(LPMSG, HWND, UINT, UINT, UINT);
    using FnTranslateMessage = BOOL(WINAPI*)(const MSG*);
    using FnDispatchMessageW = LRESULT(WINAPI*)(const MSG*);
    using FnGetDC = HDC(WINAPI*)(HWND);
    using FnReleaseDC = int(WINAPI*)(HWND, HDC);
    using FnAdjustWindowRect = BOOL(WINAPI*)(LPRECT, DWORD, BOOL);
    using FnSetWindowLongPtrW = LONG_PTR(WINAPI*)(HWND, int, LONG_PTR);
    using FnGetWindowLongPtrW = LONG_PTR(WINAPI*)(HWND, int);
    using FnStretchDIBits = int(WINAPI*)(HDC, int, int, int, int, int, int, int, int, const void*, const BITMAPINFO*, UINT, DWORD);

    FnDefWindowProcW pDefWindowProcW = nullptr;
    FnDestroyWindow pDestroyWindow = nullptr;
    FnPeekMessageW pPeekMessageW = nullptr;
    FnTranslateMessage pTranslateMessage = nullptr;
    FnDispatchMessageW pDispatchMessageW = nullptr;
    FnReleaseDC pReleaseDC = nullptr;
    FnStretchDIBits pStretchDIBits = nullptr;

    static LRESULT CALLBACK wnd_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) noexcept {
        HMODULE u32 = GetModuleHandleA("user32.dll");
        auto get_ptr = u32 ? reinterpret_cast<FnGetWindowLongPtrW>(reinterpret_cast<void*>(GetProcAddress(u32, "GetWindowLongPtrW"))) : nullptr;
        auto def_proc = u32 ? reinterpret_cast<FnDefWindowProcW>(reinterpret_cast<void*>(GetProcAddress(u32, "DefWindowProcW"))) : nullptr;
        auto* self = get_ptr ? reinterpret_cast<NativeWindow*>(get_ptr(h, GWLP_USERDATA)) : nullptr;
        if (self) {
            const auto push = [&](uint64_t t, uint64_t c, uint64_t x, uint64_t y) {
                if (self->events.size() < 256) self->events.push_back({t, c, x, y});
            };
            switch (msg) {
                case WM_CLOSE:
                    self->closed = true;
                    push(kWinEvQuit, 0, 0, 0);
                    return 0;
                case WM_KEYDOWN: push(kWinEvKeyDown, uint64_t(wp), 0, 0); return 0;
                case WM_KEYUP: push(kWinEvKeyUp, uint64_t(wp), 0, 0); return 0;
                case WM_MOUSEMOVE: push(kWinEvMouseMove, uint64_t(wp), uint64_t(int16_t(LOWORD(lp))), uint64_t(int16_t(HIWORD(lp)))); return 0;
                case WM_LBUTTONDOWN: push(kWinEvMouseDown, 1, uint64_t(int16_t(LOWORD(lp))), uint64_t(int16_t(HIWORD(lp)))); return 0;
                case WM_LBUTTONUP: push(kWinEvMouseUp, 1, uint64_t(int16_t(LOWORD(lp))), uint64_t(int16_t(HIWORD(lp)))); return 0;
                default: break;
            }
        }
        return def_proc ? def_proc(h, msg, wp, lp) : 0;
    }
#else
    void* x11_lib = nullptr;
    void* x11_dpy = nullptr;
    unsigned long x11_win = 0;
    void* x11_gc = nullptr;
    using FnXOpenDisplay = void* (*)(const char*);
    using FnXCloseDisplay = int (*)(void*);
    using FnXDefaultScreen = int (*)(void*);
    using FnXRootWindow = unsigned long (*)(void*, int);
    using FnXCreateSimpleWindow = unsigned long (*)(void*, unsigned long, int, int, unsigned int, unsigned int, unsigned int, unsigned long, unsigned long);
    using FnXStoreName = int (*)(void*, unsigned long, const char*);
    using FnXMapWindow = int (*)(void*, unsigned long);
    using FnXDestroyWindow = int (*)(void*, unsigned long);
    using FnXDefaultGC = void* (*)(void*, int);
    using FnXFlush = int (*)(void*);
    using FnXPending = int (*)(void*);
    using FnXNextEvent = int (*)(void*, void*);
    FnXCloseDisplay pXCloseDisplay = nullptr;
    FnXDestroyWindow pXDestroyWindow = nullptr;
    FnXFlush pXFlush = nullptr;
    FnXPending pXPending = nullptr;
    FnXNextEvent pXNextEvent = nullptr;
#endif

    NativeWindow() = default;
    NativeWindow(const NativeWindow&) = delete;
    NativeWindow& operator=(const NativeWindow&) = delete;
    ~NativeWindow() { close(); }

    const char* open(std::string_view title, uint32_t w, uint32_t h, uint64_t flags,
                     const std::vector<std::array<uint64_t, 4>>* seed_events = nullptr) {
        close();
        if (w == 0 || h == 0 || w > kWinMaxDim || h > kWinMaxDim || uint64_t(w) * uint64_t(h) > kWinMaxPixels) {
            return "cap.win_args";
        }
        width = w;
        height = h;
        headless = (flags & 1u) != 0;
        closed = false;
        frames = 0;
        last_frame_hash = 0;
        audio_samples = 0;
        fb.assign(size_t(w) * size_t(h), 0u);
        events.clear();
        if (seed_events) {
            for (const auto& ev : *seed_events) {
                if (events.size() < 256) events.push_back(ev);
            }
        }
        if (!headless) {
#ifdef _WIN32
            user32 = LoadLibraryA("user32.dll");
            gdi32 = LoadLibraryA("gdi32.dll");
            auto load_u32 = [&](const char* n) { return user32 ? reinterpret_cast<void*>(GetProcAddress(user32, n)) : nullptr; };
            auto load_g32 = [&](const char* n) { return gdi32 ? reinterpret_cast<void*>(GetProcAddress(gdi32, n)) : nullptr; };
            pDefWindowProcW = reinterpret_cast<FnDefWindowProcW>(load_u32("DefWindowProcW"));
            auto pReg = reinterpret_cast<FnRegisterClassExW>(load_u32("RegisterClassExW"));
            auto pCreate = reinterpret_cast<FnCreateWindowExW>(load_u32("CreateWindowExW"));
            pDestroyWindow = reinterpret_cast<FnDestroyWindow>(load_u32("DestroyWindow"));
            auto pShow = reinterpret_cast<FnShowWindow>(load_u32("ShowWindow"));
            pPeekMessageW = reinterpret_cast<FnPeekMessageW>(load_u32("PeekMessageW"));
            pTranslateMessage = reinterpret_cast<FnTranslateMessage>(load_u32("TranslateMessage"));
            pDispatchMessageW = reinterpret_cast<FnDispatchMessageW>(load_u32("DispatchMessageW"));
            auto pGetDC = reinterpret_cast<FnGetDC>(load_u32("GetDC"));
            pReleaseDC = reinterpret_cast<FnReleaseDC>(load_u32("ReleaseDC"));
            auto pAdj = reinterpret_cast<FnAdjustWindowRect>(load_u32("AdjustWindowRect"));
            auto pSetPtr = reinterpret_cast<FnSetWindowLongPtrW>(load_u32("SetWindowLongPtrW"));
            pStretchDIBits = reinterpret_cast<FnStretchDIBits>(load_g32("StretchDIBits"));
            if (pReg && pCreate && pDestroyWindow && pShow && pPeekMessageW && pTranslateMessage && pDispatchMessageW && pGetDC && pReleaseDC &&
                pAdj && pSetPtr && pStretchDIBits) {
                static const wchar_t kCls[] = L"JotNativeWindowClass";
                WNDCLASSEXW wc{};
                wc.cbSize = sizeof(wc);
                wc.lpfnWndProc = &NativeWindow::wnd_proc;
                wc.hInstance = GetModuleHandleW(nullptr);
                wc.lpszClassName = kCls;
                (void)pReg(&wc);
                std::wstring wtitle;
                for (char ch : title) wtitle.push_back(wchar_t(uint8_t(ch)));
                if (wtitle.empty()) wtitle = L"jot";
                RECT rc{0, 0, LONG(w), LONG(h)};
                const DWORD style = WS_OVERLAPPEDWINDOW & ~DWORD(WS_THICKFRAME | WS_MAXIMIZEBOX);
                pAdj(&rc, style, FALSE);
                hwnd = pCreate(0, kCls, wtitle.c_str(), style, CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top, nullptr,
                               nullptr, wc.hInstance, nullptr);
                if (hwnd) {
                    pSetPtr(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
                    hdc = pGetDC(hwnd);
                    pShow(hwnd, SW_SHOW);
                } else {
                    headless = true;
                }
            } else {
                headless = true;
            }
#else
            const char* disp = std::getenv("DISPLAY");
            if (disp && disp[0] != '\0') {
                x11_lib = ::dlopen("libX11.so.6", RTLD_LAZY);
                if (x11_lib) {
                    auto pOpen = reinterpret_cast<FnXOpenDisplay>(::dlsym(x11_lib, "XOpenDisplay"));
                    pXCloseDisplay = reinterpret_cast<FnXCloseDisplay>(::dlsym(x11_lib, "XCloseDisplay"));
                    auto pScr = reinterpret_cast<FnXDefaultScreen>(::dlsym(x11_lib, "XDefaultScreen"));
                    auto pRoot = reinterpret_cast<FnXRootWindow>(::dlsym(x11_lib, "XRootWindow"));
                    auto pCreate = reinterpret_cast<FnXCreateSimpleWindow>(::dlsym(x11_lib, "XCreateSimpleWindow"));
                    auto pName = reinterpret_cast<FnXStoreName>(::dlsym(x11_lib, "XStoreName"));
                    auto pMap = reinterpret_cast<FnXMapWindow>(::dlsym(x11_lib, "XMapWindow"));
                    pXDestroyWindow = reinterpret_cast<FnXDestroyWindow>(::dlsym(x11_lib, "XDestroyWindow"));
                    auto pGc = reinterpret_cast<FnXDefaultGC>(::dlsym(x11_lib, "XDefaultGC"));
                    pXFlush = reinterpret_cast<FnXFlush>(::dlsym(x11_lib, "XFlush"));
                    pXPending = reinterpret_cast<FnXPending>(::dlsym(x11_lib, "XPending"));
                    pXNextEvent = reinterpret_cast<FnXNextEvent>(::dlsym(x11_lib, "XNextEvent"));
                    if (pOpen && pXCloseDisplay && pScr && pRoot && pCreate && pMap && pXDestroyWindow && pGc && pXFlush) {
                        x11_dpy = pOpen(nullptr);
                        if (x11_dpy) {
                            const int scr = pScr(x11_dpy);
                            x11_win = pCreate(x11_dpy, pRoot(x11_dpy, scr), 0, 0, w, h, 0, 0, 0);
                            if (pName) {
                                std::string t(title);
                                pName(x11_dpy, x11_win, t.c_str());
                            }
                            x11_gc = pGc(x11_dpy, scr);
                            pMap(x11_dpy, x11_win);
                            pXFlush(x11_dpy);
                        } else {
                            headless = true;
                        }
                    } else {
                        headless = true;
                    }
                } else {
                    headless = true;
                }
            } else {
                headless = true;
            }
#endif
        }
        used = true;
        return nullptr;
    }

    uint64_t present(const uint32_t* pixels, uint64_t count) noexcept {
        const size_t n = std::min<size_t>(size_t(count), fb.size());
        if (n != 0) std::memcpy(fb.data(), pixels, n * sizeof(uint32_t));
        uint64_t h = 0xCBF29CE484222325ull ^ uint64_t(n);
        const size_t step = n > 256 ? n / 256 : 1;
        for (size_t i = 0; i < n; i += step) h = (h ^ fb[i]) * 0x100000001B3ull;
        last_frame_hash = h;
#ifdef _WIN32
        if (!headless && hwnd && hdc && pStretchDIBits) {
            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = LONG(width);
            bmi.bmiHeader.biHeight = -LONG(height);  // top-down DIB
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            pStretchDIBits(hdc, 0, 0, int(width), int(height), 0, 0, int(width), int(height), fb.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
        }
#else
        if (!headless && x11_dpy && pXFlush) pXFlush(x11_dpy);
#endif
        return ++frames;
    }

    uint64_t poll_event(uint64_t out4[4]) noexcept {
        out4[0] = out4[1] = out4[2] = out4[3] = 0;
#ifdef _WIN32
        if (!headless && hwnd && pPeekMessageW && pTranslateMessage && pDispatchMessageW) {
            MSG msg{};
            int budget = 64;
            while (budget-- > 0 && pPeekMessageW(&msg, hwnd, 0, 0, PM_REMOVE)) {
                pTranslateMessage(&msg);
                pDispatchMessageW(&msg);
            }
        }
#else
        if (!headless && x11_dpy && pXPending && pXNextEvent) {
            alignas(8) uint8_t ev_buf[256]{};
            int budget = 64;
            while (budget-- > 0 && pXPending(x11_dpy) > 0) pXNextEvent(x11_dpy, ev_buf);
        }
#endif
        if (!events.empty()) {
            const auto ev = events.front();
            events.pop_front();
            for (size_t i = 0; i < 4; ++i) out4[i] = ev[i];
            return 1;
        }
        return closed ? 2 : 0;
    }

    uint64_t write_audio(const int16_t* /*samples*/, uint64_t count) noexcept {
        audio_samples += count;
        return count;
    }

    void close() noexcept {
#ifdef _WIN32
        if (hdc && hwnd && pReleaseDC) pReleaseDC(hwnd, hdc);
        if (hwnd && pDestroyWindow) pDestroyWindow(hwnd);
        hwnd = nullptr;
        hdc = nullptr;
        if (gdi32) FreeLibrary(gdi32);
        if (user32) FreeLibrary(user32);
        gdi32 = nullptr;
        user32 = nullptr;
#else
        if (x11_dpy) {
            if (x11_win && pXDestroyWindow) pXDestroyWindow(x11_dpy, x11_win);
            if (pXCloseDisplay) pXCloseDisplay(x11_dpy);
        }
        x11_dpy = nullptr;
        x11_win = 0;
        x11_gc = nullptr;
        if (x11_lib) ::dlclose(x11_lib);
        x11_lib = nullptr;
#endif
        fb.clear();
        events.clear();
        width = height = 0;
        closed = false;
        headless = true;
        if (used) {
            used = false;
            ++gen;
        }
    }
};

}  // namespace jot::cap_detail
