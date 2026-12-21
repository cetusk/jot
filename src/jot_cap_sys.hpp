// jot_cap_sys.hpp -- the host side of the Phase 4.7A capabilities random, tty, the wall clock and cap.net_resolve
//
//   random   Windows: BCryptGenRandom (system preferred generator) of bcrypt.dll, else SystemFunction036 (RtlGenRandom) of
//            advapi32.dll, both loaded from the system directory; Linux: getrandom(2), else /dev/urandom
//   tty      the console / terminal behind stdin and stdout: raw mode = no line buffering, no echo, no signal keys, VT sequences
//            in both directions; the mode found by the first switch is restored by cap.tty_mode(0) and by TtyState's destructor
//   resolve  strict dotted-quad literals, "localhost", else getaddrinfo()
// Included by jot_cap_io.hpp after the system headers.
#pragma once

#ifndef _WIN32
#include <netdb.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <termios.h>
#include <time.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jot::cap_detail {

// ---- cap.random_bytes ----------------------------------------------------------------------------------------------------
inline bool os_random(uint8_t* to, uint64_t len) noexcept {
#ifdef _WIN32
    using GenRandom = LONG(WINAPI*)(void*, PUCHAR, ULONG, ULONG);
    using RtlGenRandom = BOOLEAN(APIENTRY*)(PVOID, ULONG);
    struct Source {
        GenRandom gen = nullptr;
        RtlGenRandom rtl = nullptr;
    };
    static const Source src = [] {
        const auto find = [](const wchar_t* dll, const char* name) -> void* {
            const HMODULE m = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            return m == nullptr ? nullptr : reinterpret_cast<void*>(GetProcAddress(m, name));
        };
        Source s;
        s.gen = reinterpret_cast<GenRandom>(find(L"bcrypt.dll", "BCryptGenRandom"));
        s.rtl = reinterpret_cast<RtlGenRandom>(find(L"advapi32.dll", "SystemFunction036"));
        return s;
    }();
    for (uint64_t done = 0; done < len;) {
        const ULONG n = ULONG(std::min<uint64_t>(len - done, 1u << 20));
        constexpr ULONG kSystemPreferred = 2;  // BCRYPT_USE_SYSTEM_PREFERRED_RNG
        if (!(src.gen != nullptr && src.gen(nullptr, to + done, n, kSystemPreferred) == 0) && !(src.rtl != nullptr && src.rtl(to + done, n))) {
            return false;
        }
        done += n;
    }
    return true;
#else
    uint64_t done = 0;
#ifdef SYS_getrandom
    while (done < len) {
        const long n = ::syscall(SYS_getrandom, to + done, size_t(std::min<uint64_t>(len - done, 1u << 20)), 0u);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;  // no such system call (or filtered): the device below
        done += uint64_t(n);
    }
#endif
    if (done == len) return true;
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    while (done < len) {
        const ssize_t n = ::read(fd, to + done, size_t(std::min<uint64_t>(len - done, 1u << 20)));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += uint64_t(n);
    }
    ::close(fd);
    return done == len;
#endif
}

// ---- cap.clock_wall_ns: nanoseconds since 1970-01-01 UTC --------------------------------------------------------------------
inline std::optional<uint64_t> wall_ns() noexcept {
#ifdef _WIN32
    FILETIME ft{};
    GetSystemTimeAsFileTime(&ft);
    const uint64_t t = (uint64_t(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    constexpr uint64_t kUnixEpoch = 116'444'736'000'000'000ull;  // 1970 in 100 ns ticks since 1601
    return (t - kUnixEpoch) * 100;
#else
    timespec ts{};
    if (::clock_gettime(CLOCK_REALTIME, &ts) != 0) return std::nullopt;
    return uint64_t(ts.tv_sec) * 1'000'000'000u + uint64_t(ts.tv_nsec);
#endif
}

// ---- cap.tty_* ---------------------------------------------------------------------------------------------------------------
class TtyState {
public:
    TtyState() = default;
    TtyState(const TtyState&) = delete;
    TtyState& operator=(const TtyState&) = delete;
    ~TtyState() { restore(); }

    // 1 the terminal's mode was switched, 0 stdin is no terminal (or there is nothing to restore), -1 the system refused
    int raw() noexcept {
#ifdef _WIN32
        const HANDLE in = GetStdHandle(STD_INPUT_HANDLE), out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mi = 0, mo = 0;
        if (!GetConsoleMode(in, &mi)) return 0;
        const bool has_out = GetConsoleMode(out, &mo) != 0;
        if (!saved_) in_mode_ = mi, out_mode_ = mo, has_out_ = has_out, saved_ = true;
        constexpr DWORD kCooked = ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT;
        if (!SetConsoleMode(in, (mi & ~kCooked) | ENABLE_VIRTUAL_TERMINAL_INPUT)) return -1;
        if (has_out && !SetConsoleMode(out, mo | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) return -1;
        return 1;
#else
        termios t{};
        if (::tcgetattr(0, &t) != 0) return 0;
        if (!saved_) mode_ = t, saved_ = true;
        t.c_iflag &= ~tcflag_t(IGNBRK | BRKINT | PARMRK | ISTRIP | INLCR | IGNCR | ICRNL | IXON);
        t.c_lflag &= ~tcflag_t(ECHO | ECHONL | ICANON | ISIG | IEXTEN);
        t.c_cc[VMIN] = 1;
        t.c_cc[VTIME] = 0;
        return ::tcsetattr(0, TCSANOW, &t) == 0 ? 1 : -1;
#endif
    }
    int restore() noexcept {
        if (!saved_) return 0;
        saved_ = false;
#ifdef _WIN32
        const bool ok = SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), in_mode_) != 0;
        return (has_out_ && !SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), out_mode_)) || !ok ? -1 : 1;
#else
        return ::tcsetattr(0, TCSANOW, &mode_) == 0 ? 1 : -1;
#endif
    }

    // One byte of stdin: 0..255, kTimeout nothing within one slice of `ms` milliseconds, kEnd end of input or an error.
    static constexpr int kTimeout = -1, kEnd = -2;
    int key(int ms) noexcept {
#ifdef _WIN32
        const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
        if (pending_n_ != 0) return pop();
        DWORD mode = 0;
        if (GetConsoleMode(in, &mode)) {
            if (WaitForSingleObject(in, DWORD(ms)) != WAIT_OBJECT_0) return kTimeout;
            for (DWORD n = 0; GetNumberOfConsoleInputEvents(in, &n) && n != 0;) {  // what is there never blocks
                INPUT_RECORD r{};
                if (!ReadConsoleInputW(in, &r, 1, &n) || n != 1) return kEnd;
                const wchar_t ch = r.Event.KeyEvent.uChar.UnicodeChar;
                if (r.EventType != KEY_EVENT || !r.Event.KeyEvent.bKeyDown || ch == 0) continue;
                push(uint32_t(ch));
                if (pending_n_ != 0) return pop();
            }
            return kTimeout;
        }
        if (GetFileType(in) == FILE_TYPE_PIPE) {
            DWORD avail = 0;
            if (!PeekNamedPipe(in, nullptr, 0, nullptr, &avail, nullptr)) return kEnd;
            if (avail == 0) {
                Sleep(DWORD(ms));
                return kTimeout;
            }
        }
        uint8_t b = 0;
        DWORD got = 0;
        return ReadFile(in, &b, 1, &got, nullptr) && got == 1 ? int(b) : kEnd;
#else
        pollfd pf{0, POLLIN, 0};
        const int r = ::poll(&pf, 1, ms);
        if (r == 0 || (r < 0 && errno == EINTR)) return kTimeout;
        if (r < 0 || (pf.revents & POLLNVAL) != 0) return kEnd;
        uint8_t b = 0;
        const ssize_t n = ::read(0, &b, 1);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) return kTimeout;
        return n == 1 ? int(b) : kEnd;
#endif
    }

    // columns and rows of the terminal behind stdout, or 80 x 24
    static void size(uint64_t out[2]) noexcept {
        out[0] = 80, out[1] = 24;
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO i{};
        if (!GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &i)) return;
        const int w = i.srWindow.Right - i.srWindow.Left + 1, h = i.srWindow.Bottom - i.srWindow.Top + 1;
#else
        winsize i{};
        if (::ioctl(1, TIOCGWINSZ, &i) != 0) return;
        const int w = i.ws_col, h = i.ws_row;
#endif
        if (w > 0 && h > 0) out[0] = uint64_t(w), out[1] = uint64_t(h);
    }

private:
    bool saved_ = false;
#ifdef _WIN32
    DWORD in_mode_ = 0, out_mode_ = 0;
    bool has_out_ = false;
    uint32_t pending_ = 0, pending_n_ = 0;  // the UTF-8 bytes of the last key not read yet, first byte lowest
    uint32_t high_ = 0;                     // a high surrogate waiting for its low half
    int pop() noexcept {
        const int b = int(pending_ & 0xFF);
        pending_ >>= 8;
        --pending_n_;
        return b;
    }
    void push(uint32_t ch) noexcept {
        if (ch >= 0xD800 && ch < 0xDC00) {
            high_ = ch;
            return;
        }
        if (ch >= 0xDC00 && ch < 0xE000) ch = high_ != 0 ? 0x10000 + ((high_ - 0xD800) << 10) + (ch - 0xDC00) : 0xFFFD;
        high_ = 0;
        const auto tail = [&](unsigned shift) { return 0x80 | ((ch >> shift) & 0x3F); };
        if (ch < 0x80) pending_ = ch, pending_n_ = 1;
        else if (ch < 0x800) pending_ = (0xC0 | (ch >> 6)) | (tail(0) << 8), pending_n_ = 2;
        else if (ch < 0x10000) pending_ = (0xE0 | (ch >> 12)) | (tail(6) << 8) | (tail(0) << 16), pending_n_ = 3;
        else pending_ = (0xF0 | (ch >> 18)) | (tail(12) << 8) | (tail(6) << 16) | (tail(0) << 24), pending_n_ = 4;
    }
#else
    termios mode_{};
#endif
};

// ---- cap.net_resolve ----------------------------------------------------------------------------------------------------------
// a.b.c.d with four decimal numbers 0..255 and no superfluous leading zero (which some resolvers read as octal)
inline std::optional<uint32_t> parse_ipv4(std::string_view s) noexcept {
    uint32_t ip = 0;
    for (int part = 0; part < 4; ++part) {
        uint32_t v = 0;
        size_t n = 0;
        while (n < s.size() && n < 4 && s[n] >= '0' && s[n] <= '9') v = v * 10 + uint32_t(s[n++] - '0');
        if (n == 0 || n > 3 || v > 255 || (n > 1 && s[0] == '0')) return std::nullopt;
        s.remove_prefix(n);
        ip = (ip << 8) | v;
        if (part < 3) {
            if (s.empty() || s[0] != '.') return std::nullopt;
            s.remove_prefix(1);
        }
    }
    return s.empty() ? std::optional(ip) : std::nullopt;
}
// Letters, digits, '-' and '_' in labels of 1..63 bytes; the last label is no number, decimal or 0x..., because some resolvers
// read such names as addresses (127.1, 0x7f000001).
inline bool host_name_ok(std::string_view s) noexcept {
    if (s.empty() || s.size() > kNetResolveHostMax) return false;
    if (s.back() == '.') s.remove_suffix(1);
    size_t label = 0;
    bool decimal = true, hex = false;
    char prev = 0;
    for (const char ch : s) {
        if (ch == '.') {
            if (label == 0) return false;
            label = 0;
            continue;
        }
        const bool digit = ch >= '0' && ch <= '9';
        if (!digit && !(ch >= 'a' && ch <= 'z') && !(ch >= 'A' && ch <= 'Z') && ch != '-' && ch != '_') return false;
        if (label == 0) decimal = true, hex = false;
        decimal = decimal && digit;
        if (label == 1 && prev == '0' && (ch == 'x' || ch == 'X')) hex = true;
        prev = ch;
        if (++label > 63) return false;
    }
    return label != 0 && !decimal && !hex;
}
// The IPv4 addresses of a checked host name, in host order; an empty list: the name does not exist or has none. nullopt: the
// lookup failed.
inline std::optional<std::vector<uint32_t>> lookup_ipv4(const std::string& name) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* list = nullptr;
    const int r = ::getaddrinfo(name.c_str(), nullptr, &hints, &list);
    std::vector<uint32_t> out;
    if (r != 0) {
        bool none = r == EAI_NONAME;
#ifdef _WIN32
        none = none || r == WSANO_DATA;
#elif defined(EAI_NODATA)
        none = none || r == EAI_NODATA;
#endif
        return none ? std::optional(out) : std::nullopt;
    }
    for (const addrinfo* a = list; a != nullptr; a = a->ai_next) {
        if (a->ai_family != AF_INET || a->ai_addrlen < sizeof(sockaddr_in)) continue;
        sockaddr_in sa{};
        std::memcpy(&sa, a->ai_addr, sizeof(sa));
        const uint32_t ip = ntohl(sa.sin_addr.s_addr);
        if (std::find(out.begin(), out.end(), ip) == out.end()) out.push_back(ip);
    }
    ::freeaddrinfo(list);
    return out;
}

}  // namespace jot::cap_detail
