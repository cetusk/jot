// jot_crypto.hpp -- key material and MAC primitives shared by the contract gate, the hybrid report mint and the
// proof cache (Phase 4.6B, C1): the OS CSPRNG, HMAC-SHA256, constant-time comparison and zeroization.
#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// bcrypt.h needs windows.h first.
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "jot_ir.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>

namespace jot {

// Equality in time that depends on the length only. The accumulator is volatile, so the compiler can neither
// leave the loop early nor turn it into a memcmp.
[[nodiscard]] inline bool ct_memeq(std::span<const uint8_t> a, std::span<const uint8_t> b) noexcept {
    if (a.size() != b.size()) return false;
    volatile uint64_t diff = 0;
    size_t i = 0;
    for (; a.size() - i >= 8; i += 8) {
        uint64_t x, y;
        std::memcpy(&x, a.data() + i, 8);
        std::memcpy(&y, b.data() + i, 8);
        diff = diff | (x ^ y);
    }
    for (; i < a.size(); ++i) diff = diff | uint64_t(a[i] ^ b[i]);
    return diff == 0;
}

// Fills `out` from the operating system's CSPRNG (BCryptGenRandom with the system-preferred generator; getrandom(2), or
// /dev/urandom on a kernel without it), in pieces of at most 1 MiB. False: no randomness, the contents must not be used.
// The one CSPRNG of the toolchain (Phase 4.7.5B): the contract gate and report keys, the proof cache, cap.random_bytes
// (jot_cap_sys.hpp) and the names of jot build's temporary files.
[[nodiscard]] inline bool os_random(std::span<uint8_t> out) noexcept {
    constexpr size_t kPiece = size_t(1) << 20;
#ifdef _WIN32
    for (size_t done = 0; done < out.size();) {
        const size_t n = out.size() - done < kPiece ? out.size() - done : kPiece;
        if (BCryptGenRandom(nullptr, out.data() + done, ULONG(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0) return false;
        done += n;
    }
    return true;
#else
    size_t n = 0;
    while (n < out.size()) {
        const ssize_t got = ::getrandom(out.data() + n, out.size() - n < kPiece ? out.size() - n : kPiece, 0);
        if (got > 0) n += size_t(got);
        else if (got == 0 || errno != EINTR) break;
    }
    if (n == out.size()) return true;
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) == 0 && S_ISCHR(st.st_mode)) {
        while (n < out.size()) {
            const ssize_t got = ::read(fd, out.data() + n, out.size() - n < kPiece ? out.size() - n : kPiece);
            if (got > 0) n += size_t(got);
            else if (got == 0 || errno != EINTR) break;
        }
    }
    ::close(fd);
    return n == out.size();
#endif
}

// A fresh 256-bit key for one process and one purpose. A process without a CSPRNG has no way to authenticate
// anything it derives, so it stops here rather than running with a guessable key.
[[nodiscard]] inline Digest random_key() noexcept {
    Digest key{};
    if (!os_random(key)) {
        std::fputs("jot: the operating system provides no random numbers\n", stderr);
        std::abort();
    }
    return key;
}

// HMAC-SHA256 (RFC 2104) with a 256-bit key. `absorb(h)` feeds the message to the inner hash.
template <class Absorb>
[[nodiscard]] Digest hmac_sha256(const Digest& key, Absorb&& absorb) {
    std::array<uint8_t, 64> pad{};
    for (size_t i = 0; i < pad.size(); ++i) pad[i] = uint8_t((i < key.size() ? key[i] : 0) ^ 0x36);
    Sha256 inner;
    inner.update(pad);
    absorb(inner);
    const Digest d = inner.finish();
    for (uint8_t& b : pad) b ^= uint8_t(0x36 ^ 0x5c);
    Sha256 outer;
    outer.update(pad);
    outer.update(d);
    secure_zero(pad.data(), pad.size());
    return outer.finish();
}

}  // namespace jot
