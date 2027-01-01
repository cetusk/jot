// jot_cap_fs.hpp -- the host side of cap.fs_*: every path is walked from an open sandbox root (Phase 4.6B, H1)
//
// A path that is resolved to a string first and opened by that string later can be redirected in between by renaming a
// directory or planting a link. Here nothing is ever opened by a path that another process could change under us:
//
//   Linux    openat() one component at a time from an O_PATH descriptor of the root, every step O_NOFOLLOW; the operation
//            itself (openat, mkdirat, unlinkat, renameat, fstatat, fchmod) works on the parent's or the file's own descriptor.
//   Windows  every directory from the root to the parent is held open without FILE_SHARE_DELETE, so none of them can be
//            renamed, deleted or replaced while the operation runs; each is opened as itself (FILE_FLAG_OPEN_REPARSE_POINT)
//            and refused if it is a junction or a link, and so is the file. Its final path must still lie below the root's.
//
// Symbolic links and reparse points below the root are refused, wherever they lead. Data operations admit regular files on
// a disk only (no FIFO, socket, device or pipe), and truncate only after that check.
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
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "jot_ir.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace jot {

namespace cap_detail {

#ifdef _WIN32
// A FILETIME (100 ns ticks since 1601) in nanoseconds since 1970-01-01 UTC; a time before 1970 is 0 (the wall clock and
// file modification times of the capability layer)
inline uint64_t filetime_to_unix_ns(const FILETIME& ft) noexcept {
    constexpr uint64_t kUnixEpoch = 116'444'736'000'000'000ull;  // 1970 in 100 ns ticks since 1601
    const uint64_t t = (uint64_t(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    return t > kUnixEpoch ? (t - kUnixEpoch) * 100 : 0;
}
#endif

inline bool same_component(const std::filesystem::path& a, const std::filesystem::path& b) {
#ifdef _WIN32
    const std::wstring &x = a.native(), &y = b.native();
    return CompareStringOrdinal(x.data(), int(x.size()), y.data(), int(y.size()), TRUE) == CSTR_EQUAL;
#else
    return a == b;
#endif
}

// The components of a sandbox-relative path, without empty ones and "."; an error names the rule it breaks: no NUL byte, no
// leading separator (absolute, UNC, \\?\), no ':' (drive letters, NTFS streams), no '..', no reserved device name. '\' counts
// as a separator for these rules on every OS, so a program is judged the same everywhere; it separates only on Windows.
inline std::expected<std::vector<std::string>, std::string> sandbox_components(std::string_view rel_path) {
    if (rel_path.empty()) return std::unexpected("empty path");
    if (rel_path.find('\0') != std::string_view::npos) return std::unexpected("embedded NUL byte");
    if (rel_path.front() == '/' || rel_path.front() == '\\') return std::unexpected("absolute / UNC path");
    if (rel_path.find(':') != std::string_view::npos) return std::unexpected("drive letter or stream separator ':'");
    const auto each = [&](std::string_view separators, auto&& f) {
        for (size_t pos = 0; pos <= rel_path.size();) {
            const size_t next = std::min(rel_path.find_first_of(separators, pos), rel_path.size());
            f(rel_path.substr(pos, next - pos));
            pos = next + 1;
        }
    };
    const char* bad = nullptr;
    each("/\\", [&](std::string_view comp) {
        if (comp == "..") bad = "'..' component";
        else if (reserved_device_name(comp)) bad = "reserved device name";
#ifdef _WIN32
        // Win32 drops them, so the name checked here would not be the name opened.
        else if (comp != "." && !comp.empty() && (comp.back() == '.' || comp.back() == ' ')) bad = "trailing dot or space";
#endif
    });
    if (bad) return std::unexpected(bad);
    std::vector<std::string> out;
#ifdef _WIN32
    constexpr std::string_view kSeparators = "/\\";
#else
    constexpr std::string_view kSeparators = "/";
#endif
    each(kSeparators, [&](std::string_view comp) {
        if (!comp.empty() && comp != ".") out.emplace_back(comp);
    });
    return out;
}

}  // namespace cap_detail

// Resolves `rel_path` (bytes from verified code, interpreted as UTF-8) strictly inside `root`: the rules of
// sandbox_components(), then canonical(root) and weakly_canonical(root / rel) (symlinks in every existing prefix resolved)
// must satisfy result = canonical_root / c1 / ... / cn, n >= 1, compared component-wise (so /sandbox never admits
// /sandbox2) -- a symlink leading outside is rejected. The answer describes the file system at this moment; the
// capability runtime opens files through SandboxFs instead.
inline std::expected<std::filesystem::path, std::string> resolve_sandbox_path(const std::filesystem::path& root,
                                                                              std::string_view rel_path) {
    namespace fs = std::filesystem;
    auto deny = [](std::string why) { return std::unexpected(std::string("cap.sandbox_denied: ") + why); };
    if (root.empty()) return deny("no fs_sandbox_root configured");
    if (const auto comps = cap_detail::sandbox_components(rel_path); !comps) return deny(comps.error());
    try {
        std::error_code ec;
        const fs::path canon_root = fs::canonical(root, ec);
        if (ec || !fs::is_directory(canon_root, ec) || ec) return deny("fs_sandbox_root is not an existing directory");
        std::u8string u8(rel_path.size(), u8'\0');
        std::memcpy(u8.data(), rel_path.data(), rel_path.size());
        const fs::path rel(u8);
        if (rel.has_root_name() || rel.has_root_directory() || rel.is_absolute()) return deny("rooted path");
        const fs::path cand = fs::weakly_canonical(canon_root / rel, ec);
        if (ec) return deny("path cannot be canonicalized");
        auto ri = canon_root.begin(), ci = cand.begin();
        for (; ri != canon_root.end(); ++ri, ++ci) {
            if (ci == cand.end() || !cap_detail::same_component(*ri, *ci)) return deny("resolves outside the sandbox root");
        }
        size_t extra = 0;
        for (; ci != cand.end(); ++ci) {
            if (*ci == "..") return deny("resolves outside the sandbox root");
            if (!ci->empty() && *ci != ".") ++extra;
        }
        if (extra == 0) return deny("path names the sandbox root itself");
        return cand;
    } catch (const std::exception&) {
        return deny("invalid path encoding");
    }
}

namespace cap_detail {

// An owned file descriptor / handle.
class OsFd {
public:
#ifdef _WIN32
    using Raw = HANDLE;
    static Raw none() noexcept { return INVALID_HANDLE_VALUE; }
    static void close(Raw h) noexcept { CloseHandle(h); }
#else
    using Raw = int;
    static Raw none() noexcept { return -1; }
    static void close(Raw h) noexcept { ::close(h); }
#endif
    OsFd() = default;
    explicit OsFd(Raw h) noexcept : h_(h) {}
    OsFd(OsFd&& o) noexcept : h_(o.release()) {}
    OsFd& operator=(OsFd&& o) noexcept {
        std::swap(h_, o.h_);
        return *this;
    }
    ~OsFd() {
        if (h_ != none()) close(h_);
    }
    explicit operator bool() const noexcept { return h_ != none(); }
    Raw get() const noexcept { return h_; }
    Raw release() noexcept { return std::exchange(h_, none()); }

private:
    Raw h_ = none();
};

struct FsMeta {
    uint64_t size = 0, kind = 0, mtime_ns = 0, mode = 0;  // kind: 0 regular file, 1 directory, 2 anything else
};

// One operation on one sandbox-relative path. Errors are capability codes: cap.sandbox_denied for a path the sandbox
// refuses, cap.io_error for what the file system refuses.
class SandboxFs {
public:
    template <class T>
    using Result = std::expected<T, const char*>;
    struct Open {
        bool read = false, write = false, create = false, truncate = false, append = false, exclusive = false;
        unsigned mode = 0666;  // POSIX permissions of a created file, before the umask
    };

    SandboxFs(const std::filesystem::path& root, std::string_view rel_path) : root_(root) {
        if (root.empty()) return;
        auto comps = sandbox_components(rel_path);
        if (!comps) return;
        comps_ = std::move(*comps);
        list_root_ = rel_path == ".";
        ok_ = true;
    }

    Result<OsFd> open(const Open& how) {
        if (const char* e = walk()) return std::unexpected(e);
#ifdef _WIN32
        const DWORD access = (how.read ? GENERIC_READ : 0u) | (how.write ? GENERIC_WRITE : 0u);
        const DWORD share = how.exclusive ? 0u : DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE);
        auto f = open_checked(path_, access, share, how.create ? OPEN_ALWAYS : OPEN_EXISTING, 0);
        if (!f) return f;
        BY_HANDLE_FILE_INFORMATION info{};
        if (GetFileType(f->get()) != FILE_TYPE_DISK || !GetFileInformationByHandle(f->get(), &info) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            return std::unexpected("cap.io_error");
        }
        if (how.truncate && !SetEndOfFile(f->get())) return std::unexpected("cap.io_error");  // the position is still 0
        return f;
#else
        const int flags = (how.read && how.write ? O_RDWR : how.write ? O_WRONLY : O_RDONLY) | (how.create ? O_CREAT : 0) |
                          (how.append ? O_APPEND : 0) | O_NONBLOCK | O_NOCTTY;  // O_NONBLOCK: opening a FIFO must not wait for its peer
        OsFd f(::openat(parent_.get(), comps_.back().c_str(), flags | O_NOFOLLOW | O_CLOEXEC, mode_t(how.mode)));
        if (!f) return std::unexpected(link_or_io(errno));
        struct stat st{};
        if (::fstat(f.get(), &st) != 0 || !S_ISREG(st.st_mode)) return std::unexpected("cap.io_error");
        if (how.exclusive && ::flock(f.get(), LOCK_EX | LOCK_NB) != 0) return std::unexpected("cap.io_error");
        if (how.truncate && ::ftruncate(f.get(), 0) != 0) return std::unexpected("cap.io_error");
        return f;
#endif
    }

    Result<FsMeta> stat() {
        if (const char* e = walk()) return std::unexpected(e);
        FsMeta m;
#ifdef _WIN32
        auto f = open_checked(path_, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OPEN_EXISTING,
                              FILE_FLAG_BACKUP_SEMANTICS);
        if (!f) return std::unexpected(f.error());
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(f->get(), &info)) return std::unexpected("cap.io_error");
        const bool dir = (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0, reg = !dir && GetFileType(f->get()) == FILE_TYPE_DISK;
        m.kind = reg ? 0 : dir ? 1 : 2;
        if (reg) m.size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        m.mtime_ns = filetime_to_unix_ns(info.ftLastWriteTime);
        m.mode = (info.dwFileAttributes & FILE_ATTRIBUTE_READONLY) != 0 ? 0555 : 0777;
#else
        struct stat st{};
        if (::fstatat(parent_.get(), comps_.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) return std::unexpected("cap.io_error");
        if (S_ISLNK(st.st_mode)) return std::unexpected("cap.sandbox_denied");
        m.kind = S_ISREG(st.st_mode) ? 0 : S_ISDIR(st.st_mode) ? 1 : 2;
        if (m.kind == 0) m.size = uint64_t(st.st_size);
        if (st.st_mtim.tv_sec >= 0) m.mtime_ns = uint64_t(st.st_mtim.tv_sec) * 1'000'000'000u + uint64_t(st.st_mtim.tv_nsec);
        m.mode = uint64_t(st.st_mode) & 07777u;
#endif
        return m;
    }

    // Both: nullptr, or the error.
    const char* mkdir() {
        if (const char* e = walk()) return e;
#ifdef _WIN32
        return CreateDirectoryW(path_.c_str(), nullptr) ? nullptr : "cap.io_error";
#else
        return ::mkdirat(parent_.get(), comps_.back().c_str(), 0777) == 0 ? nullptr : "cap.io_error";
#endif
    }
    const char* remove() {  // a file or an empty directory
        if (const char* e = walk()) return e;
#ifdef _WIN32
        auto f = open_checked(path_, DELETE | FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OPEN_EXISTING,
                              FILE_FLAG_BACKUP_SEMANTICS);
        if (!f) return f.error();
        FILE_DISPOSITION_INFO_EX ex{FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS |
                                    FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE};
        if (SetFileInformationByHandle(f->get(), FileDispositionInfoEx, &ex, sizeof(ex))) return nullptr;
        FILE_DISPOSITION_INFO plain{TRUE};  // file systems without POSIX delete
        return SetFileInformationByHandle(f->get(), FileDispositionInfo, &plain, sizeof(plain)) ? nullptr : "cap.io_error";
#else
        struct stat st{};
        if (::fstatat(parent_.get(), comps_.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) return "cap.io_error";
        if (S_ISLNK(st.st_mode)) return "cap.sandbox_denied";
        return ::unlinkat(parent_.get(), comps_.back().c_str(), S_ISDIR(st.st_mode) ? AT_REMOVEDIR : 0) == 0 ? nullptr : "cap.io_error";
#endif
    }

    // cap.fs_rename: moves this entry to `to`, atomically replacing an existing file (never a directory, on no system). Both
    // paths obey every rule of the class; a symbolic link or reparse point is refused as source and as target.
    const char* rename_to(SandboxFs& to) {
        if (const char* e = walk()) return e;
        if (const char* e = to.walk()) return e;
#ifdef _WIN32
        // Every directory above both names is held, so neither path can lead elsewhere when MoveFileExW resolves it.
        {
            auto f = open_checked(path_, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OPEN_EXISTING,
                                  FILE_FLAG_BACKUP_SEMANTICS);
            if (!f) return f.error();
        }
        if (GetFileAttributesW(to.path_.c_str()) != INVALID_FILE_ATTRIBUTES) {
            auto f = to.open_checked(to.path_, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OPEN_EXISTING,
                                     FILE_FLAG_BACKUP_SEMANTICS);
            if (!f) return f.error();
        } else if (GetLastError() != ERROR_FILE_NOT_FOUND) {
            return "cap.io_error";
        }
        return MoveFileExW(path_.c_str(), to.path_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) ? nullptr : "cap.io_error";
#else
        struct stat st{};
        if (::fstatat(parent_.get(), comps_.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) return "cap.io_error";
        if (S_ISLNK(st.st_mode)) return "cap.sandbox_denied";
        if (::fstatat(to.parent_.get(), to.comps_.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
            if (S_ISLNK(st.st_mode)) return "cap.sandbox_denied";
            if (S_ISDIR(st.st_mode)) return "cap.io_error";
        } else if (errno != ENOENT) {
            return "cap.io_error";
        }
        return ::renameat(parent_.get(), comps_.back().c_str(), to.parent_.get(), to.comps_.back().c_str()) == 0 ? nullptr : "cap.io_error";
#endif
    }

    // Names in the directory (UTF-8), without "." and "..". The path "." lists the sandbox root itself.
    Result<std::vector<std::string>> list() {
        if (const char* e = walk(true)) return std::unexpected(e);
        std::vector<std::string> names;
#ifdef _WIN32
        if (!comps_.empty()) {
            if (const char* e = enter(path_)) return std::unexpected(e);
        }
        std::error_code ec;  // the directory and all its parents are held: the path cannot lead elsewhere now
        for (auto it = std::filesystem::directory_iterator(path_, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            const std::u8string u = it->path().filename().u8string();
            names.emplace_back(reinterpret_cast<const char*>(u.data()), u.size());
        }
        if (ec) return std::unexpected("cap.io_error");
#else
        const char* name = comps_.empty() ? "." : comps_.back().c_str();
        OsFd fd(::openat(parent_.get(), name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (!fd) return std::unexpected(link_or_io(errno));
        DIR* d = ::fdopendir(fd.get());
        if (d == nullptr) return std::unexpected("cap.io_error");
        fd.release();  // closedir() owns it now
        errno = 0;
        while (const dirent* e = ::readdir(d)) {
            const std::string_view n = e->d_name;
            if (n != "." && n != "..") names.emplace_back(n);
            errno = 0;
        }
        const int err = errno;
        ::closedir(d);
        errno = err;  // Phase 4.7.5B: the error of readdir(), not of closedir()
        if (err != 0) return std::unexpected("cap.io_error");
#endif
        return names;
    }

private:
    const std::filesystem::path& root_;
    std::vector<std::string> comps_;
    bool ok_ = false, list_root_ = false;

#ifdef _WIN32
    std::vector<OsFd> held_;    // the root and every directory down to the parent, not shared for deletion
    std::wstring root_final_;   // the root's final path (\\?\...)
    std::wstring path_;         // root_final_ + every component

    // Opens `p` as itself and refuses it when it is a reparse point or no longer lies strictly below the root.
    Result<OsFd> open_checked(const std::wstring& p, DWORD access, DWORD share, DWORD disposition, DWORD flags) const {
        OsFd f(CreateFileW(p.c_str(), access, share, nullptr, disposition, FILE_FLAG_OPEN_REPARSE_POINT | flags, nullptr));
        if (!f) return std::unexpected("cap.io_error");
        FILE_ATTRIBUTE_TAG_INFO tag{};
        if (!GetFileInformationByHandleEx(f.get(), FileAttributeTagInfo, &tag, sizeof(tag)) ||
            (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            return std::unexpected("cap.sandbox_denied");
        }
        const std::wstring at = final_path(f.get());
        const size_t n = root_final_.size();
        if (at.size() <= n + 1 || at[n] != L'\\' || CompareStringOrdinal(at.data(), int(n), root_final_.data(), int(n), TRUE) != CSTR_EQUAL) {
            return std::unexpected("cap.sandbox_denied");
        }
        return f;
    }
    // FILE_LIST_DIRECTORY takes part in the sharing check (FILE_READ_ATTRIBUTES alone would not), which is what pins it.
    const char* enter(const std::wstring& p) {
        auto d = open_checked(p, FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS);
        if (!d) return d.error();
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(d->get(), &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) return "cap.io_error";
        held_.push_back(std::move(*d));
        return nullptr;
    }
    static std::wstring final_path(HANDLE h) {
        std::wstring out(MAX_PATH, L'\0');
        for (;;) {
            const DWORD n = GetFinalPathNameByHandleW(h, out.data(), DWORD(out.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
            if (n == 0) return {};
            const bool fits = n < out.size();
            out.resize(n);
            if (fits) return out;
        }
    }
    static bool append(std::wstring& to, const std::string& utf8) {
        const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), int(utf8.size()), nullptr, 0);
        if (n <= 0) return false;
        const size_t at = to.size() + 1;
        to.resize(at + size_t(n));
        to[at - 1] = L'\\';
        return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), int(utf8.size()), to.data() + at, n) == n;
    }
    // Opens and pins the root and every directory above the last component. nullptr, or the error.
    const char* walk(bool listing = false) {
        if (!ok_ || (comps_.empty() && !(listing && list_root_))) return "cap.sandbox_denied";
        OsFd root(CreateFileW(root_.c_str(), FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_FLAG_BACKUP_SEMANTICS, nullptr));
        BY_HANDLE_FILE_INFORMATION info{};
        if (!root || !GetFileInformationByHandle(root.get(), &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            return "cap.sandbox_denied";
        }
        root_final_ = final_path(root.get());
        while (!root_final_.empty() && root_final_.back() == L'\\') root_final_.pop_back();  // a drive root ends in one
        if (root_final_.empty()) return "cap.sandbox_denied";
        held_.push_back(std::move(root));
        path_ = root_final_;
        for (size_t i = 0; i < comps_.size(); ++i) {
            if (!append(path_, comps_[i])) return "cap.sandbox_denied";
            if (i + 1 < comps_.size()) {
                if (const char* e = enter(path_)) return e;
            }
        }
        if (comps_.empty()) path_ += L'\\';
        return nullptr;
    }
#else
    OsFd parent_;  // the directory holding the last component

    // O_NOFOLLOW reports a link as ELOOP, or as ENOTDIR together with O_DIRECTORY.
    static const char* link_or_io(int err) { return err == ELOOP ? "cap.sandbox_denied" : "cap.io_error"; }
    const char* walk(bool listing = false) {
        if (!ok_ || (comps_.empty() && !(listing && list_root_))) return "cap.sandbox_denied";
        OsFd at(::open(root_.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC));
        if (!at) return "cap.sandbox_denied";
        for (size_t i = 0; i + 1 < comps_.size(); ++i) {
            OsFd next(::openat(at.get(), comps_[i].c_str(), O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            if (!next) {
                struct stat st{};
                const bool link = ::fstatat(at.get(), comps_[i].c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISLNK(st.st_mode);
                return link ? "cap.sandbox_denied" : "cap.io_error";
            }
            at = std::move(next);
        }
        parent_ = std::move(at);
        return nullptr;
    }
#endif
};

// v0.5.0 (P-2): policy-aware unconfined read-only open for cap.mmap_open_ro when no fs_sandbox_root is configured.
// Uses UTF-8 -> UTF-16 CreateFileW on Windows and open(..., O_RDONLY | O_CLOEXEC) on Linux; rejects NUL bytes and directories.
inline SandboxFs::Result<OsFd> open_unconfined_ro(std::string_view utf8_path) {
    if (utf8_path.empty() || utf8_path.find('\0') != std::string_view::npos) return std::unexpected("cap.bad_path");
#ifdef _WIN32
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path.data(), int(utf8_path.size()), nullptr, 0);
    if (wn <= 0) return std::unexpected("cap.bad_path");
    std::wstring wpath(size_t(wn), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path.data(), int(utf8_path.size()), wpath.data(), wn) <= 0) {
        return std::unexpected("cap.bad_path");
    }
    OsFd f(CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!f) return std::unexpected("cap.io_error");
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileType(f.get()) != FILE_TYPE_DISK || !GetFileInformationByHandle(f.get(), &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        return std::unexpected("cap.io_error");
    }
    return f;
#else
    std::string p(utf8_path);
    OsFd f(::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY));
    if (!f) return std::unexpected("cap.io_error");
    struct stat st{};
    if (::fstat(f.get(), &st) != 0 || !S_ISREG(st.st_mode)) return std::unexpected("cap.io_error");
    return f;
#endif
}

}  // namespace cap_detail
}  // namespace jot
