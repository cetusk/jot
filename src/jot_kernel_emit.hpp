// jot_kernel_emit.hpp -- Phase 4.9B: zero-linker bare-metal ELF64 kernel emitter (namespace jot::aot)
//
// Format::ElfKernel turns ONE verified x86-64 unit (@cap.grant out of serial / irq / mmio, or none) into a static ET_EXEC image
// that boots by itself: `qemu-system-x86_64 -kernel out.elf` (PVH), or any Multiboot2 loader. No linker, no libc, no firmware
// service after the hand-over, no other file. docs/PHASE_4_9B_SPEC.md section 3.
//
//   PT_LOAD R   0x00100000  ELF + program headers | Multiboot2 header | .note.pvh | .note.jot.cert | .rodata (JotRodata, digests,
//                           @const pool, ExeConst, the boot tables below)
//   PT_LOAD RX  next page   .boot: _boot32 -> _boot64 -> interrupt stubs -> __jot_hal_dispatch
//                           .text: the byte-identical verified body, 64-byte aligned; only the 8-byte __jot_cap_gate slot differs
//                           (&__jot_hal_dispatch)
//   PT_LOAD RW  next page   .bss (no file bytes): page tables, GDT + TSS, IDT, KernelCtx + HalState, guard | 32 KiB stack | guard |
//                           exception stack | guard | region | guard | region | guard ...
//
// Trust: every privileged instruction of the image is emitted here, in .boot. The verified body contains none (JOT-CERT/6 decodes
// all of it and knows no such instruction), so it reaches hardware through __jot_cap_gate -> __jot_hal_dispatch only, which
// re-checks on every call: rdx == the one KernelCtx, unmodified region bounds, the ExeConst::allowed_ops bit, the buffer against
// the regions / @const pool / local.buf window, and the port and MMIO allowlists of jot_ir.hpp (hal_port_allowed,
// hal_mmio_allowed: the rules the verifier's reference host applies too). A refusal counts in HalState and returns UINT64_MAX
// (1 for the two writes).
//
// ABI: the verified body is Win64-like on every host: rcx / rdx / r8 = its bound parameters, r9 = &KernelCtx, 32 bytes of shadow
// space, a 16-byte aligned stack; the gate passes ecx = operation id, rdx = &KernelCtx and the arguments in KernelCtx::cap_args.
// __jot_hal_dispatch preserves rbx rbp rsi rdi r12..r15 and touches no vector register at all.
//
// Paging: identity mapping with 4 KiB pages. R -> P NX, RX -> P, RW -> P RW NX, guards and page 0 -> not present, the rest of low
// memory and the two APIC pages -> P RW NX (APIC uncached). CR0.WP and EFER.NXE hold Ring 0 itself to it. _boot64 re-reads every
// entry through the active tables and reports the result in stats slot 4.
//
// Interrupts are off except inside cap.hal_wait_irq (sti ; hlt ; cli), so the verified code runs undisturbed. Exceptions run on
// their own stack (IST 1), which keeps an overflow into the stack guard reportable.
//
// The image is a pure function of the input: byte-identical on every host.
#pragma once

#include "jot_aot_emit.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace jot::aot {
namespace kernel {

using exe::Alu;
using exe::Asm;
using exe::CC;
using exe::M;
using exe::Reg;

inline constexpr uint32_t kLoadBase = 0x00100000;
inline constexpr uint32_t kPage = 0x1000;
inline constexpr uint32_t kStackBytes = 32u << 10;
inline constexpr uint32_t kFaultStackBytes = kPage;
inline constexpr uint32_t kStackReserve = 2048;             // of the stack: _boot64's call, the gate, the dispatcher, one interrupt
inline constexpr uint64_t kMaxImageEnd = uint64_t(64) << 20;  // the image must fit a small machine; nothing probes the memory size
inline constexpr uint8_t kExitFault = 99;                   // an exception
inline constexpr uint8_t kExitCpu = 98;                     // a CPU without long mode, NX, FMA or AVX2
inline constexpr uint16_t kCom1 = 0x3F8;
inline constexpr uint32_t kPitDivisor = 11932;              // 1193182 Hz / 11932 = 100 Hz
inline constexpr uint32_t kMxcsr = 0x1F80;
inline constexpr uint32_t kCr0 = 0x80010033;                // PG WP NE ET MP PE (EM = TS = 0)
inline constexpr uint32_t kCr4 = 0x00040620;                // OSXSAVE OSXMMEXCPT OSFXSR PAE
inline constexpr uint32_t kEfer = 0x901;                    // NXE LME SCE (v0.1.3: enable hardware syscall/sysret)
inline constexpr uint32_t kPteP = 1, kPteRw = 2, kPteU = 4, kPteUncached = 0x18, kPteNxHi = 0x80000000u;
inline constexpr uint16_t kSelCode = 0x08, kSelData = 0x10, kSelUserData = 0x1B, kSelUserCode = 0x23, kSelTss = 0x28;
inline constexpr uint32_t kUserStubBytes = 96;              // v0.1.9: 3 x 32B Ring-3 stubs (legacy v3, IPC producer, IPC consumer)
inline constexpr std::array<uint8_t, kUserStubBytes> kUserStub = {{
    // +0 (task_id=0, v3 legacy): push rdi; SYS_RING3_PING; pop rdi; rdi = rdi*100 + 7; SYS_RING3_EXIT
    0x57,                                   // push rdi            (writes to Ring-3 P|RW|U|NX user_stack)
    0xB8, 0x01, 0x00, 0x00, 0x00,           // mov eax, 1          (SYS_RING3_PING -> "[R3]")
    0x0F, 0x05,                             // syscall
    0x5F,                                   // pop rdi
    0x48, 0x6B, 0xFF, 0x64,                 // imul rdi, rdi, 100
    0x48, 0x83, 0xC7, 0x07,                 // add rdi, 7
    0xB8, 0x3C, 0x00, 0x00, 0x00,           // mov eax, 60         (SYS_RING3_EXIT)
    0x0F, 0x05,                             // syscall
    0xF4, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    // +32 (task_id=1, Ring-3 IPC Producer on user_stack): send (arg*3+11) via SYS_IPC_SEND(2), exit (arg+1000)
    0x57,                                   // push rdi
    0x48, 0x6B, 0xFF, 0x03,                 // imul rdi, rdi, 3
    0x48, 0x83, 0xC7, 0x0B,                 // add rdi, 11
    0xB8, 0x02, 0x00, 0x00, 0x00,           // mov eax, 2          (SYS_IPC_SEND -> HalState::ipc_msg + "[P1]")
    0x0F, 0x05,                             // syscall
    0x5F,                                   // pop rdi
    0x48, 0x81, 0xC7, 0xE8, 0x03, 0x00, 0x00,  // add rdi, 1000
    0xB8, 0x3C, 0x00, 0x00, 0x00,           // mov eax, 60         (SYS_RING3_EXIT)
    0x0F, 0x05,                             // syscall
    0xF4,
    // +64 (task_id=2, Ring-3 IPC Consumer on isolated user_stack1): recv ipc_msg via SYS_IPC_RECV(3), exit (salt + msg*7)
    0x57,                                   // push rdi            (writes to separate guarded user_stack1)
    0xB8, 0x03, 0x00, 0x00, 0x00,           // mov eax, 3          (SYS_IPC_RECV -> rax=HalState::ipc_msg + "[P2]")
    0x0F, 0x05,                             // syscall
    0x5F,                                   // pop rdi
    0x48, 0x6B, 0xC0, 0x07,                 // imul rax, rax, 7
    0x48, 0x01, 0xC7,                       // add rdi, rax
    0xB8, 0x3C, 0x00, 0x00, 0x00,           // mov eax, 60         (SYS_RING3_EXIT)
    0x0F, 0x05,                             // syscall
    0xF4, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC
}};
inline constexpr uint32_t kMb2Magic = 0xE85250D6;
inline constexpr uint32_t kNotePhys32Entry = 18;            // XEN_ELFNOTE_PHYS32_ENTRY

// Behind the KernelCtx (KernelCtxExt when the unit needs one) in its own page of .bss.
struct HalState {
    uint64_t shadow[abi::kKernelCtxMaxRegions][3];  // the region_bounds _boot64 wrote
    uint64_t region_count;
    uint64_t stack_min, stack_hi;                   // the verified code's stack (units with local.buf only, else empty)
    uint64_t stats[kHalStatsSlots];                 // cap.hal_irq_stats, in slot order
    uint64_t k_rsp, user_rsp, ring3_syscalls, ipc_msg;  // v0.1.3/v0.1.9: Ring-0/Ring-3 syscall & IPC mailbox state
    uint64_t vblk_iobase, vblk_qsz, vblk_avail_idx, vblk_used_idx, fb_phys;  // v0.2.4: VirtIO-blk DMA & Bochs VBE LFB state
    uint64_t vnet_iobase, vnet_rx_qsz, vnet_tx_qsz, vnet_rx_avail_idx, vnet_rx_used_idx, vnet_tx_avail_idx;  // v0.2.6: VirtIO-net DMA
};
enum Stat : size_t { kTicks, kSpurious, kFaults, kCr3, kWxOk, kAvxOk, kDenied, kMagic };
inline constexpr int32_t kStateAt = int32_t(sizeof(abi::KernelCtxExt));
static_assert(std::is_standard_layout_v<HalState> && kStateAt + sizeof(HalState) <= kPage);

// One row of the page table builder: `count` qwords from physical address `at`: value, value + 4096, ..
struct MapRow {
    uint32_t at = 0, lo = 0, hi = 0, count = 0;
};

struct Region {
    uint8_t arg = 0;
    uint64_t bytes = 0;
    uint32_t at = 0;
};

// Physical (= virtual) addresses of the image.
struct Layout {
    uint32_t ro_end = 0, boot = 0, text = 0, text_end = 0, bss = 0;
    uint32_t pml4 = 0, pdpt = 0, pd_low = 0, pd_high = 0, pt_ioapic = 0, pt_lapic = 0, pt = 0, npt = 0;
    uint32_t gdt = 0, tss = 0, idt = 0, ctx = 0, state = 0;
    uint32_t stack = 0, stack_top = 0, fault_top = 0, user_code = 0, user_stack = 0, user_stack_top = 0;
    uint32_t user_stack1 = 0, user_stack1_top = 0, dma_vring = 0, dma_data = 0;
    uint32_t dma_net_rx_vring = 0, dma_net_tx_vring = 0, dma_net_buf = 0, end = 0;
    std::vector<Region> regions;
    std::vector<uint32_t> guards;  // pages that stay not present
    bool ok = false;
};

inline constexpr uint32_t page_up(uint64_t v) noexcept { return uint32_t((v + kPage - 1) & ~uint64_t(kPage - 1)); }

// `ro_end`: end of the R segment; `text_size`: bytes of the RX segment.
inline Layout lay_out(uint32_t ro_end, size_t text_size, const exe::ExeConfig& cfg) {
    Layout L;
    L.ro_end = ro_end;
    L.boot = page_up(ro_end);
    L.text_end = uint32_t(L.boot + text_size);
    L.bss = page_up(L.text_end);
    for (uint32_t npt = 1; npt <= kMaxImageEnd >> 21; ++npt) {
        L.regions.clear();
        L.guards.clear();
        uint64_t at = L.bss;
        const auto pages = [&](uint64_t n) {
            const uint32_t here = uint32_t(at);
            at += n * kPage;
            return here;
        };
        const auto guard = [&] { L.guards.push_back(pages(1)); };
        L.pml4 = pages(1);
        L.pdpt = pages(1);
        L.pd_low = pages(1);
        L.pd_high = pages(1);
        L.pt_ioapic = pages(1);
        L.pt_lapic = pages(1);
        L.pt = pages(npt);
        L.npt = npt;
        L.gdt = pages(1);
        L.tss = L.gdt + 64;
        L.idt = pages(1);
        L.ctx = pages(1);
        L.state = L.ctx + uint32_t(kStateAt);
        guard();
        L.stack = pages(kStackBytes / kPage);
        L.stack_top = uint32_t(at);
        guard();
        pages(kFaultStackBytes / kPage);
        L.fault_top = uint32_t(at);
        guard();
        L.user_code = pages(1);
        guard();
        L.user_stack = pages(1);
        L.user_stack_top = uint32_t(at);
        guard();
        L.user_stack1 = pages(1);
        L.user_stack1_top = uint32_t(at);
        guard();
        if ((cfg.hal_ops_v024 & 1u) != 0) {
            L.dma_vring = pages(8);  // 32 KiB identity-mapped legacy VirtIO split-virtqueue (supports qsz up to 1024)
            guard();
            L.dma_data = pages(1);   // 4 KiB identity-mapped DMA bounce page (hdr + 512B sector + status)
            guard();
        }
        if ((cfg.hal_ops_v024 & 4u) != 0) {
            L.dma_net_rx_vring = pages(8);  // 32 KiB RX queue 0
            guard();
            L.dma_net_tx_vring = pages(8);  // 32 KiB TX queue 1
            guard();
            L.dma_net_buf = pages(4);       // 16 KiB: 4 x 2048B RX bufs (+0..+6144) + 2048B TX buf (+8192)
            guard();
        }
        for (const exe::RegionProvision& r : cfg.regions) {
            const uint64_t n = (r.bytes + kPage - 1) / kPage;
            if (at + n * kPage > kMaxImageEnd) return L;
            L.regions.push_back({r.arg, r.bytes, pages(n)});
            guard();
        }
        if (at > kMaxImageEnd) return L;
        L.end = uint32_t(at);
        if ((at + (uint64_t(1) << 21) - 1) >> 21 <= npt) {
            L.ok = true;
            return L;
        }
    }
    return L;
}

// Every page table entry of the image, the not-present guards included (as zero rows, so the boot check covers them).
inline std::vector<MapRow> map_rows(const Layout& L) {
    std::vector<MapRow> r;
    const auto table = [&](uint32_t at, uint32_t index, uint32_t to, uint32_t count = 1, uint32_t extra = 0) {
        r.push_back({at + 8 * index, to | kPteP | kPteRw | extra, 0, count});
    };
    table(L.pml4, 0, L.pdpt, 1, kPteU);
    table(L.pdpt, 0, L.pd_low, 1, kPteU);
    table(L.pdpt, 3, L.pd_high);
    table(L.pd_low, 0, L.pt, L.npt, kPteU);
    table(L.pd_high, 0x1F6, L.pt_ioapic);
    table(L.pd_high, 0x1F7, L.pt_lapic);
    r.push_back({L.pt_ioapic, 0xFEC00000u | kPteP | kPteRw | kPteUncached, kPteNxHi, 1});
    r.push_back({L.pt_lapic, 0xFEE00000u | kPteP | kPteRw | kPteUncached, kPteNxHi, 1});
    const auto leaf = [&](uint32_t from, uint32_t to, uint32_t lo, uint32_t hi) {  // [from, to), page aligned
        if (to > from) r.push_back({L.pt + from / kPage * 8, lo == 0 ? 0 : from | lo, hi, (to - from) / kPage});
    };
    leaf(0, kPage, 0, 0);
    leaf(kPage, kLoadBase, kPteP | kPteRw, kPteNxHi);
    leaf(kLoadBase, L.boot, kPteP, kPteNxHi);
    leaf(L.boot, L.bss, kPteP, 0);
    uint32_t at = L.bss;
    for (const uint32_t g : L.guards) {
        if (at == L.user_code) leaf(at, g, kPteP | kPteU, 0);
        else if (at == L.user_stack || at == L.user_stack1) leaf(at, g, kPteP | kPteRw | kPteU, kPteNxHi);
        else leaf(at, g, kPteP | kPteRw, kPteNxHi);
        leaf(g, g + kPage, 0, 0);
        at = g + kPage;
    }
    leaf(at, L.end, kPteP | kPteRw, kPteNxHi);
    return r;
}

// Device programming: {port, value} byte writes in order. COM1 115200 8N1, both 8259s to vectors 32..47 with IRQ0 alone
// unmasked, PIT channel 0 as a 100 Hz rate generator.
struct PortWrite {
    uint16_t port;
    uint8_t value;
};
inline constexpr std::array<PortWrite, 20> kDeviceInit = {{
    {kCom1 + 1, 0x00}, {kCom1 + 3, 0x80}, {kCom1 + 0, 0x01}, {kCom1 + 1, 0x00}, {kCom1 + 3, 0x03}, {kCom1 + 2, 0xC7}, {kCom1 + 4, 0x03},
    {0x20, 0x11}, {0xA0, 0x11}, {0x21, 0x20}, {0xA1, 0x28}, {0x21, 0x04}, {0xA1, 0x02}, {0x21, 0x01}, {0xA1, 0x01}, {0x21, 0xFE}, {0xA1, 0xFF},
    {0x43, 0x34}, {0x40, uint8_t(kPitDivisor & 0xFF)}, {0x40, uint8_t(kPitDivisor >> 8)},
}};

inline constexpr std::string_view kFaultText = "\r\n[JOT-OS FAULT vec=";
inline constexpr std::string_view kRipText = " rip=0x";
inline constexpr std::string_view kCr2Text = " cr2=0x";
inline constexpr std::string_view kFaultEnd = "]\r\n";
inline constexpr std::string_view kCpuText = "\r\n[JOT-OS] CPU lacks long mode, NX, FMA or AVX2\r\n";

// Boot tables in .rodata, behind ExeConst. Their sizes do not depend on any address.
struct BootRo {
    uint32_t exe_const = 0, rows = 0, nrows = 0, devices = 0, gdt = 0, gdt_ptr = 0, idt_ptr = 0, mxcsr = 0, user_stub = 0;
    uint32_t fault = 0, rip = 0, cr2 = 0, fend = 0, cpu = 0;
};
inline constexpr uint32_t kGdtTssBytes = 64 + 104;

inline void put_boot_ro(detail::Bytes& ro, uint32_t ro_va, const Layout& L, BootRo& B) {
    const auto here = [&](size_t align) {
        ro.align(align);
        return uint32_t(ro_va + ro.size());
    };
    B.gdt = here(8);
    ro.u64(0);
    ro.u64(0x00AF9B000000FFFFull);  // 0x08: Ring-0 64-bit code
    ro.u64(0x00CF93000000FFFFull);  // 0x10: Ring-0 data
    ro.u64(0x00CFF3000000FFFFull);  // 0x18 (0x1B): Ring-3 data (SYSRET SS = (0x10 + 8) | 3)
    ro.u64(0x00AFFB000000FFFFull);  // 0x20 (0x23): Ring-3 64-bit code (SYSRET CS = (0x10 + 16) | 3)
    ro.u64(uint64_t(103) | (uint64_t(L.tss & 0xFFFFFF) << 16) | (uint64_t(0x89) << 40) | (uint64_t(L.tss >> 24) << 56));
    ro.zeros(16);                   // upper half of 16-byte TSS descriptor (0x28..0x37) + 8-byte pad to 64 B
    const size_t tss = ro.size();
    ro.zeros(104);
    ro.put64(tss + 4, L.stack_top);   // RSP0 (for Ring-3 -> Ring-0 interrupts/faults)
    ro.put64(tss + 36, L.fault_top);  // IST1
    ro.put16(tss + 102, 104);         // no I/O bitmap
    B.user_stub = here(16);
    for (uint8_t b : kUserStub) ro.u8(b);
    B.rows = here(16);
    const std::vector<MapRow> rows = map_rows(L);
    B.nrows = uint32_t(rows.size());
    for (const MapRow& r : rows) {
        ro.u32(r.at);
        ro.u32(r.lo);
        ro.u32(r.hi);
        ro.u32(r.count);
    }
    B.devices = here(4);
    for (const auto& [port, value] : kDeviceInit) ro.u32((uint32_t(port) << 8) | value);
    B.mxcsr = here(4);
    ro.u32(kMxcsr);
    B.gdt_ptr = here(8);
    ro.u16(7 * 8 - 1);
    ro.u64(L.gdt);
    B.idt_ptr = here(8);
    ro.u16(256 * 16 - 1);
    ro.u64(L.idt);
    const auto text = [&](std::string_view s) {
        const uint32_t at = here(1);
        ro.str(s);
        return at;
    };
    B.fault = text(kFaultText);
    B.rip = text(kRipText);
    B.cr2 = text(kCr2Text);
    B.fend = text(kFaultEnd);
    B.cpu = text(kCpuText);
    ro.align(8);
}

// ---- code -------------------------------------------------------------------------------------------------------------------
struct KernelText {
    std::vector<uint8_t> bytes;
    uint32_t boot32 = 0, boot64 = 0, stubs = 0, irq0 = 0, fault = 0, halt = 0, dispatch = 0, dispatch_size = 0, body = 0;  // offsets
    bool ok = false;
};

class Builder {
public:
    Builder(const Layout& L, const BootRo& B, const exe::ExeConfig& cfg, uint32_t ro_va) : L_(L), B_(B), cfg_(cfg), ro_va_(ro_va) {}

    KernelText build(std::span<const uint8_t> code, size_t slot_offset) {
        KernelText T;
        boot64_ = a.label();
        stubs_ = a.label();
        halt_ = a.label();
        putc_ = a.label();
        puts_ = a.label();
        syscall_entry_ = a.label();
        ring3_done_ = a.label();
        body_ = a.label();
        T.boot32 = at();
        emit_boot32();
        a.align(16);
        T.boot64 = at();
        emit_boot64();
        a.align(16);
        T.stubs = at();
        emit_stubs(T);
        a.align(16);
        T.halt = at();
        emit_halt();
        emit_serial();
        a.align(64);
        T.dispatch = at();
        emit_dispatch();
        T.dispatch_size = at() - T.dispatch;
        a.align(64);
        T.body = at();
        a.bind(body_);
        a.b.insert(a.b.end(), code.begin(), code.end());
        T.ok = a.resolve() && a.fixes.empty() && T.boot64 == boot64_at_;
        if (cfg_.uses_cap_gate) {
            const uint64_t target = L_.boot + T.dispatch;
            for (unsigned i = 0; i < 8; ++i) a.b[T.body + slot_offset + i] = uint8_t(target >> (8 * i));
        }
        T.bytes = std::move(a.b);
        return T;
    }

private:
    const Layout& L_;
    const BootRo& B_;
    const exe::ExeConfig& cfg_;
    uint32_t ro_va_;
    Asm a;
    Asm::Label boot64_ = 0, stubs_ = 0, halt_ = 0, putc_ = 0, puts_ = 0, syscall_entry_ = 0, ring3_done_ = 0, body_ = 0;
    static constexpr size_t kStubBytes = 16, kStubs = 49;  // vectors 0..47, then one for every other vector

    uint32_t at() const { return uint32_t(a.b.size()); }
    void raw(std::initializer_list<uint8_t> s) { a.b.insert(a.b.end(), s.begin(), s.end()); }
    void d32(uint32_t v) {
        for (unsigned i = 0; i < 4; ++i) a.b.push_back(uint8_t(v >> (8 * i)));
    }
    void op32(std::initializer_list<uint8_t> s, uint32_t v) {  // opcode bytes, then an imm32 / disp32
        raw(s);
        d32(v);
    }
    static M stat(Reg state, Stat s) { return M{state, int32_t(offsetof(HalState, stats) + 8 * s)}; }

    // ---- _boot32: 32-bit protected mode, flat segments, paging off (PVH and Multiboot2 alike); nothing else is assumed
    void emit_boot32() {
        const Asm::Label no_cpu = a.label();
        raw({0xFA, 0xFC});                       // cli ; cld
        op32({0xBC}, L_.stack_top);              // mov esp, stack_top
        op32({0xBF}, L_.bss);                    // .bss = 0, whatever the loader did
        op32({0xB9}, (L_.end - L_.bss) / 4);
        raw({0x31, 0xC0, 0xF3, 0xAB});           // xor eax, eax ; rep stosd
        const auto cpuid = [&](uint32_t leaf) {
            op32({0xB8}, leaf);
            raw({0x31, 0xC9, 0x0F, 0xA2});       // xor ecx, ecx ; cpuid
        };
        cpuid(0x80000000u);
        op32({0x3D}, 0x80000001u);               // cmp eax, 0x80000001
        a.jcc(CC::B, no_cpu);
        cpuid(0x80000001u);
        constexpr uint32_t kLmNx = (1u << 29) | (1u << 20);
        op32({0x81, 0xE2}, kLmNx);               // and edx, LM | NX
        op32({0x81, 0xFA}, kLmNx);
        a.jcc(CC::NE, no_cpu);
        cpuid(0);
        raw({0x83, 0xF8, 0x07});                 // cmp eax, 7
        a.jcc(CC::B, no_cpu);
        cpuid(1);
        constexpr uint32_t kFmaXsaveAvx = (1u << 12) | (1u << 26) | (1u << 28);
        op32({0x81, 0xE1}, kFmaXsaveAvx);        // and ecx, FMA | XSAVE | AVX
        op32({0x81, 0xF9}, kFmaXsaveAvx);
        a.jcc(CC::NE, no_cpu);
        cpuid(7);
        raw({0xF6, 0xC3, 0x20});                 // test bl, AVX2
        a.jcc(CC::E, no_cpu);

        op32({0xBE}, B_.rows);                   // page tables: esi = row, ebp = rows left
        op32({0xBD}, B_.nrows);
        const Asm::Label row = a.here();
        raw({0x8B, 0x3E, 0x8B, 0x46, 0x04, 0x8B, 0x56, 0x08, 0x8B, 0x4E, 0x0C});  // edi = at, eax = lo, edx = hi, ecx = count
        const Asm::Label entry = a.here();
        raw({0x89, 0x07, 0x89, 0x57, 0x04});     // mov [edi], eax ; mov [edi + 4], edx
        raw({0x83, 0xC7, 0x08});                 // add edi, 8
        op32({0x05}, kPage);                     // add eax, 4096
        raw({0x49});                             // dec ecx
        a.jcc(CC::NE, entry);
        raw({0x83, 0xC6, 0x10, 0x4D});           // add esi, 16 ; dec ebp
        a.jcc(CC::NE, row);

        op32({0xBE}, B_.gdt);                    // GDT + TSS
        op32({0xBF}, L_.gdt);
        op32({0xB9}, kGdtTssBytes / 4);
        raw({0xF3, 0xA5});                       // rep movsd
        op32({0xBE}, B_.user_stub);              // v0.1.3: copy Ring-3 stub into user_code BEFORE paging/WP seals it RX (W^X)
        op32({0xBF}, L_.user_code);
        op32({0xB9}, kUserStubBytes / 4);
        raw({0xF3, 0xA5});                       // rep movsd
        op32({0x0F, 0x01, 0x15}, B_.gdt_ptr);    // lgdt [gdt_ptr]
        op32({0xB8}, kCr4);
        raw({0x0F, 0x22, 0xE0});                 // mov cr4, eax
        op32({0xB8}, L_.pml4);
        raw({0x0F, 0x22, 0xD8});                 // mov cr3, eax
        op32({0xB9}, 0xC0000080u);
        raw({0x0F, 0x32});                       // rdmsr IA32_EFER
        op32({0x0D}, kEfer);
        raw({0x0F, 0x30});                       // wrmsr
        op32({0xB8}, kCr0);
        raw({0x0F, 0x22, 0xC0});                 // mov cr0, eax: long mode (compatibility), paging, WP
        raw({0xB8});
        const size_t target = a.b.size();
        d32(0);
        raw({0x6A, uint8_t(kSelCode), 0x50, 0xCB});  // push 8 ; push eax ; retf
        // _boot64 follows the fixed-size CPU message below: its address is known here (build() checks it)
        boot64_at_ = uint32_t(detail::align_up(a.b.size() + kCpuPathBytes, 16));
        for (unsigned i = 0; i < 4; ++i) a.b[target + i] = uint8_t((L_.boot + boot64_at_) >> (8 * i));

        const size_t cpu_path = a.b.size();
        a.bind(no_cpu);
        op32({0xBE}, B_.cpu);
        op32({0xBF}, uint32_t(kCpuText.size()));
        const Asm::Label ch = a.here();
        raw({0x66, 0xBA, 0xFD, 0x03});           // mov dx, 0x3FD
        const Asm::Label wait = a.here();
        raw({0xEC, 0xA8, 0x20});                 // in al, dx ; test al, 0x20
        a.jcc(CC::E, wait);
        raw({0x66, 0xBA, 0xF8, 0x03, 0xAC, 0xEE, 0x4F});  // mov dx, 0x3F8 ; lodsb ; out dx, al ; dec edi
        a.jcc(CC::NE, ch);
        raw({0xB0, kExitCpu, 0xE6, 0xF4});       // mov al, 98 ; out 0xF4, al
        const Asm::Label stop = a.here();
        raw({0xF4});                             // hlt
        a.jmp(stop);
        while (a.b.size() < cpu_path + kCpuPathBytes) raw({0xCC});
    }
    static constexpr size_t kCpuPathBytes = 64;
    uint32_t boot64_at_ = 0;

    void load_state(Reg d) { a.imm(d, L_.state); }

    // ---- _boot64: Ring 0, long mode, the final page tables; interrupts off
    void emit_boot64() {
        a.bind(boot64_);
        a.imm(exe::rax, kSelData);
        raw({0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0});  // mov ds / es / ss, ax
        a.imm(exe::rax, 0);
        raw({0x8E, 0xE0, 0x8E, 0xE8});              // mov fs / gs, ax
        a.imm(exe::rsp, L_.stack_top);

        a.imm(exe::rdi, L_.idt);                    // 256 interrupt gates: exceptions on IST1
        a.lea(exe::rsi, stubs_);
        a.imm(exe::rcx, 0);
        {
            const Asm::Label loop = a.here(), known = a.label(), irq = a.label();
            a.mov(exe::rax, exe::rcx);
            a.alu(Alu::Cmp, exe::rax, int32_t(kStubs - 1));
            a.jcc(CC::B, known);
            a.imm(exe::rax, kStubs - 1);
            a.bind(known);
            a.shl(exe::rax, 4);
            a.alu(Alu::Add, exe::rax, exe::rsi);
            a.mov(exe::rdx, exe::rax);
            a.alu(Alu::And, exe::rdx, 0xFFFF);
            a.alu(Alu::Or, exe::rdx, int32_t(kSelCode) << 16);
            a.store32(M{exe::rdi, 0}, exe::rdx);
            a.alu(Alu::And, exe::rax, 0x7FFF0000);
            a.alu(Alu::Or, exe::rax, 0x8E00);       // present, DPL 0, interrupt gate
            a.alu(Alu::Cmp, exe::rcx, 32);
            a.jcc(CC::AE, irq);
            a.alu(Alu::Or, exe::rax, 1);
            a.bind(irq);
            a.store32(M{exe::rdi, 4}, exe::rax);
            a.alu(Alu::Add, exe::rdi, 16);
            a.inc(exe::rcx);
            a.alu(Alu::Cmp, exe::rcx, 256);
            a.jcc(CC::B, loop);
        }
        a.imm(exe::rax, B_.idt_ptr);
        raw({0x0F, 0x01, 0x18});                    // lidt [rax]
        a.imm(exe::rax, kSelTss);
        raw({0x0F, 0x00, 0xD8});                    // ltr ax
        // v0.1.3: program hardware SYSCALL/SYSRET MSRs (IA32_STAR, IA32_LSTAR, IA32_FMASK)
        a.imm(exe::rcx, 0xC0000081u);               // IA32_STAR: syscall CS=0x08/SS=0x10, sysretq CS=0x23/SS=0x1B
        a.imm(exe::rax, 0);
        a.imm(exe::rdx, 0x00100008u);
        raw({0x0F, 0x30});                          // wrmsr
        a.imm(exe::rcx, 0xC0000082u);               // IA32_LSTAR -> __jot_syscall_entry
        a.lea(exe::rax, syscall_entry_);
        a.imm(exe::rdx, 0);
        raw({0x0F, 0x30});                          // wrmsr
        a.imm(exe::rcx, 0xC0000084u);               // IA32_FMASK: clear IF on syscall
        a.imm(exe::rax, 0x200u);
        a.imm(exe::rdx, 0);
        raw({0x0F, 0x30});                          // wrmsr

        a.imm(exe::rcx, 0);
        a.imm(exe::rdx, 0);
        a.imm(exe::rax, 7);
        raw({0x0F, 0x01, 0xD1});                    // xsetbv: XCR0 = x87 | SSE | AVX
        raw({0xDB, 0xE3});                          // fninit
        a.imm(exe::rax, B_.mxcsr);
        a.ldmxcsr(M{exe::rax, 0});

        a.imm(exe::rsi, B_.devices);
        a.imm(exe::rcx, kDeviceInit.size());
        {
            const Asm::Label loop = a.here();
            a.load32(exe::rax, M{exe::rsi, 0});
            a.mov32(exe::rdx, exe::rax);
            a.shr(exe::rdx, 8);
            raw({0xEE, 0xE6, 0x80});                // out dx, al ; out 0x80, al (the customary I/O delay)
            a.alu(Alu::Add, exe::rsi, 4);
            a.dec(exe::rcx);
            a.jcc(CC::NE, loop);
        }

        load_state(exe::rbx);
        emit_paging_check();
        // avx2_enabled: CR4.OSXSAVE, XCR0[2:0] == 7, MXCSR == 0x1F80
        {
            const Asm::Label bad = a.label();
            raw({0x0F, 0x20, 0xE0});                // mov rax, cr4
            a.test_imm(exe::rax, 0x40000);
            a.jcc(CC::E, bad);
            a.imm(exe::rcx, 0);
            raw({0x0F, 0x01, 0xD0});                // xgetbv
            a.alu(Alu::And, exe::rax, 7);
            a.alu(Alu::Cmp, exe::rax, 7);
            a.jcc(CC::NE, bad);
            a.alu(Alu::Sub, exe::rsp, 16);
            a.stmxcsr(M{exe::rsp, 0});
            a.load32(exe::rax, M{exe::rsp, 0});
            a.alu(Alu::Add, exe::rsp, 16);
            a.alu(Alu::Cmp, exe::rax, int32_t(kMxcsr));
            a.jcc(CC::NE, bad);
            a.store_imm(stat(exe::rbx, kAvxOk), 1);
            a.bind(bad);
        }
        raw({0x0F, 0x20, 0xD8});                    // mov rax, cr3
        a.store(stat(exe::rbx, kCr3), exe::rax);
        a.imm(exe::rax, kHalBootMagic);
        a.store(stat(exe::rbx, kMagic), exe::rax);

        // KernelCtx
        a.imm(exe::rdi, L_.ctx);
        for (size_t r = 0; r < L_.regions.size(); ++r) {
            const Region& R = L_.regions[r];
            a.imm(exe::rax, R.at);
            a.store(M{exe::rdi, abi::ctx_arg_offset(R.arg)}, exe::rax);
            a.imm(exe::rcx, R.bytes);
            a.imm(exe::rdx, 1);
            for (const M& m : {M{exe::rdi, abi::kCtxRegionBoundsOffset + 24 * int32_t(r)},
                               M{exe::rbx, int32_t(offsetof(HalState, shadow) + 24 * r)}}) {
                a.store(m, exe::rax);
                a.store(M{m.base, m.disp + 8}, exe::rcx);
                a.store(M{m.base, m.disp + 16}, exe::rdx);
            }
        }
        for (const exe::ScalarProvision& s : cfg_.scalars) {
            a.imm(exe::rax, s.value);
            a.store(M{exe::rdi, abi::ctx_arg_offset(s.arg)}, exe::rax);
        }
        a.imm(exe::rax, L_.regions.size());
        a.store32(M{exe::rdi, abi::kCtxRegionCountOffset}, exe::rax);
        a.store(M{exe::rbx, int32_t(offsetof(HalState, region_count))}, exe::rax);
        a.imm(exe::rax, ro_va_ + cfg_.ro_rodata);
        a.store(M{exe::rdi, int32_t(offsetof(abi::KernelCtx, rodata))}, exe::rax);
        a.imm(exe::rax, ro_va_ + cfg_.ro_zero);
        a.store(M{exe::rdi, abi::kCtxWatchdogFlagOffset}, exe::rax);
        a.store(M{exe::rdi, abi::kCtxCapCtxOffset}, exe::rbx);
        if (cfg_.has_const_pool) {
            a.imm(exe::rax, ro_va_ + cfg_.ro_const_pool);
            a.store(M{exe::rdi, abi::kCtxConstPoolOffset}, exe::rax);
        }
        a.alu(Alu::Sub, exe::rsp, 64);              // shadow space; 64-byte aligned at the call
        if (cfg_.uses_cap_gate && cfg_.local_stack_bytes != 0) {
            a.lea(exe::rax, M{exe::rsp, -8});       // the slot of the body's return address
            a.store(M{exe::rbx, int32_t(offsetof(HalState, stack_hi))}, exe::rax);
            a.alu(Alu::Sub, exe::rax, int32_t(cfg_.local_stack_bytes));
            a.store(M{exe::rbx, int32_t(offsetof(HalState, stack_min))}, exe::rax);
        }
        const auto bind_reg = [&](Reg r, int8_t arg) {
            if (arg >= 0) a.load(r, M{exe::rdi, abi::ctx_arg_offset(size_t(arg))});
            else a.imm(r, 0);
        };
        bind_reg(exe::rcx, cfg_.rcx_arg);
        bind_reg(exe::rdx, cfg_.rdx_arg);
        bind_reg(exe::r8, cfg_.r8_arg);
        a.imm(exe::r9, cfg_.r9_rodata ? ro_va_ + cfg_.ro_rodata : L_.ctx);
        a.imm(exe::rbp, 0);
        a.call(body_);
        if (cfg_.ret_void) a.imm(exe::rax, 0);
        else a.normalize_rax(cfg_.ret);
        a.mov(exe::rcx, exe::rax);
        a.jmp(halt_);
    }

    // wx_page_flags_ok: CR0.WP and EFER.NXE, every entry of the map rows as built, and no page both writable and executable.
    // The tables are read back through themselves. rbx = &HalState.
    void emit_paging_check() {
        const Asm::Label bad = a.label();
        raw({0x0F, 0x20, 0xC0});                    // mov rax, cr0
        a.shr(exe::rax, 16);
        a.alu(Alu::And, exe::rax, 0x8001);          // PG, WP
        a.alu(Alu::Cmp, exe::rax, 0x8001);
        a.jcc(CC::NE, bad);
        a.imm(exe::rcx, 0xC0000080u);
        raw({0x0F, 0x32});                          // rdmsr
        a.test_imm(exe::rax, 0x800);
        a.jcc(CC::E, bad);
        a.imm(exe::rsi, B_.rows);
        a.imm(exe::r8, B_.nrows);
        const Asm::Label row = a.here();
        a.load32(exe::rdi, M{exe::rsi, 0});
        a.load(exe::rdx, M{exe::rsi, 4});           // the value (lo | hi << 32)
        a.load32(exe::rcx, M{exe::rsi, 12});
        const Asm::Label entry = a.here();
        a.load(exe::rax, M{exe::rdi, 0});
        a.alu(Alu::And, exe::rax, ~0x60);           // the CPU sets the accessed and dirty bits
        a.alu(Alu::Cmp, exe::rax, exe::rdx);
        a.jcc(CC::NE, bad);
        a.alu(Alu::Add, exe::rdi, 8);
        a.alu(Alu::Add, exe::rdx, int32_t(kPage));
        a.dec(exe::rcx);
        a.jcc(CC::NE, entry);
        a.alu(Alu::Add, exe::rsi, 16);
        a.dec(exe::r8);
        a.jcc(CC::NE, row);
        a.imm(exe::rsi, L_.pt_ioapic);              // the leaf tables are contiguous: I/O APIC, Local APIC, npt low ones
        a.imm(exe::rcx, uint64_t(L_.npt + 2) * 512);
        const Asm::Label leaf = a.here(), next = a.label();
        a.load(exe::rax, M{exe::rsi, 0});
        a.mov(exe::rdx, exe::rax);
        a.shr(exe::rdx, 63);
        a.jcc(CC::NE, next);                        // NX
        a.alu(Alu::And, exe::rax, 3);
        a.alu(Alu::Cmp, exe::rax, 3);
        a.jcc(CC::E, bad);
        a.bind(next);
        a.alu(Alu::Add, exe::rsi, 8);
        a.dec(exe::rcx);
        a.jcc(CC::NE, leaf);
        a.store_imm(stat(exe::rbx, kWxOk), 1);
        a.bind(bad);
    }

    // ---- interrupt entry: kStubs stubs of kStubBytes, then the handlers
    void emit_stubs(KernelText& T) {
        a.bind(stubs_);
        const Asm::Label fault = a.label(), irq0 = a.label(), master = a.label(), slave = a.label(), other = a.label();
        const size_t base = a.b.size();
        for (size_t v = 0; v < kStubs; ++v) {
            if (v < 32) {
                const bool code = v == 8 || (v >= 10 && v <= 14) || v == 17 || v == 21 || v == 29 || v == 30;  // the CPU pushed one
                if (!code) raw({0x6A, 0x00});
                raw({0x6A, uint8_t(v)});
                a.jmp(fault);
            } else {
                a.jmp(v == 32 ? irq0 : v < 40 ? master : v < 48 ? slave : other);
            }
            while (a.b.size() < base + (v + 1) * kStubBytes) raw({0xCC});
        }

        static constexpr Reg kVolatile[] = {exe::rax, exe::rcx, exe::rdx, exe::rsi, exe::rdi, exe::r8, exe::r9, exe::r10, exe::r11};
        const auto enter = [&] {
            for (const Reg r : kVolatile) a.push(r);
        };
        const auto leave = [&] {
            for (size_t i = std::size(kVolatile); i-- > 0;) a.pop(kVolatile[i]);
            raw({0x48, 0xCF});                      // iretq
        };
        const auto count = [&](Stat s) {
            load_state(exe::rcx);
            a.imm(exe::rax, 1);
            a.lock_xadd(stat(exe::rcx, s), exe::rax);
        };
        // IRQ0: the PIT tick. No handler touches a vector register, so the interrupted code keeps all of them.
        a.align(16);
        T.irq0 = at();
        a.bind(irq0);
        enter();
        count(kTicks);
        raw({0xB0, 0x20, 0xE6, 0x20});              // mov al, 0x20 ; out 0x20, al: EOI
        leave();
        // Any other line of the first PIC (IRQ7: spurious unless its in-service bit is set; a spurious one gets no EOI)
        a.bind(master);
        enter();
        count(kSpurious);
        {
            const Asm::Label none = a.label();
            raw({0xB0, 0x0B, 0xE6, 0x20, 0xE4, 0x20, 0xA8, 0xFE});  // OCW3: read ISR ; in al, 0x20 ; test al, 0xFE
            a.jcc(CC::E, none);
            raw({0xB0, 0x20, 0xE6, 0x20});
            a.bind(none);
        }
        leave();
        // The second PIC (IRQ15 likewise; the first PIC saw a real cascade interrupt and always gets its EOI)
        a.bind(slave);
        enter();
        count(kSpurious);
        {
            const Asm::Label none = a.label();
            raw({0xB0, 0x0B, 0xE6, 0xA0, 0xE4, 0xA0, 0x84, 0xC0});  // read ISR ; test al, al
            a.jcc(CC::E, none);
            raw({0xB0, 0x20, 0xE6, 0xA0});
            a.bind(none);
            raw({0xB0, 0x20, 0xE6, 0x20});
        }
        leave();
        a.bind(other);
        enter();
        count(kSpurious);
        leave();

        // Every exception: one line on COM1, then exit code 99. [rsp]: vector, error code, rip, cs, rflags, rsp, ss
        a.align(16);
        T.fault = at();
        a.bind(fault);
        const Asm::Label die = a.label();
        a.pop(exe::r12);                            // vector
        a.pop(exe::r13);                            // error code
        a.pop(exe::r14);                            // rip
        load_state(exe::rbx);
        a.load(exe::rax, stat(exe::rbx, kFaults));
        a.inc(exe::rax);
        a.store(stat(exe::rbx, kFaults), exe::rax);
        a.alu(Alu::Cmp, exe::rax, 1);
        a.jcc(CC::NE, die);                         // a fault inside this handler
        const auto say = [&](uint32_t text, size_t n) {
            a.imm(exe::rsi, text);
            a.imm(exe::rdi, n);
            a.call(puts_);
        };
        const auto hex = [&](Reg v) {               // 16 digits; v is saved by putc
            a.imm(exe::rbp, 16);
            const Asm::Label digit = a.here(), dec = a.label();
            a.mov(exe::rax, v);
            a.shr(exe::rax, 60);
            a.alu(Alu::Add, exe::rax, '0');
            a.alu(Alu::Cmp, exe::rax, '9');
            a.jcc(CC::BE, dec);
            a.alu(Alu::Add, exe::rax, 'a' - '9' - 1);
            a.bind(dec);
            a.shl(v, 4);
            a.call(putc_);
            a.dec(exe::rbp);
            a.jcc(CC::NE, digit);
        };
        say(B_.fault, kFaultText.size());
        {                                           // the vector in decimal (0..31)
            const Asm::Label ones = a.label();
            a.imm(exe::rdx, 0);
            a.mov(exe::rax, exe::r12);
            a.imm(exe::rcx, 10);
            a.div(exe::rcx);
            a.mov(exe::r12, exe::rdx);
            a.test(exe::rax, exe::rax);
            a.jcc(CC::E, ones);
            a.alu(Alu::Add, exe::rax, '0');
            a.call(putc_);
            a.bind(ones);
            a.lea(exe::rax, M{exe::r12, '0'});
            a.call(putc_);
        }
        say(B_.rip, kRipText.size());
        hex(exe::r14);
        say(B_.cr2, kCr2Text.size());
        raw({0x41, 0x0F, 0x20, 0xD6});              // mov r14, cr2
        hex(exe::r14);
        say(B_.fend, kFaultEnd.size());
        a.bind(die);
        a.imm(exe::rcx, kExitFault);
        a.jmp(halt_);
    }

    // halt(rcx = code): isa-debug-exit, then ACPI S5 of QEMU's PM device, then a stopped CPU
    void emit_halt() {
        a.bind(halt_);
        raw({0xFA});                                // cli
        a.mov(exe::rax, exe::rcx);
        a.alu(Alu::And, exe::rax, 0x7F);
        raw({0xE7, 0xF4});                          // out 0xF4, eax
        a.imm(exe::rdx, 0x604);
        a.imm(exe::rax, 0x2000);
        raw({0x66, 0xEF});                          // out dx, ax
        const Asm::Label stop = a.here();
        raw({0xFA, 0xF4});                          // cli ; hlt
        a.jmp(stop);
    }

    void emit_serial() {
        // putc(al): waits (bounded) for the transmitter; clobbers rcx, rdx, rax
        a.align(16);
        a.bind(putc_);
        {
            const Asm::Label ready = a.label();
            a.push(exe::rax);
            a.imm(exe::rdx, kCom1 + 5);
            a.imm(exe::rcx, 1u << 20);
            const Asm::Label poll = a.here();
            raw({0xEC, 0xA8, 0x20});                // in al, dx ; test al, 0x20
            a.jcc(CC::NE, ready);
            a.pause();
            a.dec(exe::rcx);
            a.jcc(CC::NE, poll);
            a.bind(ready);
            a.pop(exe::rax);
            a.imm(exe::rdx, kCom1);
            raw({0xEE});                            // out dx, al
            a.ret();
        }
        // puts(rsi = text, rdi = bytes): clobbers rsi, rdi and putc's
        a.align(16);
        a.bind(puts_);
        {
            const Asm::Label done = a.label();
            const Asm::Label loop = a.here();
            a.test(exe::rdi, exe::rdi);
            a.jcc(CC::E, done);
            a.load8(exe::rax, M{exe::rsi, 0});
            a.call(putc_);
            a.inc(exe::rsi);
            a.dec(exe::rdi);
            a.jmp(loop);
            a.bind(done);
            a.ret();
        }
    }

    // ---- __jot_hal_dispatch(ecx = CapOpId, rdx = &KernelCtx) -> rax
    // rdi = &KernelCtx, rbx = &HalState, rbp = op, r12..r14 = cap_args[0..2] (each read once)
    void emit_dispatch() {
        static constexpr Reg kSaved[] = {exe::rbx, exe::rbp, exe::rsi, exe::rdi, exe::r12, exe::r13, exe::r14, exe::r15};
        constexpr int32_t kSavedBytes = 8 * int32_t(std::size(kSaved));
        const Asm::Label denied = a.label(), denied_write = a.label(), leave = a.label(), room = a.label();
        const auto granted = [&](uint32_t op) { return (required_cap_bit(op) & cfg_.granted_caps) != 0; };
        for (const Reg r : kSaved) a.push(r);
        a.imm(exe::rdi, L_.ctx);
        load_state(exe::rbx);
        a.mov32(exe::rbp, exe::rcx);
        // 1. the one KernelCtx, with the bounds _boot64 wrote
        a.alu(Alu::Cmp, exe::rdx, exe::rdi);
        a.jcc(CC::NE, denied);
        a.alu(Alu::Cmp, exe::rbx, M{exe::rdi, abi::kCtxCapCtxOffset});
        a.jcc(CC::NE, denied);
        a.load32(exe::rax, M{exe::rdi, abi::kCtxRegionCountOffset});
        a.alu(Alu::Cmp, exe::rax, M{exe::rbx, int32_t(offsetof(HalState, region_count))});
        a.jcc(CC::NE, denied);
        a.imm(exe::rcx, 0);
        {
            const Asm::Label loop = a.here();
            a.load(exe::rax, M{exe::rdi, abi::kCtxRegionBoundsOffset, exe::rcx, 8});
            a.alu(Alu::Cmp, exe::rax, M{exe::rbx, int32_t(offsetof(HalState, shadow)), exe::rcx, 8});
            a.jcc(CC::NE, denied);
            a.inc(exe::rcx);
            a.alu(Alu::Cmp, exe::rcx, int32_t(3 * abi::kKernelCtxMaxRegions));
            a.jcc(CC::B, loop);
        }
        // 2. a HAL operation whose capability the unit was granted
        const Asm::Label ring3_exec = a.label(), hal_blk_rw = a.label(), hal_fb_blit = a.label(),
                         hal_net_tx = a.label(), hal_net_rx = a.label(), hal_input_poll = a.label();
        if (granted(kOpHalRing3Exec)) {
            a.alu(Alu::Cmp, exe::rbp, int32_t(kOpHalRing3Exec));
            const Asm::Label not_r3 = a.label();
            a.jcc(CC::NE, not_r3);
            a.imm(exe::rax, B_.exe_const);
            a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
            a.imm(exe::rcx, kOpHalTicks);           // kOpHalRing3Exec shares kCapIrq with kOpHalTicks
            raw({0x48, 0x0F, 0xA3, 0xC8});          // bt rax, rcx
            a.jcc(CC::AE, denied);
            a.load(exe::r12, M{exe::rdi, abi::cap_arg_offset(0)});
            a.jmp(ring3_exec);
            a.bind(not_r3);
        }
        if ((cfg_.hal_ops_v024 & 1u) != 0 && granted(kOpHalBlkRw)) {
            a.alu(Alu::Cmp, exe::rbp, int32_t(kOpHalBlkRw));
            const Asm::Label not_blk = a.label();
            a.jcc(CC::NE, not_blk);
            a.imm(exe::rax, B_.exe_const);
            a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
            a.imm(exe::rcx, kOpHalPortIn);          // kOpHalBlkRw shares kCapMmio with kOpHalPortIn
            raw({0x48, 0x0F, 0xA3, 0xC8});          // bt rax, rcx
            a.jcc(CC::AE, denied);
            a.load(exe::r12, M{exe::rdi, abi::cap_arg_offset(0)});
            a.load(exe::r13, M{exe::rdi, abi::cap_arg_offset(1)});
            a.load(exe::r14, M{exe::rdi, abi::cap_arg_offset(2)});
            a.load(exe::r15, M{exe::rdi, abi::cap_arg_offset(3)});
            a.jmp(hal_blk_rw);
            a.bind(not_blk);
        }
        if ((cfg_.hal_ops_v024 & 2u) != 0 && granted(kOpHalFbBlit)) {
            a.alu(Alu::Cmp, exe::rbp, int32_t(kOpHalFbBlit));
            const Asm::Label not_fb = a.label();
            a.jcc(CC::NE, not_fb);
            a.imm(exe::rax, B_.exe_const);
            a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
            a.imm(exe::rcx, kOpHalPortIn);          // kOpHalFbBlit shares kCapMmio with kOpHalPortIn
            raw({0x48, 0x0F, 0xA3, 0xC8});          // bt rax, rcx
            a.jcc(CC::AE, denied);
            a.load(exe::r12, M{exe::rdi, abi::cap_arg_offset(0)});
            a.load(exe::r13, M{exe::rdi, abi::cap_arg_offset(1)});
            a.load(exe::r14, M{exe::rdi, abi::cap_arg_offset(2)});
            a.load(exe::r15, M{exe::rdi, abi::cap_arg_offset(3)});
            a.jmp(hal_fb_blit);
            a.bind(not_fb);
        }
        if ((cfg_.hal_ops_v024 & 4u) != 0 && granted(kOpHalNetTx)) {
            a.alu(Alu::Cmp, exe::rbp, int32_t(kOpHalNetTx));
            const Asm::Label not_ntx = a.label();
            a.jcc(CC::NE, not_ntx);
            a.imm(exe::rax, B_.exe_const);
            a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
            a.imm(exe::rcx, kOpHalPortIn);          // kOpHalNetTx shares kCapMmio with kOpHalPortIn
            raw({0x48, 0x0F, 0xA3, 0xC8});          // bt rax, rcx
            a.jcc(CC::AE, denied);
            a.load(exe::r12, M{exe::rdi, abi::cap_arg_offset(0)});
            a.load(exe::r13, M{exe::rdi, abi::cap_arg_offset(1)});
            a.jmp(hal_net_tx);
            a.bind(not_ntx);

            a.alu(Alu::Cmp, exe::rbp, int32_t(kOpHalNetRx));
            const Asm::Label not_nrx = a.label();
            a.jcc(CC::NE, not_nrx);
            a.imm(exe::rax, B_.exe_const);
            a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
            a.imm(exe::rcx, kOpHalPortIn);          // kOpHalNetRx shares kCapMmio with kOpHalPortIn
            raw({0x48, 0x0F, 0xA3, 0xC8});          // bt rax, rcx
            a.jcc(CC::AE, denied);
            a.load(exe::r12, M{exe::rdi, abi::cap_arg_offset(0)});
            a.load(exe::r13, M{exe::rdi, abi::cap_arg_offset(1)});
            a.load(exe::r14, M{exe::rdi, abi::cap_arg_offset(2)});
            a.jmp(hal_net_rx);
            a.bind(not_nrx);
        }
        if ((cfg_.hal_ops_v024 & 8u) != 0 && granted(kOpHalInputPoll)) {
            a.alu(Alu::Cmp, exe::rbp, int32_t(kOpHalInputPoll));
            const Asm::Label not_inp = a.label();
            a.jcc(CC::NE, not_inp);
            a.imm(exe::rax, B_.exe_const);
            a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
            a.imm(exe::rcx, kOpHalTicks);           // kOpHalInputPoll shares kCapIrq with kOpHalTicks
            raw({0x48, 0x0F, 0xA3, 0xC8});          // bt rax, rcx
            a.jcc(CC::AE, denied);
            a.jmp(hal_input_poll);
            a.bind(not_inp);
        }
        a.lea(exe::rax, M{exe::rbp, -int32_t(kCapOpHalMin)});
        a.alu(Alu::Cmp, exe::rax, int32_t(kCapOpHalLast - kCapOpHalMin));
        a.jcc(CC::A, denied);
        a.imm(exe::rax, B_.exe_const);
        a.load(exe::rax, M{exe::rax, int32_t(offsetof(exe::ExeConst, allowed_ops))});
        raw({0x48, 0x0F, 0xA3, 0xE8});              // bt rax, rbp
        a.jcc(CC::AE, denied);
        a.load(exe::r12, M{exe::rdi, abi::cap_arg_offset(0)});
        a.load(exe::r13, M{exe::rdi, abi::cap_arg_offset(1)});
        a.load(exe::r14, M{exe::rdi, abi::cap_arg_offset(2)});
        std::array<Asm::Label, kCapOpHalLast + 1> h{};
        for (uint32_t op = kCapOpHalMin; op <= kCapOpHalLast; ++op) {
            if (!granted(op)) continue;
            h[op] = a.label();
            a.alu(Alu::Cmp, exe::rbp, int32_t(op));
            a.jcc(CC::E, h[op]);
        }
        a.bind(denied);
        a.imm(exe::rcx, 1);
        a.lock_xadd(stat(exe::rbx, kDenied), exe::rcx);
        a.imm(exe::rax, kHalDenied);
        a.bind(leave);
        a.bind(ring3_done_);
        for (size_t i = std::size(kSaved); i-- > 0;) a.pop(kSaved[i]);
        a.ret();
        a.bind(denied_write);
        a.imm(exe::rcx, 1);
        a.lock_xadd(stat(exe::rbx, kDenied), exe::rcx);
        a.imm(exe::rax, 1);
        a.jmp(leave);

        // rax = min(rax, limit) (limit in rcx)
        const auto min_rcx = [&] {
            a.alu(Alu::Cmp, exe::rax, exe::rcx);
            a.cmov(CC::A, exe::rax, exe::rcx);
        };
        if (granted(kOpHalSerialWrite)) {           // (r12 = buf, r13 = len) -> min(len, room, 4096) bytes sent
            const Asm::Label done = a.label();
            a.bind(h[kOpHalSerialWrite]);
            a.imm(exe::rdx, 0);
            a.call(room);
            a.alu(Alu::Cmp, exe::rax, -1);
            a.jcc(CC::E, denied);
            a.mov(exe::rcx, exe::r13);
            min_rcx();
            a.imm(exe::rcx, kHalSerialMax);
            min_rcx();
            a.mov(exe::r15, exe::rax);
            a.imm(exe::rsi, 0);
            const Asm::Label loop = a.here();
            a.alu(Alu::Cmp, exe::rsi, exe::r15);
            a.jcc(CC::AE, done);
            a.load8(exe::rax, M{exe::r12, 0, exe::rsi, 1});
            a.call(putc_);
            a.inc(exe::rsi);
            a.jmp(loop);
            a.bind(done);
            a.mov(exe::rax, exe::r15);
            a.jmp(leave);
        }
        if (granted(kOpHalTicks)) {
            a.bind(h[kOpHalTicks]);
            a.load(exe::rax, stat(exe::rbx, kTicks));
            a.jmp(leave);
            a.bind(h[kOpHalWaitIrq]);
            raw({0xFB, 0xF4, 0xFA});                // sti ; hlt ; cli (sti takes effect after hlt: no wake-up is lost)
            a.load(exe::rax, stat(exe::rbx, kTicks));
            a.jmp(leave);

            a.bind(h[kOpHalIrqStats]);              // (r12 = out, r13 = slots) -> min(slots, room / 8, 8) slots written
            const Asm::Label done = a.label();
            a.imm(exe::rdx, 1);
            a.call(room);
            a.alu(Alu::Cmp, exe::rax, -1);
            a.jcc(CC::E, denied);
            a.test_imm(exe::r12, 7);
            a.jcc(CC::NE, denied);
            a.shr(exe::rax, 3);
            a.mov(exe::rcx, exe::r13);
            min_rcx();
            a.imm(exe::rcx, kHalStatsSlots);
            min_rcx();
            a.imm(exe::rsi, 0);
            const Asm::Label loop = a.here();
            a.alu(Alu::Cmp, exe::rsi, exe::rax);
            a.jcc(CC::AE, done);
            a.load(exe::rcx, M{exe::rbx, int32_t(offsetof(HalState, stats)), exe::rsi, 8});
            a.store(M{exe::r12, 0, exe::rsi, 8}, exe::rcx);
            a.inc(exe::rsi);
            a.jmp(loop);
            a.bind(done);
            a.jmp(leave);

            a.bind(h[kOpHalHalt]);
            a.mov(exe::rcx, exe::r12);
            a.jmp(halt_);
        }
        // v0.1.3 / v0.1.9: multi-process hardware Ring-3 execution via iretq + IA32_LSTAR syscall/sysret IPC gate
        // r12 = (task_id << 32) | payload32: task_id 0 (legacy v3) -> stack0+0, 1 (producer) -> stack0+32, 2 (consumer) -> stack1+64
        if (granted(kOpHalRing3Exec)) {
            const Asm::Label t1 = a.label(), t2 = a.label(), go = a.label();
            a.align(16);
            a.bind(ring3_exec);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, k_rsp))}, exe::rsp);
            a.store_imm(M{exe::rbx, int32_t(offsetof(HalState, ring3_syscalls))}, 0);
            a.mov(exe::rcx, exe::r12);
            a.shr(exe::rcx, 32);                    // task_id
            a.mov32(exe::rdi, exe::r12);            // zero-extended payload32 -> Ring-3 rdi
            a.imm(exe::rsi, L_.user_stack_top - 16);
            a.imm(exe::rdx, L_.user_code);
            a.alu(Alu::Cmp, exe::rcx, 1);
            a.jcc(CC::E, t1);
            a.alu(Alu::Cmp, exe::rcx, 2);
            a.jcc(CC::E, t2);
            a.jmp(go);
            a.bind(t1);
            a.imm(exe::rdx, L_.user_code + 32);     // Producer task on guarded user_stack
            a.jmp(go);
            a.bind(t2);
            a.imm(exe::rsi, L_.user_stack1_top - 16);  // Consumer task on separate hardware-guarded user_stack1
            a.imm(exe::rdx, L_.user_code + 64);
            a.bind(go);
            a.imm(exe::rax, kSelUserData);          // SS = 0x1B (Ring 3)
            a.push(exe::rax);
            a.push(exe::rsi);                       // RSP (P|RW|U|NX isolated task stack)
            a.imm(exe::rax, 0x0002u);               // RFLAGS (IF=0 deterministic)
            a.push(exe::rax);
            a.imm(exe::rax, kSelUserCode);          // CS = 0x23 (Ring 3 64-bit code)
            a.push(exe::rax);
            a.push(exe::rdx);                       // RIP (P|U RX W^X user code entry)
            raw({0x48, 0xCF});                      // iretq -> hardware Ring 3 (CPL=3)
        }
        // Hardware IA32_LSTAR entry point (always bound so _boot64 wrmsr resolves)
        a.align(16);
        a.bind(syscall_entry_);
        {
            const Asm::Label chk_send = a.label(), chk_recv = a.label(), do_exit = a.label(), ret_user = a.label();
            load_state(exe::r8);
            a.store(M{exe::r8, int32_t(offsetof(HalState, user_rsp))}, exe::rsp);
            a.load(exe::rsp, M{exe::r8, int32_t(offsetof(HalState, k_rsp))});
            a.load(exe::r9, M{exe::r8, int32_t(offsetof(HalState, ring3_syscalls))});
            a.inc(exe::r9);
            a.store(M{exe::r8, int32_t(offsetof(HalState, ring3_syscalls))}, exe::r9);

            // SYS_RING3_PING (1): print "[R3]" and return 1
            a.alu(Alu::Cmp, exe::rax, 1);
            a.jcc(CC::NE, chk_send);
            a.push(exe::rcx); a.push(exe::r11); a.push(exe::r8); a.push(exe::rdi);
            for (const uint8_t ch : {'[', 'R', '3', ']'}) { a.imm(exe::rax, ch); a.call(putc_); }
            a.pop(exe::rdi); a.pop(exe::r8); a.pop(exe::r11); a.pop(exe::rcx);
            a.imm(exe::rax, 1);
            a.jmp(ret_user);

            // SYS_IPC_SEND (2): store rdi -> HalState::ipc_msg, print "[P1]", return 1
            a.bind(chk_send);
            a.alu(Alu::Cmp, exe::rax, 2);
            a.jcc(CC::NE, chk_recv);
            a.store(M{exe::r8, int32_t(offsetof(HalState, ipc_msg))}, exe::rdi);
            a.push(exe::rcx); a.push(exe::r11); a.push(exe::r8); a.push(exe::rdi);
            for (const uint8_t ch : {'[', 'P', '1', ']'}) { a.imm(exe::rax, ch); a.call(putc_); }
            a.pop(exe::rdi); a.pop(exe::r8); a.pop(exe::r11); a.pop(exe::rcx);
            a.imm(exe::rax, 1);
            a.jmp(ret_user);

            // SYS_IPC_RECV (3): print "[P2]", return HalState::ipc_msg in rax
            a.bind(chk_recv);
            a.alu(Alu::Cmp, exe::rax, 3);
            a.jcc(CC::NE, do_exit);
            a.push(exe::rcx); a.push(exe::r11); a.push(exe::r8); a.push(exe::rdi);
            for (const uint8_t ch : {'[', 'P', '2', ']'}) { a.imm(exe::rax, ch); a.call(putc_); }
            a.pop(exe::rdi); a.pop(exe::r8); a.pop(exe::r11); a.pop(exe::rcx);
            a.load(exe::rax, M{exe::r8, int32_t(offsetof(HalState, ipc_msg))});
            a.bind(ret_user);
            a.load(exe::rsp, M{exe::r8, int32_t(offsetof(HalState, user_rsp))});
            raw({0x48, 0x0F, 0x07});                // sysretq -> back to Ring 3 (CS=0x23, SS=0x1B)

            a.bind(do_exit);
            a.load(exe::rax, M{exe::r8, int32_t(offsetof(HalState, ring3_syscalls))});
            a.shl(exe::rax, 32);
            a.mov32(exe::rdi, exe::rdi);            // low 32 bits = Ring-3 exit code
            a.alu(Alu::Or, exe::rax, exe::rdi);
            a.jmp(ring3_done_);
        }
        if (granted(kOpHalPortIn)) {
            // jumps to `no` unless width r13 is 1, 2 or 4 and the r13 ports from r12 on lie in one allowed range
            const auto check_port = [&](Asm::Label no) {
                const Asm::Label width_ok = a.label(), ok = a.label();
                for (const int32_t w : {1, 2, 4}) {
                    a.alu(Alu::Cmp, exe::r13, w);
                    a.jcc(CC::E, width_ok);
                }
                a.jmp(no);
                a.bind(width_ok);
                for (const HalRange& r : kHalPorts) {
                    const Asm::Label next = a.label();
                    a.mov(exe::rax, exe::r12);
                    a.alu(Alu::Sub, exe::rax, int32_t(r.first));
                    a.alu(Alu::Cmp, exe::rax, int32_t(r.last - r.first));  // unsigned: a smaller port wraps to a huge distance
                    a.jcc(CC::A, next);
                    a.alu(Alu::Add, exe::rax, exe::r13);
                    a.alu(Alu::Cmp, exe::rax, int32_t(r.last - r.first + 1));
                    a.jcc(CC::BE, ok);
                    a.jmp(no);
                    a.bind(next);
                }
                a.jmp(no);
                a.bind(ok);
            };
            const auto check_mmio = [&](Asm::Label no) {
                const Asm::Label ok = a.label();
                a.test_imm(exe::r12, 3);
                a.jcc(CC::NE, no);
                for (const HalRange& r : kHalMmio) {
                    a.imm(exe::rcx, r.first);
                    a.mov(exe::rax, exe::r12);
                    a.alu(Alu::Sub, exe::rax, exe::rcx);
                    a.alu(Alu::Cmp, exe::rax, int32_t(r.last - r.first));
                    a.jcc(CC::BE, ok);
                }
                a.jmp(no);
                a.bind(ok);
            };
            const auto by_width = [&](std::initializer_list<uint8_t> b1, std::initializer_list<uint8_t> b2, std::initializer_list<uint8_t> b4) {
                const Asm::Label two = a.label(), four = a.label(), done = a.label();
                a.alu(Alu::Cmp, exe::r13, 2);
                a.jcc(CC::E, two);
                a.jcc(CC::A, four);
                raw(b1);
                a.jmp(done);
                a.bind(two);
                raw(b2);
                a.jmp(done);
                a.bind(four);
                raw(b4);
                a.bind(done);
            };
            a.bind(h[kOpHalPortIn]);                // (r12 = port, r13 = width)
            check_port(denied);
            a.mov32(exe::rdx, exe::r12);
            a.imm(exe::rax, 0);
            by_width({0xEC}, {0x66, 0xED}, {0xED});  // in al | ax | eax, dx
            a.jmp(leave);
            a.bind(h[kOpHalPortOut]);               // (r12 = port, r13 = width, r14 = value)
            check_port(denied_write);
            a.mov32(exe::rdx, exe::r12);
            a.mov32(exe::rax, exe::r14);
            by_width({0xEE}, {0x66, 0xEF}, {0xEF});  // out dx, al | ax | eax
            a.imm(exe::rax, 0);
            a.jmp(leave);
            a.bind(h[kOpHalMmioRead32]);            // (r12 = physical address, mapped 1:1)
            check_mmio(denied);
            a.load32(exe::rax, M{exe::r12, 0});
            a.jmp(leave);
            a.bind(h[kOpHalMmioWrite32]);           // (r12 = physical address, r13 = value)
            check_mmio(denied_write);
            a.store32(M{exe::r12, 0}, exe::r13);
            a.imm(exe::rax, 0);
            a.jmp(leave);
        }
        // v0.2.4: VirtIO-blk legacy PCI split-virtqueue 512B sector DMA (r12=Buf, r13=len, r14=sector, r15=is_write)
        if ((cfg_.hal_ops_v024 & 1u) != 0 && granted(kOpHalBlkRw)) {
            const Asm::Label ready = a.label(), found_pci = a.label(), skip_wr_copy = a.label(), poll_ok = a.label(), blk_done = a.label();
            a.align(16);
            a.bind(hal_blk_rw);
            a.alu(Alu::Cmp, exe::r13, 512);
            a.jcc(CC::B, denied);
            a.alu(Alu::Cmp, exe::r15, 1);
            a.jcc(CC::A, denied);
            a.imm(exe::rdx, 1);
            a.call(room);
            a.alu(Alu::Cmp, exe::rax, -1);
            a.jcc(CC::E, denied);
            a.alu(Alu::Cmp, exe::rax, 512);
            a.jcc(CC::B, denied);

            // Lazy-init VirtIO-blk legacy PCI device (vendor=0x1AF4, device=0x1001)
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, vblk_iobase))});
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, ready);
            a.imm(exe::rsi, 0);
            {
                const Asm::Label scan = a.here();
                a.mov(exe::rax, exe::rsi);
                a.shl(exe::rax, 11);
                a.imm(exe::rcx, 0x80000000u);
                a.alu(Alu::Or, exe::rax, exe::rcx);
                a.imm(exe::rdx, 0xCF8);
                raw({0xEF});                        // out dx, eax
                a.imm(exe::rdx, 0xCFC);
                raw({0xED});                        // in eax, dx
                a.alu(Alu::Cmp, exe::rax, int32_t(0x10011AF4u));
                a.jcc(CC::E, found_pci);
                a.inc(exe::rsi);
                a.alu(Alu::Cmp, exe::rsi, 32);
                a.jcc(CC::B, scan);
                a.jmp(denied);
            }
            a.bind(found_pci);
            a.mov(exe::r8, exe::rsi);
            a.shl(exe::r8, 11);
            a.imm(exe::rax, 0x80000000u);
            a.alu(Alu::Or, exe::r8, exe::rax);
            // Enable PCI I/O Space (bit 0) + Bus Master DMA (bit 2) at reg 0x04
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x04);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.imm(exe::rdx, 0xCFC);
            raw({0xED});
            a.alu(Alu::Or, exe::rax, 0x05);
            a.mov(exe::r9, exe::rax);
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x04);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.mov(exe::rax, exe::r9);
            a.imm(exe::rdx, 0xCFC);
            raw({0xEF});
            // Read BAR0 (reg 0x10): must be I/O BAR (bit 0 == 1)
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x10);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.imm(exe::rdx, 0xCFC);
            raw({0xED});
            a.test_imm(exe::rax, 1);
            a.jcc(CC::E, denied);
            a.alu(Alu::And, exe::rax, int32_t(~3));
            a.test(exe::rax, exe::rax);
            a.jcc(CC::E, denied);
            a.mov(exe::r9, exe::rax);               // r9 = vblk_iobase
            // Legacy VirtIO init: reset(0) -> ACK|DRIVER(3) -> guest_features(0) -> sel(0) -> qsz -> pfn -> DRIVER_OK(7)
            a.lea(exe::rdx, M{exe::r9, 18});
            a.imm(exe::rax, 0);
            raw({0xEE});                            // out dx, al (reset)
            a.imm(exe::rax, 3);
            raw({0xEE});                            // out dx, al (ACKNOWLEDGE | DRIVER)
            a.lea(exe::rdx, M{exe::r9, 4});
            a.imm(exe::rax, 0);
            raw({0xEF});                            // out dx, eax (guest features = 0)
            a.lea(exe::rdx, M{exe::r9, 14});
            a.imm(exe::rax, 0);
            raw({0x66, 0xEF});                      // out dx, ax (queue select = 0)
            a.lea(exe::rdx, M{exe::r9, 12});
            a.imm(exe::rax, 0);
            raw({0x66, 0xED});                      // in ax, dx (queue size)
            a.alu(Alu::Cmp, exe::rax, 4);
            a.jcc(CC::B, denied);
            a.alu(Alu::Cmp, exe::rax, 1024);
            a.jcc(CC::A, denied);
            a.mov(exe::r10, exe::rax);              // r10 = qsz
            a.lea(exe::rdx, M{exe::r9, 8});
            a.imm(exe::rax, L_.dma_vring >> 12);
            raw({0xEF});                            // out dx, eax (queue PFN)
            a.lea(exe::rdx, M{exe::r9, 18});
            a.imm(exe::rax, 7);
            raw({0xEE});                            // out dx, al (ACKNOWLEDGE | DRIVER | DRIVER_OK)
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vblk_iobase))}, exe::r9);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vblk_qsz))}, exe::r10);
            a.store_imm(M{exe::rbx, int32_t(offsetof(HalState, vblk_avail_idx))}, 0);
            a.store_imm(M{exe::rbx, int32_t(offsetof(HalState, vblk_used_idx))}, 0);

            a.bind(ready);
            a.load(exe::r9, M{exe::rbx, int32_t(offsetof(HalState, vblk_iobase))});
            a.load(exe::r10, M{exe::rbx, int32_t(offsetof(HalState, vblk_qsz))});
            a.imm(exe::r8, L_.dma_data);
            // virtio_blk_outhdr at dma_data+0: type (0=IN, 1=OUT), ioprio=0, sector=r14; status at dma_data+576 = 0xFF
            a.store32(M{exe::r8, 0}, exe::r15);
            a.imm(exe::rax, 0);
            a.store32(M{exe::r8, 4}, exe::rax);
            a.store(M{exe::r8, 8}, exe::r14);
            a.imm(exe::rax, 0xFF);
            a.store8(M{exe::r8, 576}, exe::rax);
            // If write (r15 != 0), copy 512B from caller buffer r12 -> dma_data+64
            a.test(exe::r15, exe::r15);
            a.jcc(CC::E, skip_wr_copy);
            a.mov(exe::rsi, exe::r12);
            a.lea(exe::rdi, M{exe::r8, 64});
            a.imm(exe::rcx, 512);
            a.rep_movsb();
            a.bind(skip_wr_copy);
            // Build 3-descriptor chain at dma_vring (r11)
            a.imm(exe::r11, L_.dma_vring);
            a.store(M{exe::r11, 0}, exe::r8);
            a.imm(exe::rax, 16);
            a.store32(M{exe::r11, 8}, exe::rax);
            a.imm(exe::rax, 1);                     // VRING_DESC_F_NEXT
            a.store16(M{exe::r11, 12}, exe::rax);
            a.store16(M{exe::r11, 14}, exe::rax);   // next = 1
            a.lea(exe::rax, M{exe::r8, 64});
            a.store(M{exe::r11, 16}, exe::rax);
            a.imm(exe::rax, 512);
            a.store32(M{exe::r11, 24}, exe::rax);
            a.imm(exe::rax, 3);                     // read: NEXT | WRITE (device writes bounce buf)
            a.imm(exe::rcx, 1);                     // write: NEXT (device reads bounce buf)
            a.test(exe::r15, exe::r15);
            a.cmov(CC::NE, exe::rax, exe::rcx);
            a.store16(M{exe::r11, 28}, exe::rax);
            a.imm(exe::rax, 2);
            a.store16(M{exe::r11, 30}, exe::rax);   // next = 2
            a.lea(exe::rax, M{exe::r8, 576});
            a.store(M{exe::r11, 32}, exe::rax);
            a.imm(exe::rax, 1);
            a.store32(M{exe::r11, 40}, exe::rax);
            a.imm(exe::rax, 2);                     // VRING_DESC_F_WRITE (device writes status byte)
            a.store16(M{exe::r11, 44}, exe::rax);
            a.imm(exe::rax, 0);
            a.store16(M{exe::r11, 46}, exe::rax);
            // avail_base = r11 + 16*qsz; used_base = r11 + align_up(18*qsz + 6, 4096)
            a.mov(exe::rdi, exe::r10);
            a.shl(exe::rdi, 4);
            a.alu(Alu::Add, exe::rdi, exe::r11);    // rdi = avail_base
            a.mov(exe::rsi, exe::r10);
            a.shl(exe::rsi, 4);
            a.lea(exe::rsi, M{exe::rsi, 4101, exe::r10, 2});
            a.alu(Alu::And, exe::rsi, -4096);
            a.alu(Alu::Add, exe::rsi, exe::r11);    // rsi = used_base
            // Submit head descriptor 0 into avail ring
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, vblk_avail_idx))});
            a.mov(exe::rcx, exe::r10);
            a.dec(exe::rcx);
            a.alu(Alu::And, exe::rcx, exe::rax);
            a.imm(exe::rdx, 0);
            a.store16(M{exe::rdi, 4, exe::rcx, 2}, exe::rdx);
            a.mfence();
            a.inc(exe::rax);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vblk_avail_idx))}, exe::rax);
            a.store16(M{exe::rdi, 2}, exe::rax);
            a.mfence();
            a.mov(exe::rbp, exe::rax);
            a.alu(Alu::And, exe::rbp, 0xFFFF);
            // Notify queue 0
            a.lea(exe::rdx, M{exe::r9, 16});
            a.imm(exe::rax, 0);
            raw({0x66, 0xEF});                      // out dx, ax (QUEUE_NOTIFY = 0)
            // Bounded poll on used.idx == target
            a.imm(exe::rcx, 10'000'000);
            {
                const Asm::Label poll = a.here();
                a.load16(exe::rax, M{exe::rsi, 2});
                a.alu(Alu::Cmp, exe::rax, exe::rbp);
                a.jcc(CC::E, poll_ok);
                a.pause();
                a.dec(exe::rcx);
                a.jcc(CC::NE, poll);
                a.jmp(denied);
            }
            a.bind(poll_ok);
            a.mfence();
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vblk_used_idx))}, exe::rbp);
            a.load8(exe::rax, M{exe::r8, 576});
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, denied);                  // status must be VIRTIO_BLK_S_OK (0)
            a.test(exe::r15, exe::r15);
            a.jcc(CC::NE, blk_done);
            // Read: copy 512B from bounce buffer dma_data+64 -> caller buffer r12
            a.lea(exe::rsi, M{exe::r8, 64});
            a.mov(exe::rdi, exe::r12);
            a.imm(exe::rcx, 512);
            a.rep_movsb();
            a.bind(blk_done);
            a.imm(exe::rax, 0);
            a.jmp(leave);
        }
        // v0.2.4: Bochs VBE linear framebuffer 32bpp blit + hardware VRAM readback checksum (r12=Pixels, r13=bytes, r14=w, r15=h)
        if ((cfg_.hal_ops_v024 & 2u) != 0 && granted(kOpHalFbBlit)) {
            const Asm::Label fb_ready = a.label(), found_vga = a.label(), blit_done = a.label(), rb_done = a.label();
            a.align(16);
            a.bind(hal_fb_blit);
            a.test(exe::r14, exe::r14);
            a.jcc(CC::E, denied);
            a.alu(Alu::Cmp, exe::r14, 1024);
            a.jcc(CC::A, denied);
            a.test_imm(exe::r14, 7);                // Bochs VBE XRES must be a multiple of 8
            a.jcc(CC::NE, denied);
            a.test(exe::r15, exe::r15);
            a.jcc(CC::E, denied);
            a.alu(Alu::Cmp, exe::r15, 768);
            a.jcc(CC::A, denied);
            a.mov(exe::rax, exe::r14);
            a.mul(exe::r15);                        // rax = count = w * h
            a.mov(exe::rbp, exe::rax);              // rbp = count
            a.shl(exe::rax, 2);                     // rax = need_bytes = count * 4
            a.alu(Alu::Cmp, exe::r13, exe::rax);
            a.jcc(CC::B, denied);
            a.mov(exe::r13, exe::rax);
            a.imm(exe::rdx, 0);
            a.call(room);
            a.alu(Alu::Cmp, exe::rax, -1);
            a.jcc(CC::E, denied);
            a.alu(Alu::Cmp, exe::rax, exe::r13);
            a.jcc(CC::B, denied);

            // Lazy-init Bochs VGA (vendor=0x1234, device=0x1111) BAR0 LFB & map 2x2 MiB huge pages in L_.pd_high
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, fb_phys))});
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, fb_ready);
            a.imm(exe::rsi, 0);
            {
                const Asm::Label scan = a.here();
                a.mov(exe::rax, exe::rsi);
                a.shl(exe::rax, 11);
                a.imm(exe::rcx, 0x80000000u);
                a.alu(Alu::Or, exe::rax, exe::rcx);
                a.imm(exe::rdx, 0xCF8);
                raw({0xEF});
                a.imm(exe::rdx, 0xCFC);
                raw({0xED});
                a.alu(Alu::Cmp, exe::rax, int32_t(0x11111234u));
                a.jcc(CC::E, found_vga);
                a.inc(exe::rsi);
                a.alu(Alu::Cmp, exe::rsi, 32);
                a.jcc(CC::B, scan);
                a.jmp(denied);
            }
            a.bind(found_vga);
            a.mov(exe::r8, exe::rsi);
            a.shl(exe::r8, 11);
            a.imm(exe::rax, 0x80000000u);
            a.alu(Alu::Or, exe::r8, exe::rax);
            // Enable PCI Memory Space (bit 1) at reg 0x04
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x04);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.imm(exe::rdx, 0xCFC);
            raw({0xED});
            a.alu(Alu::Or, exe::rax, 0x02);
            a.mov(exe::r9, exe::rax);
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x04);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.mov(exe::rax, exe::r9);
            a.imm(exe::rdx, 0xCFC);
            raw({0xEF});
            // Read BAR0 (reg 0x10): memory BAR inside [0xC0000000, 0xFE000000), 2 MiB aligned
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x10);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.imm(exe::rdx, 0xCFC);
            raw({0xED});
            a.test_imm(exe::rax, 1);
            a.jcc(CC::NE, denied);
            a.alu(Alu::And, exe::rax, int32_t(~0xF));
            a.imm(exe::rcx, 0xC0000000u);
            a.alu(Alu::Cmp, exe::rax, exe::rcx);
            a.jcc(CC::B, denied);
            a.imm(exe::rcx, 0xFE000000u);
            a.alu(Alu::Cmp, exe::rax, exe::rcx);
            a.jcc(CC::AE, denied);
            a.test_imm(exe::rax, 0x1FFFFF);
            a.jcc(CC::NE, denied);
            a.mov(exe::r9, exe::rax);               // r9 = fb_phys
            // Map 2 consecutive 2 MiB NX Uncached RW huge pages into L_.pd_high
            a.mov(exe::rcx, exe::r9);
            a.imm(exe::rdx, 0xC0000000u);
            a.alu(Alu::Sub, exe::rcx, exe::rdx);
            a.shr(exe::rcx, 21);
            a.imm(exe::rdi, L_.pd_high);
            a.imm(exe::rdx, (uint64_t(kPteNxHi) << 32) | kPteP | kPteRw | kPteUncached | 0x80u);
            a.mov(exe::rax, exe::r9);
            a.alu(Alu::Or, exe::rax, exe::rdx);
            a.store(M{exe::rdi, 0, exe::rcx, 8}, exe::rax);
            a.inc(exe::rcx);
            a.imm(exe::rax, 0x200000u);
            a.alu(Alu::Add, exe::rax, exe::r9);
            a.alu(Alu::Or, exe::rax, exe::rdx);
            a.store(M{exe::rdi, 0, exe::rcx, 8}, exe::rax);
            raw({0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8});  // mov rax, cr3 ; mov cr3, rax (flush TLB)
            a.store(M{exe::rbx, int32_t(offsetof(HalState, fb_phys))}, exe::r9);

            a.bind(fb_ready);
            a.load(exe::r9, M{exe::rbx, int32_t(offsetof(HalState, fb_phys))});
            const auto vbe_imm = [&](uint16_t reg, uint16_t val) {
                a.imm(exe::rdx, 0x01CE);
                a.imm(exe::rax, reg);
                raw({0x66, 0xEF});
                a.imm(exe::rdx, 0x01CF);
                a.imm(exe::rax, val);
                raw({0x66, 0xEF});
            };
            const auto vbe_reg = [&](uint16_t reg, Reg val) {
                a.imm(exe::rdx, 0x01CE);
                a.imm(exe::rax, reg);
                raw({0x66, 0xEF});
                a.imm(exe::rdx, 0x01CF);
                a.mov32(exe::rax, val);
                raw({0x66, 0xEF});
            };
            vbe_imm(4, 0x0000);                     // DISABLE
            vbe_reg(1, exe::r14);                   // XRES
            vbe_reg(2, exe::r15);                   // YRES
            vbe_imm(3, 32);                         // 32 bpp ARGB
            vbe_reg(6, exe::r14);                   // VIRT_WIDTH
            vbe_reg(7, exe::r15);                   // VIRT_HEIGHT
            vbe_imm(8, 0);                          // X_OFFSET
            vbe_imm(9, 0);                          // Y_OFFSET
            vbe_imm(4, 0x0041);                     // ENABLED | LFB_ENABLED
            // Blit rbp dwords from verified buffer r12 -> hardware LFB r9
            a.imm(exe::rsi, 0);
            {
                const Asm::Label loop = a.here();
                a.alu(Alu::Cmp, exe::rsi, exe::rbp);
                a.jcc(CC::AE, blit_done);
                a.load32(exe::rax, M{exe::r12, 0, exe::rsi, 4});
                a.store32(M{exe::r9, 0, exe::rsi, 4}, exe::rax);
                a.inc(exe::rsi);
                a.jmp(loop);
            }
            a.bind(blit_done);
            a.mfence();
            // Read back rbp dwords from hardware LFB r9 & compute deterministic checksum
            a.imm(exe::r10, 0);
            a.imm(exe::rsi, 0);
            {
                const Asm::Label loop = a.here();
                a.alu(Alu::Cmp, exe::rsi, exe::rbp);
                a.jcc(CC::AE, rb_done);
                a.load32(exe::rdx, M{exe::r9, 0, exe::rsi, 4});
                a.mov(exe::rcx, exe::r10);
                a.shl(exe::rcx, 5);
                a.alu(Alu::Add, exe::r10, exe::rcx);
                a.alu(Alu::Add, exe::r10, exe::rdx);
                a.inc(exe::r10);
                a.inc(exe::rsi);
                a.jmp(loop);
            }
            a.bind(rb_done);
            a.mov(exe::rax, exe::r10);
            a.jmp(leave);
        }
        // v0.2.6: VirtIO-net legacy PCI (0x1AF4:0x1000) split-virtqueue RX/TX DMA (10-byte legacy virtio_net_hdr)
        if ((cfg_.hal_ops_v024 & 4u) != 0 && granted(kOpHalNetTx)) {
            const Asm::Label vnet_init = a.label(), init_fail = a.label(), found_net = a.label();
            const Asm::Label tx_ready = a.label(), tx_poll_ok = a.label();
            const Asm::Label rx_ready = a.label(), rx_got = a.label(), rx_short = a.label();

            // Helper vnet_init() -> rax=0 on success, 1 on failure (preserves rbx, r12..r15)
            a.align(16);
            a.bind(vnet_init);
            a.imm(exe::rsi, 0);
            {
                const Asm::Label scan = a.here();
                a.mov(exe::rax, exe::rsi);
                a.shl(exe::rax, 11);
                a.imm(exe::rcx, 0x80000000u);
                a.alu(Alu::Or, exe::rax, exe::rcx);
                a.imm(exe::rdx, 0xCF8);
                raw({0xEF});
                a.imm(exe::rdx, 0xCFC);
                raw({0xED});
                a.alu(Alu::Cmp, exe::rax, int32_t(0x10001AF4u));  // Legacy VirtIO-net PCI 0x1AF4:0x1000
                a.jcc(CC::E, found_net);
                a.inc(exe::rsi);
                a.alu(Alu::Cmp, exe::rsi, 32);
                a.jcc(CC::B, scan);
                a.jmp(init_fail);
            }
            a.bind(found_net);
            a.mov(exe::r8, exe::rsi);
            a.shl(exe::r8, 11);
            a.imm(exe::rax, 0x80000000u);
            a.alu(Alu::Or, exe::r8, exe::rax);
            // Enable PCI I/O Space (bit 0) + Bus Master DMA (bit 2)
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x04);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.imm(exe::rdx, 0xCFC);
            raw({0xED});
            a.alu(Alu::Or, exe::rax, 0x05);
            a.mov(exe::r9, exe::rax);
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x04);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.mov(exe::rax, exe::r9);
            a.imm(exe::rdx, 0xCFC);
            raw({0xEF});
            // Read BAR0 (I/O port BAR)
            a.mov(exe::rax, exe::r8);
            a.alu(Alu::Or, exe::rax, 0x10);
            a.imm(exe::rdx, 0xCF8);
            raw({0xEF});
            a.imm(exe::rdx, 0xCFC);
            raw({0xED});
            a.test_imm(exe::rax, 1);
            a.jcc(CC::E, init_fail);
            a.alu(Alu::And, exe::rax, int32_t(~3));
            a.test(exe::rax, exe::rax);
            a.jcc(CC::E, init_fail);
            a.mov(exe::r9, exe::rax);               // r9 = vnet_iobase
            // Legacy VirtIO reset -> ACK|DRIVER -> guest_features=0 (enforces 10-byte legacy virtio_net_hdr)
            a.lea(exe::rdx, M{exe::r9, 18});
            a.imm(exe::rax, 0);
            raw({0xEE});
            a.imm(exe::rax, 3);
            raw({0xEE});
            a.lea(exe::rdx, M{exe::r9, 4});
            a.imm(exe::rax, 0);
            raw({0xEF});
            // Queue 0 (RX)
            a.lea(exe::rdx, M{exe::r9, 14});
            a.imm(exe::rax, 0);
            raw({0x66, 0xEF});
            a.lea(exe::rdx, M{exe::r9, 12});
            a.imm(exe::rax, 0);
            raw({0x66, 0xED});
            a.alu(Alu::Cmp, exe::rax, 4);
            a.jcc(CC::B, init_fail);
            a.alu(Alu::Cmp, exe::rax, 1024);
            a.jcc(CC::A, init_fail);
            a.mov(exe::r10, exe::rax);              // r10 = rx_qsz
            a.lea(exe::rdx, M{exe::r9, 8});
            a.imm(exe::rax, L_.dma_net_rx_vring >> 12);
            raw({0xEF});
            // Populate 4 RX descriptors (0..3) -> dma_net_buf + k*2048, len=2048, flags=WRITE(2)
            a.imm(exe::rdi, L_.dma_net_rx_vring);
            a.imm(exe::rcx, 0);
            {
                const Asm::Label rx_fill = a.here();
                a.mov(exe::rax, exe::rcx);
                a.shl(exe::rax, 11);                // k * 2048
                a.imm(exe::rdx, L_.dma_net_buf);
                a.alu(Alu::Add, exe::rax, exe::rdx);
                a.mov(exe::rsi, exe::rcx);
                a.shl(exe::rsi, 4);                 // k * 16
                a.alu(Alu::Add, exe::rsi, exe::rdi);
                a.store(M{exe::rsi, 0}, exe::rax);
                a.imm(exe::rax, 2048);
                a.store32(M{exe::rsi, 8}, exe::rax);
                a.imm(exe::rax, 2);                 // VRING_DESC_F_WRITE
                a.store16(M{exe::rsi, 12}, exe::rax);
                a.imm(exe::rax, 0);
                a.store16(M{exe::rsi, 14}, exe::rax);
                a.inc(exe::rcx);
                a.alu(Alu::Cmp, exe::rcx, 4);
                a.jcc(CC::B, rx_fill);
            }
            // rx_avail = dma_net_rx_vring + 16*rx_qsz; post ring[0..3]=0..3, idx=4
            a.mov(exe::rsi, exe::r10);
            a.shl(exe::rsi, 4);
            a.alu(Alu::Add, exe::rsi, exe::rdi);
            a.imm(exe::rcx, 0);
            {
                const Asm::Label av_fill = a.here();
                a.store16(M{exe::rsi, 4, exe::rcx, 2}, exe::rcx);
                a.inc(exe::rcx);
                a.alu(Alu::Cmp, exe::rcx, 4);
                a.jcc(CC::B, av_fill);
            }
            a.mfence();
            a.imm(exe::rax, 4);
            a.store16(M{exe::rsi, 2}, exe::rax);
            a.mfence();
            // Queue 1 (TX)
            a.lea(exe::rdx, M{exe::r9, 14});
            a.imm(exe::rax, 1);
            raw({0x66, 0xEF});
            a.lea(exe::rdx, M{exe::r9, 12});
            a.imm(exe::rax, 0);
            raw({0x66, 0xED});
            a.alu(Alu::Cmp, exe::rax, 4);
            a.jcc(CC::B, init_fail);
            a.alu(Alu::Cmp, exe::rax, 1024);
            a.jcc(CC::A, init_fail);
            a.mov(exe::r11, exe::rax);              // r11 = tx_qsz
            a.lea(exe::rdx, M{exe::r9, 8});
            a.imm(exe::rax, L_.dma_net_tx_vring >> 12);
            raw({0xEF});
            // DRIVER_OK (7) + notify RX queue 0 so QEMU starts delivering frames into our 4 RX descriptors
            a.lea(exe::rdx, M{exe::r9, 18});
            a.imm(exe::rax, 7);
            raw({0xEE});
            a.lea(exe::rdx, M{exe::r9, 16});
            a.imm(exe::rax, 0);
            raw({0x66, 0xEF});
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vnet_iobase))}, exe::r9);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_qsz))}, exe::r10);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vnet_tx_qsz))}, exe::r11);
            a.store_imm(M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_avail_idx))}, 4);
            a.store_imm(M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_used_idx))}, 0);
            a.store_imm(M{exe::rbx, int32_t(offsetof(HalState, vnet_tx_avail_idx))}, 0);
            a.imm(exe::rax, 0);
            a.ret();
            a.bind(init_fail);
            a.imm(exe::rax, 1);
            a.ret();

            // hal_net_tx(r12=Frame, r13=len) -> len or kHalDenied
            a.align(16);
            a.bind(hal_net_tx);
            a.alu(Alu::Cmp, exe::r13, 14);
            a.jcc(CC::B, denied);
            a.alu(Alu::Cmp, exe::r13, 1514);
            a.jcc(CC::A, denied);
            a.imm(exe::rdx, 0);
            a.call(room);
            a.alu(Alu::Cmp, exe::rax, -1);
            a.jcc(CC::E, denied);
            a.alu(Alu::Cmp, exe::rax, exe::r13);
            a.jcc(CC::B, denied);
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, vnet_iobase))});
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, tx_ready);
            a.call(vnet_init);
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, denied);
            a.bind(tx_ready);
            a.load(exe::r9, M{exe::rbx, int32_t(offsetof(HalState, vnet_iobase))});
            a.load(exe::r10, M{exe::rbx, int32_t(offsetof(HalState, vnet_tx_qsz))});
            a.imm(exe::r8, L_.dma_net_buf + 8192);
            // Zero 10-byte legacy virtio_net_hdr at tx_buf+0..9, then copy frame -> tx_buf+10
            a.imm(exe::rax, 0);
            a.store(M{exe::r8, 0}, exe::rax);
            a.store16(M{exe::r8, 8}, exe::rax);
            a.mov(exe::rsi, exe::r12);
            a.lea(exe::rdi, M{exe::r8, 10});
            a.mov(exe::rcx, exe::r13);
            a.rep_movsb();
            // Descriptor 0 in tx_vring
            a.imm(exe::r11, L_.dma_net_tx_vring);
            a.store(M{exe::r11, 0}, exe::r8);
            a.lea(exe::rax, M{exe::r13, 10});
            a.store32(M{exe::r11, 8}, exe::rax);
            a.imm(exe::rax, 0);
            a.store16(M{exe::r11, 12}, exe::rax);   // flags = 0 (device reads)
            a.store16(M{exe::r11, 14}, exe::rax);   // next = 0
            // tx_avail & tx_used
            a.mov(exe::rdi, exe::r10);
            a.shl(exe::rdi, 4);
            a.alu(Alu::Add, exe::rdi, exe::r11);    // tx_avail
            a.mov(exe::rsi, exe::r10);
            a.shl(exe::rsi, 4);
            a.lea(exe::rsi, M{exe::rsi, 4101, exe::r10, 2});
            a.alu(Alu::And, exe::rsi, -4096);
            a.alu(Alu::Add, exe::rsi, exe::r11);    // tx_used
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, vnet_tx_avail_idx))});
            a.mov(exe::rcx, exe::r10);
            a.dec(exe::rcx);
            a.alu(Alu::And, exe::rcx, exe::rax);
            a.imm(exe::rdx, 0);
            a.store16(M{exe::rdi, 4, exe::rcx, 2}, exe::rdx);
            a.mfence();
            a.inc(exe::rax);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vnet_tx_avail_idx))}, exe::rax);
            a.store16(M{exe::rdi, 2}, exe::rax);
            a.mfence();
            a.mov(exe::rbp, exe::rax);
            a.alu(Alu::And, exe::rbp, 0xFFFF);
            // Notify TX queue 1
            a.lea(exe::rdx, M{exe::r9, 16});
            a.imm(exe::rax, 1);
            raw({0x66, 0xEF});
            a.imm(exe::rcx, 10'000'000);
            {
                const Asm::Label poll = a.here();
                a.load16(exe::rax, M{exe::rsi, 2});
                a.alu(Alu::Cmp, exe::rax, exe::rbp);
                a.jcc(CC::E, tx_poll_ok);
                a.pause();
                a.dec(exe::rcx);
                a.jcc(CC::NE, poll);
                a.jmp(denied);
            }
            a.bind(tx_poll_ok);
            a.mfence();
            a.mov(exe::rax, exe::r13);
            a.jmp(leave);

            // hal_net_rx(r12=Buf, r13=cap, r14=poll_iters) -> frame_len (0 on timeout) or kHalDenied
            a.align(16);
            a.bind(hal_net_rx);
            a.alu(Alu::Cmp, exe::r13, 14);
            a.jcc(CC::B, denied);
            a.imm(exe::rdx, 1);
            a.call(room);
            a.alu(Alu::Cmp, exe::rax, -1);
            a.jcc(CC::E, denied);
            a.alu(Alu::Cmp, exe::rax, exe::r13);
            a.jcc(CC::B, denied);
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, vnet_iobase))});
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, rx_ready);
            a.call(vnet_init);
            a.test(exe::rax, exe::rax);
            a.jcc(CC::NE, denied);
            a.bind(rx_ready);
            a.load(exe::r9, M{exe::rbx, int32_t(offsetof(HalState, vnet_iobase))});
            a.load(exe::r10, M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_qsz))});
            a.imm(exe::r11, L_.dma_net_rx_vring);
            a.mov(exe::rsi, exe::r10);
            a.shl(exe::rsi, 4);
            a.lea(exe::rsi, M{exe::rsi, 4101, exe::r10, 2});
            a.alu(Alu::And, exe::rsi, -4096);
            a.alu(Alu::Add, exe::rsi, exe::r11);    // rsi = rx_used
            // Clamp poll iterations into [1, 2000000]
            a.mov(exe::rcx, exe::r14);
            a.imm(exe::rax, 1);
            a.test(exe::rcx, exe::rcx);
            a.cmov(CC::E, exe::rcx, exe::rax);
            a.imm(exe::rax, 2'000'000);
            a.alu(Alu::Cmp, exe::rcx, exe::rax);
            a.cmov(CC::A, exe::rcx, exe::rax);
            a.load(exe::rbp, M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_used_idx))});
            a.mov(exe::r8, exe::rbp);
            a.alu(Alu::And, exe::r8, 0xFFFF);
            {
                const Asm::Label poll = a.here();
                a.load16(exe::rax, M{exe::rsi, 2});
                a.alu(Alu::Cmp, exe::rax, exe::r8);
                a.jcc(CC::NE, rx_got);
                a.pause();
                a.dec(exe::rcx);
                a.jcc(CC::NE, poll);
                a.imm(exe::rax, 0);                 // timeout: no packet yet
                a.jmp(leave);
            }
            a.bind(rx_got);
            a.mfence();
            a.mov(exe::rcx, exe::r10);
            a.dec(exe::rcx);
            a.alu(Alu::And, exe::rcx, exe::rbp);    // used ring slot
            a.load32(exe::r14, M{exe::rsi, 4, exe::rcx, 8});  // r14 = desc_id (0..3)
            a.load32(exe::r15, M{exe::rsi, 8, exe::rcx, 8});  // r15 = total_len (10B hdr + frame)
            a.inc(exe::rbp);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_used_idx))}, exe::rbp);
            a.alu(Alu::Cmp, exe::r14, 4);
            a.jcc(CC::AE, denied);
            a.alu(Alu::Cmp, exe::r15, 10);
            const Asm::Label rx_repost = a.label();
            a.jcc(CC::BE, rx_short);
            a.alu(Alu::Sub, exe::r15, 10);
            a.alu(Alu::Cmp, exe::r15, exe::r13);
            a.cmov(CC::A, exe::r15, exe::r13);      // r15 = copy_len = min(frame_len, cap)
            a.mov(exe::rsi, exe::r14);
            a.shl(exe::rsi, 11);                    // desc_id * 2048
            a.imm(exe::rax, L_.dma_net_buf + 10);
            a.alu(Alu::Add, exe::rsi, exe::rax);
            a.mov(exe::rdi, exe::r12);
            a.mov(exe::rcx, exe::r15);
            a.rep_movsb();
            a.jmp(rx_repost);
            a.bind(rx_short);
            a.imm(exe::r15, 0);
            a.bind(rx_repost);
            // Re-post desc_id (r14) to rx_avail & notify queue 0
            a.mov(exe::rdi, exe::r10);
            a.shl(exe::rdi, 4);
            a.alu(Alu::Add, exe::rdi, exe::r11);    // rx_avail
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_avail_idx))});
            a.mov(exe::rcx, exe::r10);
            a.dec(exe::rcx);
            a.alu(Alu::And, exe::rcx, exe::rax);
            a.store16(M{exe::rdi, 4, exe::rcx, 2}, exe::r14);
            a.mfence();
            a.inc(exe::rax);
            a.store(M{exe::rbx, int32_t(offsetof(HalState, vnet_rx_avail_idx))}, exe::rax);
            a.store16(M{exe::rdi, 2}, exe::rax);
            a.mfence();
            a.lea(exe::rdx, M{exe::r9, 16});
            a.imm(exe::rax, 0);
            raw({0x66, 0xEF});                      // notify RX queue 0
            a.mov(exe::rax, exe::r15);
            a.jmp(leave);
        }
        if ((cfg_.hal_ops_v024 & 8u) != 0 && granted(kOpHalInputPoll)) {
            // v0.3.9: non-blocking PS/2 i8042 (0x64/0x60) + COM1 RX (0x3FD/0x3F8) hardware input poll
            // returns 0 (idle) | (1 << 8) | ps2_scancode | (2 << 8) | com1_byte
            const Asm::Label chk_com1 = a.label(), no_inp = a.label();
            a.align(16);
            a.bind(hal_input_poll);
            a.imm(exe::rdx, 0x64);
            a.imm(exe::rax, 0);
            raw({0xEC});                            // in al, dx (i8042 status)
            a.imm(exe::rcx, 1);
            a.test(exe::rax, exe::rcx);
            a.jcc(CC::E, chk_com1);
            a.imm(exe::rdx, 0x60);
            a.imm(exe::rax, 0);
            raw({0xEC});                            // in al, dx (i8042 scancode)
            a.alu(Alu::Or, exe::rax, 0x100);
            a.jmp(leave);
            a.bind(chk_com1);
            a.imm(exe::rdx, 0x3FD);
            a.imm(exe::rax, 0);
            raw({0xEC});                            // in al, dx (COM1 LSR)
            a.imm(exe::rcx, 1);
            a.test(exe::rax, exe::rcx);
            a.jcc(CC::E, no_inp);
            a.imm(exe::rdx, 0x3F8);
            a.imm(exe::rax, 0);
            raw({0xEC});                            // in al, dx (COM1 RBR)
            a.alu(Alu::Or, exe::rax, 0x200);
            a.jmp(leave);
            a.bind(no_inp);
            a.imm(exe::rax, 0);
            a.jmp(leave);
        }

        // room(r12 = pointer, edx = the HAL writes) -> rax: the bytes from the pointer to the end of its buffer, UINT64_MAX if it
        // points into none: the region arguments, the immutable @const pool (reads), the verified stack of a unit with local.buf.
        a.align(16);
        a.bind(room);
        {
            const Asm::Label next = a.label(), regions_done = a.label(), none = a.label(), stack = a.label(), fits = a.label();
            a.imm(exe::rcx, 0);
            const Asm::Label loop = a.here();
            a.alu(Alu::Cmp, exe::rcx, M{exe::rbx, int32_t(offsetof(HalState, region_count))});
            a.jcc(CC::AE, regions_done);
            a.lea(exe::r9, M{exe::rcx, 0, exe::rcx, 2});
            a.lea(exe::r9, M{exe::rbx, int32_t(offsetof(HalState, shadow)), exe::r9, 8});
            a.mov(exe::r8, exe::r12);
            a.alu(Alu::Sub, exe::r8, M{exe::r9, 0});
            a.load(exe::rax, M{exe::r9, 8});
            a.alu(Alu::Cmp, exe::r8, exe::rax);
            a.jcc(CC::A, next);
            a.test32(exe::rdx, exe::rdx);
            const Asm::Label found = a.label();
            a.jcc(CC::E, found);
            a.load(exe::r10, M{exe::r9, 16});
            a.test(exe::r10, exe::r10);
            a.jcc(CC::E, none);
            a.bind(found);
            a.alu(Alu::Sub, exe::rax, exe::r8);
            a.ret();
            a.bind(next);
            a.inc(exe::rcx);
            a.jmp(loop);
            a.bind(regions_done);
            if (cfg_.has_const_pool) {
                a.test32(exe::rdx, exe::rdx);
                a.jcc(CC::NE, stack);
                a.mov(exe::r8, exe::r12);
                a.alu(Alu::Sub, exe::r8, int32_t(ro_va_ + cfg_.ro_const_pool));
                a.imm(exe::rax, cfg_.const_pool_bytes);
                a.alu(Alu::Cmp, exe::r8, exe::rax);
                a.jcc(CC::A, stack);
                a.alu(Alu::Sub, exe::rax, exe::r8);
                a.ret();
            }
            // [max(rsp of the function that called the gate, stack_min), stack_hi): above this return address, the saved
            // registers, the dispatcher's return address, the gate's 40 bytes and the gate's return address
            a.bind(stack);
            a.lea(exe::rax, M{exe::rsp, 8 + kSavedBytes + 8 + int32_t(kCapGateFrameBytes) + 8});
            a.alu(Alu::Cmp, exe::r12, exe::rax);
            a.jcc(CC::B, none);
            a.alu(Alu::Cmp, exe::r12, M{exe::rbx, int32_t(offsetof(HalState, stack_min))});
            a.jcc(CC::B, none);
            a.load(exe::rax, M{exe::rbx, int32_t(offsetof(HalState, stack_hi))});
            a.alu(Alu::Sub, exe::rax, exe::r12);
            a.jcc(CC::AE, fits);
            a.bind(none);
            a.imm(exe::rax, UINT64_MAX);
            a.bind(fits);
            a.ret();
        }
    }
};

}  // namespace kernel

namespace detail {

// @cap.grant and the operations of a unit that becomes a kernel: the freestanding HAL and nothing hosted.
inline std::expected<void, std::string> check_kernel_unit(const EmitInput& in) {
    const uint32_t hosted = in.contract.granted_caps & kHostedCapsMask & ~uint32_t(kCapWatchdog);
    if (hosted != 0) {
        return err("aot.hosted_caps", "'{}' is @cap.grant({}): --format elf-kernel has no operating system behind {} (only serial, irq, mmio and "
                   "watchdog are freestanding)", in.unit_name, cap_mask_text(in.contract.granted_caps), cap_mask_text(hosted));
    }
    if (in.exe_policy.any()) return err("aot.exe_policy", "--format elf-kernel has no host policy to restrict");
    if (in.ir == nullptr) return {};  // make_plan() reports it
    std::string bad;
    const auto walk = [&](auto&& self, const std::vector<Stmt>& body) -> void {
        for (const Stmt& s : body) {
            for (const tcb_detail::CapOpUse& u : tcb_detail::find_cap_ops(s.head)) {
                const CapOpInfo* o = cap_op_info(std::string_view(u.name));
                if (o != nullptr && !cap_op_is_hal(o->id) && bad.empty()) bad = u.name;  // cap.last_error: any I/O grant admits it
            }
            self(self, s.body);
        }
    };
    for (const Directive& d : in.ir->directives) walk(walk, d.body);
    if (!bad.empty()) return err("aot.hosted_caps", "'{}' uses cap.{}: the freestanding HAL serves cap.hal_* only", in.unit_name, bad);
    return {};
}

inline std::expected<EmitResult, std::string> write_elf_kernel(const EmitInput& in, ExePlan X) {
    using namespace kernel;
    const Plan& P = X.plan;
    exe::ExeConfig& cfg = X.cfg;
    if (in.max_stack_bytes > kStackBytes - kStackReserve) {
        return err("aot.kernel_stack", "'{}' needs {} B of stack, a kernel image provides {} B", in.unit_name, in.max_stack_bytes, kStackBytes - kStackReserve);
    }
    const RoLayout RL = ro_layout(in);
    const std::vector<uint8_t> note = elf_note(cert_record(in, Format::ElfKernel));

    // [R] ehdr phdrs | .multiboot2 | .note.pvh .note.jot.cert | .rodata
    constexpr uint16_t kPhnum = 5;
    constexpr size_t kMb2Bytes = 40, kPvhBytes = 20;
    const size_t mb2_off = align_up(64 + 56 * size_t(kPhnum), 8);
    const size_t pvh_off = align_up(mb2_off + kMb2Bytes, 4);
    const size_t note_off = pvh_off + kPvhBytes;
    const size_t ro_off = align_up(note_off + note.size(), 64);
    const uint32_t ro_va = uint32_t(kLoadBase + ro_off);

    cfg.ro_rodata = uint32_t(RL.rodata);
    cfg.ro_zero = uint32_t(RL.zero);
    cfg.has_const_pool = RL.pool_size != 0;
    cfg.ro_const_pool = uint32_t(RL.pool);
    cfg.const_pool_bytes = RL.pool_size == 0 ? 0u : uint32_t(RL.pool_size - kConstPoolSentinel);
    uint64_t allowed = 0;
    for (uint32_t op = kCapOpHalMin; op <= kCapOpHalLast; ++op) {
        if ((required_cap_bit(op) & cfg.granted_caps) != 0) allowed |= uint64_t(1) << op;
    }

    // Addresses depend on the sizes of .rodata and .text, neither of which depends on an address value past the first round.
    Bytes ro;
    BootRo B;
    Layout L;
    KernelText T;
    size_t text_size = 0;
    uint32_t ro_end = ro_va;
    bool stable = false;
    for (int round = 0; round < 6 && !stable; ++round) {
        L = kernel::lay_out(ro_end, text_size, cfg);
        if (!L.ok) {
            return err("aot.kernel_too_large", "'{}' does not fit an image that ends below {} MiB", in.unit_name, kMaxImageEnd >> 20);
        }
        ro = Bytes{ro_bytes(in, RL)};
        ro.align(8);
        cfg.ro_const = uint32_t(ro.size());
        B.exe_const = ro_va + cfg.ro_const;
        for (const uint64_t v : {allowed, uint64_t(cfg.granted_caps), uint64_t(UINT64_MAX), uint64_t(UINT64_MAX)}) ro.u64(v);  // ExeConst (no quota)
        put_boot_ro(ro, ro_va, L, B);
        T = Builder(L, B, cfg, ro_va).build(in.code, in.cap_slot_offset);
        if (!T.ok) return err("aot.internal", "unresolved label in the kernel boot code");
        const uint32_t new_end = uint32_t(ro_va + ro.size());
        stable = new_end == ro_end && T.bytes.size() == text_size;
        ro_end = new_end;
        text_size = T.bytes.size();
    }
    if (!stable) return err("aot.internal", "the kernel layout did not converge");
    static_assert(sizeof(exe::ExeConst) == 32 && offsetof(exe::ExeConst, allowed_ops) == 0);

    const auto off_of = [](uint64_t va) { return size_t(va - kLoadBase); };  // of the two segments with file bytes
    const uint32_t entry = L.boot + T.boot32;
    Bytes f;
    f.zeros(64);
    const auto phdr = [&](uint32_t type, uint32_t flags, uint64_t off, uint64_t va, uint64_t filesz, uint64_t memsz, uint64_t align) {
        f.u32(type);
        f.u32(flags);
        f.u64(off);
        f.u64(va);
        f.u64(va);
        f.u64(filesz);
        f.u64(memsz);
        f.u64(align);
    };
    phdr(1 /*PT_LOAD*/, 4 /*R*/, 0, kLoadBase, ro_end - kLoadBase, ro_end - kLoadBase, kPage);
    phdr(1, 5 /*R|X*/, off_of(L.boot), L.boot, T.bytes.size(), T.bytes.size(), kPage);
    phdr(1, 6 /*R|W*/, 0, L.bss, 0, L.end - L.bss, kPage);
    phdr(4 /*PT_NOTE*/, 4, pvh_off, kLoadBase + pvh_off, kPvhBytes + note.size(), kPvhBytes + note.size(), 4);
    phdr(0x6474E551 /*PT_GNU_STACK*/, 6, 0, 0, 0, 0, 16);
    f.pad_to(mb2_off);
    f.u32(kMb2Magic);
    f.u32(0);  // i386 protected mode
    f.u32(kMb2Bytes);
    f.u32(0u - (kMb2Magic + uint32_t(kMb2Bytes)));
    f.u16(3);  // entry address tag
    f.u16(0);
    f.u32(12);
    f.u32(entry);
    f.u32(0);
    f.u16(0);  // end tag
    f.u16(0);
    f.u32(8);
    f.pad_to(pvh_off);
    f.u32(4);
    f.u32(4);
    f.u32(kNotePhys32Entry);
    f.str(std::string_view("Xen\0", 4));
    f.u32(entry);
    f.raw(note);
    f.pad_to(ro_off);
    f.raw(ro.v);
    f.pad_to(off_of(L.boot));
    f.raw(T.bytes);

    // symbols and section headers, for readelf / objdump / gdb only
    enum : uint16_t { sNull, sMb2, sPvh, sNote, sRo, sBoot, sText, sBss, sSymtab, sStrtab, sShstr, kNsec };
    StrTab strtab(1), shstr(1);
    std::vector<ElfSym> syms(1);
    const auto sym = [&](std::string_view name, uint8_t type, uint16_t sec, uint64_t va, uint64_t size) {
        syms.push_back({strtab.add(name), st_info(kStbLocal, type), sec, va, size});
    };
    sym(P.rodata_sym, kSttObject, sRo, ro_va + RL.rodata, sizeof(abi::JotRodata));
    sym(P.zero_sym, kSttObject, sRo, ro_va + RL.zero, 8);
    sym(P.cert_sym, kSttObject, sRo, ro_va + RL.cert, 32);
    sym(P.root_sym, kSttObject, sRo, ro_va + RL.root, 32);
    if (RL.pool_size != 0) sym(P.pool_sym, kSttObject, sRo, ro_va + RL.pool, RL.pool_size);
    sym("__jot_exe_const", kSttObject, sRo, B.exe_const, sizeof(exe::ExeConst));
    sym("_boot64", kSttFunc, sBoot, L.boot + T.boot64, T.stubs - T.boot64);
    sym("__jot_isr_stubs", kSttFunc, sBoot, L.boot + T.stubs, T.irq0 - T.stubs);
    sym("__jot_irq0_isr", kSttFunc, sBoot, L.boot + T.irq0, T.fault - T.irq0);
    sym("__jot_fault", kSttFunc, sBoot, L.boot + T.fault, T.halt - T.fault);
    sym("__jot_hal_halt", kSttFunc, sBoot, L.boot + T.halt, T.dispatch - T.halt);
    sym("__jot_hal_dispatch", kSttFunc, sBoot, L.boot + T.dispatch, T.dispatch_size);
    sym(P.body_sym, kSttFunc, sText, L.boot + T.body, in.code.size());
    if (cfg.uses_cap_gate) sym(kCapGateSpanName, kSttFunc, sText, L.boot + T.body + in.code.size() - kCapGateBytes, kCapGateBytes);
    sym("__jot_page_tables", kSttObject, sBss, L.pml4, L.gdt - L.pml4);
    sym("__jot_gdt", kSttObject, sBss, L.gdt, 40);
    sym("__jot_idt", kSttObject, sBss, L.idt, kPage);
    sym("__jot_kernel_ctx", kSttObject, sBss, L.ctx, sizeof(abi::KernelCtx));
    sym("__jot_hal_state", kSttObject, sBss, L.state, sizeof(HalState));
    sym("__jot_kernel_stack", kSttObject, sBss, L.stack, kStackBytes);
    for (const Region& r : L.regions) sym("__jot_region_" + P.params[r.arg].name, kSttObject, sBss, r.at, r.bytes);
    const uint32_t first_global = uint32_t(syms.size());
    syms.push_back({strtab.add("_boot32"), st_info(kStbGlobal, kSttFunc), sBoot, entry, T.boot64 - T.boot32});

    std::vector<ElfShdr> sh(kNsec);
    const auto set = [&](uint16_t i, std::string_view nm, uint32_t type, uint64_t flags, uint64_t va, uint64_t off, uint64_t size,
                         uint64_t align, uint64_t ent, uint32_t link, uint32_t info) {
        sh[i] = ElfShdr{shstr.add(nm), type, flags, va, off, size, link, info, align, ent};
    };
    set(sMb2, ".multiboot2", kShtProgbits, kShfAlloc, kLoadBase + mb2_off, mb2_off, kMb2Bytes, 8, 0, 0, 0);
    set(sPvh, ".note.pvh", kShtNote, kShfAlloc, kLoadBase + pvh_off, pvh_off, kPvhBytes, 4, 0, 0, 0);
    set(sNote, ".note.jot.cert", kShtNote, kShfAlloc, kLoadBase + note_off, note_off, note.size(), 4, 0, 0, 0);
    set(sRo, ".rodata", kShtProgbits, kShfAlloc, ro_va, ro_off, ro.size(), 64, 0, 0, 0);
    set(sBoot, ".boot", kShtProgbits, kShfAlloc | kShfExec, L.boot, off_of(L.boot), T.body, 64, 0, 0, 0);
    set(sText, ".text", kShtProgbits, kShfAlloc | kShfExec, L.boot + T.body, off_of(L.boot) + T.body, in.code.size(), 64, 0, 0, 0);
    set(sBss, ".bss", 8 /*SHT_NOBITS*/, kShfAlloc | kShfWrite, L.bss, f.size(), L.end - L.bss, kPage, 0, 0, 0);
    f.align(8);
    set(sSymtab, ".symtab", kShtSymtab, 0, 0, f.size(), 24 * syms.size(), 8, 24, sStrtab, first_global);
    for (const ElfSym& y : syms) elf_sym(f, y);
    set(sStrtab, ".strtab", kShtStrtab, 0, 0, f.size(), strtab.data.size(), 1, 0, 0, 0);
    f.str(strtab.data);
    const uint32_t shstr_name = shstr.add(".shstrtab");
    sh[sShstr] = ElfShdr{shstr_name, kShtStrtab, 0, 0, f.size(), shstr.data.size(), 0, 0, 1, 0};
    f.str(shstr.data);
    f.align(8);
    const size_t shoff = f.size();
    for (const ElfShdr& s : sh) elf_shdr(f, s);
    Bytes h;
    elf_ehdr(h, 2 /*ET_EXEC*/, kEmX86_64, 64, kPhnum, shoff, kNsec, sShstr, entry);
    std::copy(h.v.begin(), h.v.end(), f.v.begin());

    EmitResult R;
    R.bytes = std::move(f.v);
    R.symbol_name = P.sym;
    R.text_bytes = T.bytes.size();
    R.rodata_bytes = ro.size();
    R.cert_bytes = note.size();
    return R;
}

}  // namespace detail
}  // namespace jot::aot
