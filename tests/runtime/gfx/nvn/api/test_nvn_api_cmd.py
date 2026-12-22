"""The command-buffer recording of runtime/gfx/nvn/api/nvn_api_cmd.c, cut from the real source with the guest CPU's
arguments, the recording copies' index and the recording buffer's allocator scripted:

- #961: a recording made without control memory keys its copy where it began in the command memory, and adding that
  command memory again releases it; before, its copy had no key and stayed live (1-2 MiB a frame on 1.8.0). With
  control memory the key is the control memory, and a pool without storage keys nothing.
- the game's memory callback is asked for only where the hardware would: a recording that starts without command
  memory, or ends without control memory.
- the command memory the game sees used is what the hardware would take (BEGIN and END count nothing), bounded by
  what it gave.
- push constants: compute ones go to stage 5 whatever stage the game passes (photo mode pushes them with stage 0),
  graphics ones keep the stage's low 3 bits, and offset and size are clamped to the 256 bytes of bank c24.
- #749: a recording buffer the system cannot give ends with a message that says the system is out of memory.
- cmd_rec_raw: inline bump-pointer allocation, trailing 8-byte alignment pad zeroing, and slow-path buffer growth.
- def_offs side-list: recorded for submit-time ops, propagated and shifted through CallCommands inlining, and used by
  resolve_deferred for both empty and non-empty lists (skipping full-buffer scans when no diagnostic is active).

Usage: uv run pytest tests/runtime/gfx/nvn/api/test_nvn_api_cmd.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/nvn/api/nvn_api_cmd.c"
INTERNAL_H = ROOT / "runtime/gfx/nvn/api/nvn_cmd_internal.h"
OBJ_H = ROOT / "runtime/gfx/nvn/api/nvn_obj.h"

HARNESS = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t x[8]; } Cpu;
static uint64_t arg_x(const Cpu *c, int i) { return c->x[i]; }
static void *arg_p(const Cpu *c, int i) { return (void *)(uintptr_t)c->x[i]; }
static void ret_x(Cpu *c, uint64_t v) { c->x[0] = v; }
typedef void *PFNNVNCOMMANDBUFFERMEMORYCALLBACKPROC;
typedef struct NVNdevice NVNdevice;
typedef struct { void *mem; } pool_t;
typedef struct { uint32_t magic; volatile uint32_t *val; } ev_t;
enum { NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_COMMAND_MEMORY, NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_CONTROL_MEMORY };
enum { NVN_COUNTER_TYPE_TIMESTAMP = 0, NVN_COUNTER_TYPE_SAMPLES_PASSED = 1 };
enum { RT_TRACE_GFX = 1 };
#define RT_TICK_NS 52
static uint32_t rt_trace;
#define FITS(T, H)
#define NVN_API(n) __attribute__((unused)) static void n(Cpu *c)
#define NVN_LOG(...) ((void)0)

#include "obj_ops.inc"
#include "obj_push.inc"
#include "obj_bind.inc"
#include "obj_cmd.inc"
typedef struct { volatile uint32_t *val; uint32_t mode, value; } p_signal_event;
typedef p_signal_event p_wait_event;
typedef struct { uint64_t type, addr; } p_report_counter;
typedef struct { uint64_t type; } p_reset_counter;
typedef struct { uint64_t src, dst, size; } p_copy_b2b;
typedef struct { uint64_t dst, size; uint8_t data[]; } p_update_ub;
typedef struct { int32_t prim, itype; uint64_t ibuf, ind, count; int32_t max, stride; uint32_t snap[5]; int32_t snapped; } p_draw_idx_ind;
typedef struct { int32_t bits, pad; } p_barrier;
typedef struct { uint64_t addr, size; uint32_t value, pad; } p_clear_buf;
typedef struct { int32_t stage, index; uint64_t addr, size; } p_bind_buf;
typedef struct { int x, y, z, width, height, depth; } NVNcopyRegion;
typedef struct { uint64_t src; const void *tex; uint8_t view[16]; uint8_t has_view; NVNcopyRegion r; int32_t flags; } p_copy_b2t;
typedef struct { uint64_t addr, size; int kind; } NvnEarlyDst;
#define NVN_EARLY_MAX 64
#define NVN_SUB_EVOPS 64

static cmd_t *cmd_of(const Cpu *c) { return arg_p(c, 0); }
static const op_hdr *nvn_op_next(const op_hdr *h) { return (const op_hdr *)(const void *)((const uint8_t *)h + h->size); }
static int nvn_gpu_only(uint64_t a) { (void)a; return 0; }
static uint64_t rt_ticks(void) { return 12345; }
static void nvn_guest_written(uint64_t addr, uint64_t size) { (void)addr, (void)size; }
static const char *cfg_get(const char *k) { (void)k; return NULL; }
static int rt_knob(const char *k, const char *def) { (void)k; return atoi(def); }

// the runtime around it: a log, the fatal error, the census hooks
static void rt_log(const char *f, ...) { (void)f; }
static void rt_fatal(const char *f, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, f);
    printf("fatal: ");
    vprintf(f, ap);
    printf("\n");
    __builtin_va_end(ap);
    exit(3);
}
static int seqwatch_probe(void) { return 0; }
static uint64_t plat_now_ns(void) { return 0; }
static int fake_rc_on, fake_subw_on, fake_rs_on;
static int nvn_rf_flag;
static int subw_ops_seen;
static int nvn_rc_on(void) { return fake_rc_on; }
static inline int nvn_rc_fast_on(void) { return fake_rc_on; }
static inline int nvn_rf_fast_on(void) { return nvn_rf_flag; }
static void nvn_rc_begin(const void *cmd) { (void)cmd; }
static void nvn_rc_inline(const void *cmd, uint64_t handle) { (void)cmd, (void)handle; }
static void nvn_rc_end(const void *cmd, const uint8_t *copy) { (void)cmd, (void)copy; }
static void nvn_rf_call(uint64_t handle) { (void)handle; }
static int nvn_subw_on(void) { return fake_subw_on; }
static void nvn_subw_op(uint32_t op, const uint8_t *p) { (void)op, (void)p; subw_ops_seen++; }
static int nvn_rs_on(void) { return fake_rs_on; }
static void nvn_rs_op(const uint8_t *p) { (void)p; }
static uint64_t nvn_submit_count(void) { return 1; }

// Scripted copy table so CallCommands / resolve_deferred can inspect real flattened copies + def_offs.
typedef struct {
    uint64_t bytes;
    uint32_t *def_offs;
    uint32_t def_n, def_valid;
} FakeCopyPrefix;
static int no_memory;
static uint8_t *cmd_seg_resize(uint8_t *seg, size_t used, size_t cap, size_t *got) {
    (void)used;
    if (no_memory) return NULL;
    *got = cap;
    return realloc(seg, cap);
}
static int cmd_copy_takes(size_t n) { (void)n; return 0; }
static uint8_t *cmd_copy_take(uint8_t *seg, size_t n) { (void)seg, (void)n; return NULL; }
static uint8_t *cmd_copy_flatten(const uint8_t *p, size_t n) {
    FakeCopyPrefix *pf = calloc(1, sizeof *pf + n);
    pf->bytes = n;
    memcpy(pf + 1, p, n);
    return (uint8_t *)(pf + 1);
}
static void cmd_copy_set_def_offs(uint8_t *copy, const uint32_t *offs, uint32_t n) {
    FakeCopyPrefix *pf = (FakeCopyPrefix *)(void *)copy - 1;
    free(pf->def_offs);
    pf->def_offs = NULL;
    pf->def_n = 0;
    if (n) {
        pf->def_offs = malloc((size_t)n * sizeof *pf->def_offs);
        memcpy(pf->def_offs, offs, (size_t)n * sizeof *pf->def_offs);
        pf->def_n = n;
    }
    pf->def_valid = 1;
}
static int cmd_copy_def_list(uint64_t handle, const uint32_t **offs, uint32_t *n) {
    const FakeCopyPrefix *pf = (const FakeCopyPrefix *)(uintptr_t)handle - 1;
    if (!pf->def_valid) return 0;
    *offs = pf->def_offs;
    *n = pf->def_n;
    return 1;
}
static uint64_t cmd_copy_touch(uint64_t handle, uint64_t now, const char *what) {
    (void)now, (void)what;
    return ((const FakeCopyPrefix *)(uintptr_t)handle - 1)->bytes;
}
static uint64_t cmd_copy_touch_info(uint64_t handle, uint64_t now, const char *what, const uint32_t **def_offs,
                                    uint32_t *def_n, int *def_valid) {
    (void)now, (void)what;
    const FakeCopyPrefix *pf = (const FakeCopyPrefix *)(uintptr_t)handle - 1;
    *def_offs = pf->def_offs;
    *def_n = pf->def_n;
    *def_valid = (int)pf->def_valid;
    return pf->bytes;
}
static void cmd_copy_touch_batch(const uint64_t *handles, int n, uint64_t now, const char *what, uint64_t *bytes_out) {
    for (int i = 0; i < n; i++) {
        uint64_t b = cmd_copy_touch(handles[i], now, what);
        if (bytes_out) bytes_out[i] = b;
    }
}
static uintptr_t base;   // addresses printed relative to it
static int quiet_copies;
static void cmd_copy_add(int by_command, uintptr_t lo, uintptr_t hi, uint8_t *copy) {
    (void)copy;
    if (quiet_copies) return;
    if (hi <= lo) printf("add none\n");
    else printf("add %s %#lx %#lx\n", by_command ? "cmd" : "ctl", (unsigned long)(lo - base), (unsigned long)(hi - base));
}
static void cmd_copies_release(int by_command, uintptr_t lo, uintptr_t hi) {
    if (quiet_copies) return;
    printf("release %s %#lx %#lx\n", by_command ? "cmd" : "ctl", (unsigned long)(lo - base), (unsigned long)(hi - base));
}
static void memory_event(Cpu *c, cmd_t *o, int event, uint64_t min) {
    (void)c, (void)o;
    if (quiet_copies) return;
    printf("callback %s %llu\n", event == NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_COMMAND_MEMORY ? "command" : "control",
           (unsigned long long)min);
}

#include "internal.inc"
#include "reserve.inc"
#include "rec.inc"
#include "memory.inc"
#include "inline.inc"
#include "push.inc"
#include "submit.inc"

static cmd_t cmd;
static Cpu cpu(uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4) {
    Cpu c = {{(uintptr_t)&cmd, a1, a2, a3, a4}};
    return c;
}
static uint8_t storage[0x10000];
static pool_t pool = {storage}, bare = {NULL};

static void add_command(const pool_t *p, uint64_t off, uint64_t size) {
    Cpu c = cpu((uintptr_t)p, off, size, 0);
    nvnCommandBufferAddCommandMemory(&c);
}
static void add_control(uint64_t off, uint64_t size) {
    Cpu c = cpu((uintptr_t)storage + off, size, 0, 0);
    nvnCommandBufferAddControlMemory(&c);
}
static uint64_t record(int pushes) {   // one recording of n 16-byte graphics pushes
    Cpu c = cpu(0, 0, 0, 0);
    nvnCommandBufferBeginRecording(&c);
    uint8_t data[16] = {0};
    for (int i = 0; i < pushes; i++) {
        Cpu p = cpu(0, 0, 16, (uintptr_t)data);
        nvnCommandBufferPushGraphicsConstants(&p);
    }
    c = cpu(0, 0, 0, 0);
    nvnCommandBufferEndRecording(&c);
    return c.x[0];
}
static uint64_t used(void) {
    Cpu c = cpu(0, 0, 0, 0);
    nvnCommandBufferGetCommandMemoryUsed(&c);
    return c.x[0];
}
static void push(int compute, uint64_t stage, uint64_t off, uint64_t size) {
    static uint8_t data[512];
    for (int i = 0; i < 512; i++) data[i] = (uint8_t)i;
    uint8_t *at = cmd.cur;
    Cpu c = cpu(stage, off, size, (uintptr_t)data);
    if (compute) nvnCommandBufferPushComputeConstants(&c);
    else nvnCommandBufferPushGraphicsConstants(&c);
    if (cmd.cur == at) { printf("none\n"); return; }
    const op_hdr *h = (const op_hdr *)(const void *)at;
    const p_push_const *r = (const p_push_const *)(const void *)(h + 1);
    printf("op %d stage %d offset %d size %d first %d\n", h->op == OP_PUSH_CONST, r->stage, r->offset, r->size,
           r->size ? r->data[0] : -1);
}

static void test_rec_raw_case(void) {
    quiet_copies = 1;
    add_command(&pool, 0, 0x10000);
    add_control(0x4000, 0x400);
    Cpu c = cpu(0, 0, 0, 0);
    nvnCommandBufferBeginRecording(&c);
    // Fill remaining buffer with 0xAA so we can verify cmd_rec_raw zeroes only the trailing alignment pad, not payload.
    memset(cmd.cur, 0xaa, (size_t)(cmd.end - cmd.cur));
    uint8_t *p = cmd_rec_raw(&cmd, OP_BARRIER, 11);   // 8 + 11 = 19 -> aligned to 24 (5 bytes trailing pad)
    int payload_untouched = (p[0] == 0xaa && p[10] == 0xaa);
    int pad_zeroed = (p[11] == 0 && p[12] == 0 && p[13] == 0 && p[14] == 0 && p[15] == 0);
    op_hdr h;
    memcpy(&h, p - 8, sizeof h);
    // Force slow-path growth beyond 64 KiB
    uint8_t *big = cmd_rec_raw(&cmd, OP_UPDATE_UB, 70000);
    int grew = (big != NULL && (size_t)(cmd.end - cmd.seg) >= 70000 + CMD_OP_RESERVE);
    printf("raw op %u sz %u untouched %d pad0 %d grew %d\n", h.op, h.size, payload_untouched, pad_zeroed, grew);
}

static void test_def_offs_and_resolve_case(void) {
    quiet_copies = 1;
    add_command(&pool, 0, 0x10000);
    add_control(0x4000, 0x1000);

    // 1. Empty deferred list: recording with only non-deferred ops -> def_valid=1, def_n=0, resolve_deferred O(1).
    uint64_t h_empty = record(3);
    const uint32_t *offs = NULL;
    uint32_t n = 99;
    int v_empty = cmd_copy_def_list(h_empty, &offs, &n);
    // Corrupt an interior op header: fast path with def_n==0 must NOT even scan it!
    ((op_hdr *)(uintptr_t)(h_empty + 8))->op = OP_COUNT_;
    int nd_empty = resolve_deferred((const uint8_t *)(uintptr_t)h_empty, 0);
    printf("empty valid %d n %u nd %d\n", v_empty, n, nd_empty);

    // 2. Child recording with a deferred bind, a counter report, a signal event, and an indirect draw snap.
    static uint64_t handles_src[2] = {0x1111, 0x2222};
    static uint32_t ind_args[5] = {10, 2, 3, 4, 5};
    static volatile uint32_t ev_mem = 0;
    static uint64_t cnt_mem[2] = {99, 99};
    ev_t ev = {0, &ev_mem};

    Cpu c = cpu(0, 0, 0, 0);
    nvnCommandBufferBeginRecording(&c);
    // Add a non-deferred push first so offsets are > 8
    uint8_t pdata[16] = {0};
    Cpu pc = cpu(0, 0, 16, (uintptr_t)pdata);
    nvnCommandBufferPushGraphicsConstants(&pc);

    p_bind_handles *bh = RECN_RAW(&cmd, OP_BIND_TEX, p_bind_handles, h, 2);
    bh->stage = 4; bh->first = 0; bh->n = 2; bh->pad_ = 0;
    bh->src = (uint64_t)(uintptr_t)handles_src;
    bh->h[0] = 0xaaaa; bh->h[1] = 0xbbbb;
    cmd_def_note(&cmd, bh);

    p_draw_idx_ind *di = REC(&cmd, OP_DRAW_IDX_IND, p_draw_idx_ind);
    di->prim = 4; di->itype = 1; di->ind = (uint64_t)(uintptr_t)ind_args;
    cmd_def_note(&cmd, di);

    Cpu sc = cpu((uintptr_t)&ev, 0, 0, 0);
    sc.x[5] = 7;
    nvnCommandBufferSignalEvent(&sc);

    Cpu rc_cpu = cpu(NVN_COUNTER_TYPE_TIMESTAMP, (uintptr_t)cnt_mem, 0, 0);
    nvnCommandBufferReportCounter(&rc_cpu);

    c = cpu(0, 0, 0, 0);
    nvnCommandBufferEndRecording(&c);
    uint64_t h_child = c.x[0];
    int v_child = cmd_copy_def_list(h_child, &offs, &n);
    printf("child valid %d n %u\n", v_child, n);

    // 3. Parent recording that adds a push, then CallCommands(h_child) twice!
    c = cpu(0, 0, 0, 0);
    nvnCommandBufferBeginRecording(&c);
    pc = cpu(0, 0, 16, (uintptr_t)pdata);
    nvnCommandBufferPushGraphicsConstants(&pc);
    uint64_t call_list[2] = {h_child, h_child};
    Cpu cc = cpu(2, (uintptr_t)call_list, 0, 0);
    nvnCommandBufferCallCommands(&cc);
    c = cpu(0, 0, 0, 0);
    nvnCommandBufferEndRecording(&c);
    uint64_t h_parent = c.x[0];

    int v_parent = cmd_copy_def_list(h_parent, &offs, &n);
    // Update source arrays before submit to prove resolve_deferred reads the submit-time values!
    handles_src[0] = 0xdead; handles_src[1] = 0xbeef;
    ind_args[0] = 42;
    nvn_sub_sp_reports = nvn_sub_reports = nvn_sub_events = nvn_sub_waits = 0;
    nvn_sub_nevop = 0;
    nvn_sub_ndst = 0;
    early_watch = 1;
    int nd_parent = resolve_deferred((const uint8_t *)(uintptr_t)h_parent, 0);
    early_watch = 0;
    // OP_REPORT_COUNTER x2 (type=1 -> SAMPLES_PASSED) must be captured by early_op via def_offs fast path.
    if (nvn_sub_ndst != 0) printf("unexpected ndst %d\n", nvn_sub_ndst);

    // Inspect the second inlined copy's bind_handles & draw_idx_ind via offs[4] and offs[5]
    const p_bind_handles *bh2 = (const p_bind_handles *)(const void *)((const uint8_t *)(uintptr_t)h_parent + offs[4] + 8);
    const p_draw_idx_ind *di2 = (const p_draw_idx_ind *)(const void *)((const uint8_t *)(uintptr_t)h_parent + offs[5] + 8);
    printf("parent valid %d n %u nd %d rep %u ev %u evop %d bh2 %llx %llx snap %d %u cnt %llu\n",
           v_parent, n, nd_parent, nvn_sub_reports, nvn_sub_events, nvn_sub_nevop,
           (unsigned long long)bh2->h[0], (unsigned long long)bh2->h[1],
           di2->snapped, di2->snap[0], (unsigned long long)cnt_mem[1]);

    // 4. Full-walk fallback when a diagnostic (subw) is enabled: visits all ops including non-deferred pushes.
    fake_subw_on = 1;
    subw_ops_seen = 0;
    nvn_sub_sp_reports = nvn_sub_reports = nvn_sub_events = nvn_sub_waits = 0;
    nvn_sub_nevop = 0;
    int nd_walk = resolve_deferred((const uint8_t *)(uintptr_t)h_parent, 0);
    printf("walk nd %d subw_ops %d ev %u rep %u\n", nd_walk, subw_ops_seen, nvn_sub_events, nvn_sub_reports);
}

int main(int argc, char **argv) {
    (void)argc;
    base = (uintptr_t)storage;
    const char *s = argv[1];
    if (!strcmp(s, "no-control")) {   // the 1.8.0 buffer: command memory only, recorded every frame
        add_command(&pool, 0x200, 0x1000);
        record(1);
        record(2);
        add_command(&pool, 0x200, 0x1000);
    }
    if (!strcmp(s, "control")) {
        add_command(&pool, 0x200, 0x1000);
        add_control(0x4000, 0x400);
        record(1);
        record(1);
        add_control(0x4000, 0x400);
    }
    if (!strcmp(s, "bare-pool")) {
        add_command(&bare, 0x200, 0x1000);
        record(1);
    }
    if (!strcmp(s, "callbacks")) {    // no memory at all: both callbacks with the minimum sizes
        record(0);
        add_command(&pool, 0, 0x1000);
        add_control(0x4000, 0x400);
        record(0);
    }
    if (!strcmp(s, "used")) {
        add_command(&pool, 0, 0x30);
        add_control(0x4000, 0x400);
        printf("used %llu\n", (unsigned long long)used());
        record(0);
        printf("used %llu\n", (unsigned long long)used());
        record(1);
        printf("used %llu\n", (unsigned long long)used());
        record(1);
        printf("used %llu\n", (unsigned long long)used());
    }
    if (!strcmp(s, "push")) {
        add_command(&pool, 0, 0x1000);
        Cpu c = cpu(0, 0, 0, 0);
        nvnCommandBufferBeginRecording(&c);
        push(1, 0, 0, 32);     // photo mode: compute with stage 0
        push(0, 9, 16, 16);    // a graphics stage past 7: its low bits
        push(0, 0, 240, 64);   // past the bank's end: clamped to 16
        push(0, 0, 256, 16);   // at its end: nothing
    }
    if (!strcmp(s, "oom")) {
        add_command(&pool, 0, 0x1000);
        no_memory = 1;
        record(0);
    }
    if (!strcmp(s, "rec-raw")) test_rec_raw_case();
    if (!strcmp(s, "def-offs")) test_def_offs_and_resolve_case();
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "obj_ops.inc": srccut.between(OBJ_H, "typedef struct { uint32_t op, size; } op_hdr;", "// Payload"),
        "obj_push.inc": srccut.between(OBJ_H, "enum { NVN_C24_BYTES", "// src: NVN 55 *Deferred binds"),
        "obj_bind.inc": srccut.between(OBJ_H, "// src: NVN 55 *Deferred binds", "typedef struct { int32_t face"),
        "obj_cmd.inc": srccut.between(OBJ_H, "// Command records live in host memory", "FITS(cmd_t"),
        "internal.inc": srccut.between(INTERNAL_H, "#define CMD_OP_RESERVE", "static inline cmd_t *cmd_of")
        + srccut.between(INTERNAL_H, "void cmd_reserve_slow(", "// nvn_rec_census.c"),
        "reserve.inc": srccut.between(SOURCE, "#define MIN_COMMAND_SIZE", "// ---------- memory callbacks")
        + srccut.between(SOURCE, "void cmd_reserve_slow(", "// A zeroed payload"),
        "rec.inc": srccut.function(SOURCE, "void *cmd_rec("),
        "memory.inc": srccut.between(
            SOURCE, "NVN_API(nvnCommandBufferAddCommandMemory)", "// NVNboolean nvnCommandBufferIsRecording"
        ),
        "inline.inc": srccut.between(SOURCE, "static void inline_recording_body(", "// void nvnCommandBufferCopyBufferToBuffer"),
        "push.inc": srccut.between(SOURCE, "#define PUSH_STAGE_CS", "// ---------- submit"),
        "submit.inc": srccut.between(SOURCE, "static uint64_t def_reads", "void nvn_submit_prepare("),
    }
    return srccut.build(tmp_path_factory.mktemp("nvn_api_cmd"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def out(exe: Path, case: str) -> list[str]:
    r = srccut.run(exe, case)
    return r.stdout.splitlines() + ([f"exit {r.returncode}"] if r.returncode else [])


def test_without_control_memory_the_copy_is_keyed_by_its_command_memory(exe: Path) -> None:
    # #961: each copy keyed where its recording began (the second after the first's 40-byte push record), both
    # released when the game adds that command memory again
    assert out(exe, "no-control") == [
        "release cmd 0x200 0x1200",
        "callback control 256",
        "add cmd 0x200 0x201",
        "callback control 256",
        "add cmd 0x228 0x229",
        "release cmd 0x200 0x1200",
    ]


def test_with_control_memory_the_copy_is_keyed_by_it(exe: Path) -> None:
    # each recording reported as 64 bytes of control memory; adding it again releases them
    assert out(exe, "control") == [
        "release cmd 0x200 0x1200",
        "release ctl 0x4000 0x4400",
        "add ctl 0x4000 0x4001",
        "add ctl 0x4040 0x4041",
        "release ctl 0x4000 0x4400",
    ]


def test_a_pool_without_storage_keys_nothing(exe: Path) -> None:
    assert out(exe, "bare-pool") == ["callback control 256", "add none"]


def test_the_memory_callbacks_where_the_hardware_asks(exe: Path) -> None:
    assert out(exe, "callbacks") == [
        "callback command 512",
        "callback control 256",
        "add none",
        "release cmd 0 0x1000",
        "release ctl 0x4000 0x4400",
        "add ctl 0x4000 0x4001",
    ]


def test_command_memory_used_counts_no_begin_or_end_and_stays_in_what_was_given(exe: Path) -> None:
    # a 16-byte push is a 40-byte record (header, its four fields, the data); the game gave 0x30
    used = [line for line in out(exe, "used") if line.startswith("used")]
    assert used == ["used 0", "used 0", "used 40", "used 48"]


def test_push_constants_stage_and_clamp(exe: Path) -> None:
    assert out(exe, "push")[1:] == [
        "op 1 stage 5 offset 0 size 32 first 0",
        "op 1 stage 1 offset 16 size 16 first 0",
        "op 1 stage 0 offset 240 size 16 first 0",
        "none",
    ]


def test_a_buffer_the_system_cannot_give_says_out_of_memory(exe: Path) -> None:
    lines = out(exe, "oom")
    assert lines[-1] == "exit 3"
    assert "the system is out of memory" in lines[-2]  # #749, #773


def test_cmd_rec_raw_zeroes_trailing_pad_and_grows(exe: Path) -> None:
    assert out(exe, "rec-raw") == ["raw op 28 sz 24 untouched 1 pad0 1 grew 1"]


def test_def_offs_propagation_and_resolve_deferred_fast_path(exe: Path) -> None:
    assert out(exe, "def-offs") == [
        "empty valid 1 n 0 nd 0",
        "child valid 1 n 4",
        "parent valid 1 n 8 nd 4 rep 2 ev 2 evop 2 bh2 dead beef snap 1 42 cnt 12345",
        "walk nd 4 subw_ops 12 ev 2 rep 2",
    ]


def test_every_deferred_op_recorder_calls_cmd_def_note() -> None:
    """Every recorder of a deferred op kind in runtime/gfx/nvn/api/ must call cmd_def_note so the side list is complete."""
    import re

    deferred = {
        "OP_REPORT_COUNTER",
        "OP_SIGNAL_EVENT",
        "OP_WAIT_EVENT",
        "OP_DRAW_IDX_IND",
        "OP_BIND_TEX",
        "OP_BIND_IMG",
        "OP_BIND_SAMP",
        "OP_COPY_B2B",
        "OP_COPY_T2B",
        "OP_CLEAR_BUF",
        "OP_UPDATE_UB",
        "OP_BIND_SSBO",
    }
    api_dir = ROOT / "runtime/gfx/nvn/api"
    pat = re.compile(r"\b(?:cmd_rec_raw|REC(?:N)?(?:_RAW)?)\([^,]+,\s*(OP_[A-Z0-9_]+)\b")
    missing = []
    seen = set()
    for cfile in sorted(api_dir.glob("*.c")):
        lines = cfile.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            for m in pat.finditer(line):
                op = m.group(1)
                if op not in deferred:
                    continue
                seen.add(op)
                window = "\n".join(lines[idx : idx + 8])
                if "cmd_def_note(" not in window:
                    missing.append(f"{cfile.name}:{idx + 1} ({op})")
    # OP_BIND_TEX / OP_BIND_IMG / OP_BIND_SAMP are recorded via bind_handles / bind_one_handle;
    # OP_BIND_SSBO is recorded via bind_buffer / bind_buffers.
    state_text = (api_dir / "nvn_api_state.c").read_text(encoding="utf-8")
    assert "cmd_def_note(" in srccut.function(api_dir / "nvn_api_state.c", "static void bind_handles(")
    assert "cmd_def_note(" in srccut.function(api_dir / "nvn_api_state.c", "static void bind_buffer(")
    assert "cmd_def_note(" in srccut.function(api_dir / "nvn_api_state.c", "static void bind_buffers(")
    for op in ("OP_BIND_TEX", "OP_BIND_IMG", "OP_BIND_SAMP", "OP_BIND_SSBO"):
        if op in state_text:
            seen.add(op)
    assert not missing, f"deferred op recorder(s) missing cmd_def_note: {missing}"
    assert seen == deferred, f"unrecorded deferred op(s): {deferred - seen}"
