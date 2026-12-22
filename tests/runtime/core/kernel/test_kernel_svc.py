"""Thread SVCs of runtime/core/kernel/kernel_svc.c, cut from the real source with the thread table stubbed, against
Atmosphère's kern_svc_thread.cpp and kern_k_thread_context.cpp:

- CreateThread (0x08): the new thread starts with its creator's FPCR (KThreadContext::CloneFpuStatus).
- SetThreadCoreMask: -1 is "don't care" (no ideal core, a256676d: it was read as the process's), -2 the process's
  core alone, -3 keeps the ideal core, which must be in the new mask; cores past the application's 6 or a mask
  outside them are InvalidCoreId, an empty mask or an ideal core outside it InvalidCombination; a refused call
  changes nothing; a running thread on a core the mask no longer allows moves.
- GetThreadCoreMask: the guest's ideal core (-1 after don't care), not our scheduling hint (de5c3101, #343: the hint
  next to a mask without it made a pair SetThreadCoreMask refused).

Usage: uv run pytest tests/runtime/core/kernel/test_kernel_svc.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "runtime/core/kernel/kernel_svc.c"
KERNEL_INT = ROOT / "runtime/core/kernel/kernel_int.h"

HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#define R_OK 0u
#define R_BAD_HANDLE 0xE401u
#include "consts.inc"
typedef struct RtThread { int ideal, core, cur_core; uint64_t mask; } RtThread;
enum { O_THREAD = 1 };
static RtThread thr = {0, 0, -1, 1};
static RtThread *tcur;
static int moves;
static void lock(void) {}
static void unlock(void) {}
static RtThread *h_get(uint32_t h, int kind) { (void)kind; return h == 0x1234 ? &thr : NULL; }
static int core_allowed(const RtThread *t, int core) { return t->mask >> core & 1; }
static void core_put(RtThread *t) { t->cur_core = -1; }
static void core_take(RtThread *t) { t->cur_core = t->core; moves++; }

static int svc(uint32_t imm, uint64_t *x) {
    switch (imm) {
#include "cases.inc"
    }
    return 0;
}

static uint64_t set(int core, uint64_t mask) {
    uint64_t x[8] = {0x1234, (uint64_t)(int64_t)core, mask};
    svc(0x0F, x);
    return x[0];
}

static void get(int *core, uint64_t *mask) {
    uint64_t x[8] = {0, 0, 0x1234};
    svc(0x0E, x);
    assert(x[0] == R_OK);
    *core = (int)(uint32_t)x[1], *mask = x[2];
}

int main(void) {
    int core;
    uint64_t mask;
    assert(set(2, 0x6) == R_OK && thr.ideal == 2 && thr.core == 2 && thr.mask == 0x6);
    get(&core, &mask);
    assert(core == 2 && mask == 0x6);
    assert(set(-1, 0x3f) == R_OK && thr.ideal == -1 && thr.core == 2);   // don't care: our hint stays
    get(&core, &mask);
    assert(core == -1 && mask == 0x3f);                                 // the guest's ideal, not the hint (#343)
    assert(set(-2, 0x30) == R_OK && thr.ideal == 0 && thr.mask == 1);   // the process's core alone
    assert(set(4, 0x30) == R_OK);
    assert(set(-3, 0x18) == R_OK && thr.ideal == 4 && thr.mask == 0x18);   // no update: 4 kept, in the mask
    assert(set(-3, 0x3) == R_INVALID_COMBINATION && thr.mask == 0x18);     // the kept ideal outside it: refused
    assert(set(6, 0x40) == R_INVALID_CORE && set(1, 0x42) == R_INVALID_CORE && set(-4, 1) == R_INVALID_CORE);
    assert(set(1, 0) == R_INVALID_COMBINATION && set(1, 0x4) == R_INVALID_COMBINATION);
    assert(thr.ideal == 4 && thr.mask == 0x18);                         // nothing changed by the refusals
    tcur = &thr, thr.cur_core = 3;
    assert(set(5, 0x20) == R_OK && moves == 1 && thr.cur_core == 5);    // off a core it may no longer use
    assert(set(5, 0x30) == R_OK && moves == 1);
    uint64_t x[8] = {0x9999, 1, 2};
    svc(0x0F, x);
    assert(x[0] == R_BAD_HANDLE);
    puts("ok");
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    consts = "".join(
        srccut.between(KERNEL_INT, f"#define {name} ", "\n") + "\n"
        for name in ("R_INVALID_CORE", "R_INVALID_COMBINATION", "NCORE", "APP_MASK", "MAIN_CORE")
    )
    cases = srccut.between(SOURCE, "    case 0x0E: {   // GetThreadCoreMask", "    case 0x10: {")
    cuts = {"consts.inc": consts, "cases.inc": cases}
    return srccut.build(tmp_path_factory.mktemp("kernel_svc"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def test_core_mask_svcs(exe: Path) -> None:
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr


CREATE = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define R_OK 0u
#define KERN_R_BAD_STATE 0xFA01u   // kernel.h
#include "consts.inc"
typedef struct Cpu { uint64_t x[31], fpcr; } Cpu;
typedef struct RtThread { Cpu *cpu; uint64_t entry, arg, stack_top; int ideal; uint32_t handle; } RtThread;
static Cpu new_cpu;
static RtThread thr = {&new_cpu};
static int rt_trace;
#define RT_TRACE_SVC 1
static RtThread *thr_new(int prio, int core, uint64_t mask) { (void)prio, (void)core, (void)mask; return &thr; }
static void thr_link(RtThread *t) { (void)t; }
static void lock(void) {}
static void unlock(void) {}
static void thread_main(void *t) { (void)t; }
#define HOST_STACK 0
static int plat_thread_spawn(void (*fn)(void *), void *arg, const char *name, size_t stack) {
    (void)fn, (void)arg, (void)name, (void)stack;
    return 1;
}
static void rt_fatal(const char *m) { puts(m); exit(1); }
static void rt_log(const char *f, ...) { (void)f; }
static const char *ldr_describe(uint64_t a, char *d, size_t n) { (void)a, (void)n; return d; }

static int svc(Cpu *c, uint32_t imm) {
    uint64_t *x = c->x;
    switch (imm) {
#include "cases.inc"
    }
    return 0;
}

int main(void) {
    Cpu creator = {.x = {0, 0x1000, 0x2000, 0x3000, 44, 1}, .fpcr = 0x1000000};   // FZ set
    svc(&creator, 0x08);
    assert(creator.x[0] == R_OK && new_cpu.fpcr == 0x1000000);   // Horizon's CloneFpuStatus
    puts("ok");
    return 0;
}
"""


def test_create_thread_clones_fpcr(tmp_path: Path) -> None:
    """CreateThread gives the new thread its creator's FPCR (Atmosphère KThreadContext::CloneFpuStatus): 46 of MKW's
    first 102 threads are made from one with FZ set, and before they began with 0."""
    consts = "".join(
        srccut.between(KERNEL_INT, f"#define {n} ", "\n") + "\n"
        for n in ("R_BAD_STATE", "NCORE", "APP_MASK", "MAIN_CORE")
    )
    cases = srccut.between(SOURCE, "    case 0x08: {   // CreateThread", "    case 0x09: {")
    exe = srccut.build(tmp_path, CREATE, {"consts.inc": consts, "cases.inc": cases}, name="create",
                       flags=("-std=gnu11", "-Wall", "-Werror"))  # fmt: skip
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr


SYNC_WAKE = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#define R_OK 0u
#define R_BAD_HANDLE 0xE401u
#define R_BAD_STATE 0xFA01u
#define R_CANCELLED 0xEC01u
#define R_TIMEOUT 0xEA01u
#define MAX_H 16
#define H_CUR_THREAD 0xFFFF8000u

enum { O_FREE = 0, O_THREAD, O_EVENT_R, O_EVENT_W };
enum { W_NONE = 0, W_SYNC = 4 };
typedef struct Event { int signaled, refs; } Event;
typedef struct RtThread {
    int exited, cancel, wkind, nwsync;
    uint64_t wobj;
    void *wsync[64];
    struct RtThread *next;
} RtThread;
typedef struct { int type; void *obj; } HandleSlot;

static HandleSlot g_h[MAX_H];
static RtThread *g_wait;
static RtThread *cur_thr;
static uint64_t g_sync_calls, g_sync_blocks;

static void lock(void) {}
static void unlock(void) {}
static void rt_log(const char *f, ...) { (void)f; }
static uint64_t kern_now_ns(void) { return 0; }
static RtThread *cur(uint32_t imm) { (void)imm; return cur_thr; }
static void *h_peek(uint32_t h, int type) {
    unsigned i = h - 0x1000;
    return i > 0 && i < MAX_H && g_h[i].type == type ? g_h[i].obj : NULL;
}
static void wake(RtThread *t, uint32_t res) {
    (void)res;
    for (RtThread **pp = &g_wait; *pp; pp = &(*pp)->next)
        if (*pp == t) { *pp = t->next; break; }
    t->next = NULL;
    t->wkind = W_NONE;
}
static uint32_t block(RtThread *t, int kind, int64_t ns) {
    (void)ns;
    t->wkind = kind;
    t->next = g_wait;
    g_wait = t;
    return R_TIMEOUT;   // leave t linked on g_wait and return immediately
}

#include "wake.inc"
#include "sig_obj.inc"

static int svc(uint32_t imm, uint64_t *x) {
    switch (imm) {
#include "cases.inc"
    }
    return 0;
}

static void enqueue_waiter(RtThread *t, const uint32_t *hs, int n) {
    cur_thr = t;
    uint64_t x[4] = {0, (uint64_t)(uintptr_t)hs, (uint64_t)n, (uint64_t)-1};
    svc(0x18, x);
    assert(x[0] == R_TIMEOUT && t->wkind == W_SYNC && t->nwsync == n);
}

int main(void) {
    Event evA = {0, 2}, evB = {0, 2};
    RtThread thrT = {0};
    g_h[1] = (HandleSlot){O_EVENT_W, &evA};   // 0x1001
    g_h[2] = (HandleSlot){O_EVENT_R, &evA};   // 0x1002
    g_h[3] = (HandleSlot){O_EVENT_W, &evB};   // 0x1003
    g_h[4] = (HandleSlot){O_EVENT_R, &evB};   // 0x1004
    g_h[5] = (HandleSlot){O_THREAD, &thrT};   // 0x1005

    RtThread wA = {0}, wB = {0}, wAB = {0}, w0 = {0}, wT = {0};
    uint32_t hA[] = {0x1002}, hB[] = {0x1004}, hAB[] = {0x1004, 0x1002}, hT[] = {0x1005};
    enqueue_waiter(&wA, hA, 1);
    enqueue_waiter(&wB, hB, 1);
    enqueue_waiter(&wAB, hAB, 2);
    enqueue_waiter(&w0, NULL, 0);
    enqueue_waiter(&wT, hT, 1);

    // SignalEvent(evA): wakes only wA and wAB
    uint64_t sx[4] = {0x1001, 0, 0, 0};
    svc(0x11, sx);
    assert(sx[0] == R_OK);
    assert(wA.wkind == W_NONE && wAB.wkind == W_NONE);
    assert(wB.wkind == W_SYNC && w0.wkind == W_SYNC && wT.wkind == W_SYNC);

    // Thread exit for thrT: wakes only wT
    wake_sync_waiters(&thrT);
    assert(wT.wkind == W_NONE);
    assert(wB.wkind == W_SYNC && w0.wkind == W_SYNC);

    // Broadcast (NULL): wakes remaining wB and w0
    wake_sync_waiters(NULL);
    assert(wB.wkind == W_NONE && w0.wkind == W_NONE && g_wait == NULL);
    assert(g_sync_calls == 5 && g_sync_blocks == 5);

    puts("ok");
    return 0;
}
"""


def test_targeted_wait_synchronization_wakeup(tmp_path: Path) -> None:
    kernel_c = ROOT / "runtime/core/kernel/kernel.c"
    cuts = {
        "wake.inc": srccut.function(kernel_c, "void wake_sync_waiters("),
        "sig_obj.inc": srccut.function(SOURCE, "static int sig_obj("),
        "cases.inc": srccut.between(SOURCE, "    case 0x11: case 0x12: case 0x17:", "    case 0x19: {"),
    }
    exe = srccut.build(tmp_path, SYNC_WAKE, cuts, name="sync_wake", flags=("-std=gnu11", "-Wall", "-Werror"))
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
