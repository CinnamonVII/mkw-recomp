"""The spill sweep of runtime/gfx/vk/mem/vk_mem_spill.c (eligible, spill_step, sweep_main), cut from the real source over
a scripted pool index, clock and memory_spill.c:

- only lazy imported pools the game made without CPU access spill (MKW_MEM_SPILL_ANY: every lazy one), and only once
  they are MKW_MEM_SPILL_AGE_MS old: the game's first frames with them upload their textures.
- a pool goes in 2 MiB steps, the last one cut at its end; a step is skipped when its pool went or was replaced, or a
  zero-copy mapping uses its pages.
- MKW_MEM_SPILL_MIB_S paces the steps (#1047: 40-120 MiB at once held the locks through the race's first frames, a
  58-108 ms frame): at 32 MiB/s a 2 MiB step is followed by ~62 ms; 0 spills at once.
- a step previously faulted/thawed back in backs off exponentially (60s for 1 strike, 120s for 2 strikes with default
  age_ms=10s) and spills again once the backoff expires.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_spill.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_spill.c"

HARNESS = r"""
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { POOL_IMPORT = 1, POOL_OTHER = 2, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS = 1 };
typedef struct pool_t pool_t;
typedef struct { int kind, lazy; uint32_t flags; const pool_t *key; uint64_t lo, size; uint32_t born_ms; } PoolRec;
typedef struct { const pool_t *key; const PoolRec *buf; uint64_t lo, hi; } pidx_ent;
static struct { int n; pidx_ent e[8]; } pool_index;
typedef int PlatRwLock;
static PlatRwLock pool_lock;
static void plat_mutex_lock_shared(PlatRwLock *l) { (void)l; }
static void plat_mutex_unlock_shared(PlatRwLock *l) { (void)l; }
static const pidx_ent *pidx_find(void *idx, uintptr_t a, int x) {
    (void)idx, (void)x;
    for (int i = 0; i < pool_index.n; i++)
        if (a >= pool_index.e[i].lo && a < pool_index.e[i].hi) return &pool_index.e[i];
    return NULL;
}
static const char *knob[4];   // SWEEP_MS, AGE_MS, MIB_S, ANY
static const char *cfg_get(const char *k) {
    return strstr(k, "SWEEP") ? knob[0] : strstr(k, "AGE") ? knob[1] : strstr(k, "MIB_S") ? knob[2] : knob[3];
}
static uint64_t clock_ns;
static uint64_t plat_now_ns(void) { return clock_ns; }
static uint32_t plat_now_ms(void) { return (uint32_t)(clock_ns / 1000000); }
static int sweeps;
static jmp_buf done;
static void plat_sleep_ms(uint32_t ms) {
    if (ms == 1000 && ++sweeps > 1) longjmp(done, 1);   // the sweep period of the test: one sweep is enough
    clock_ns += (uint64_t)ms * 1000000;
}
static uint64_t zc_lo = 1, zc_hi = 0;
static int zc_in_use(uint64_t lo, uint64_t hi) { return lo < zc_hi && hi > zc_lo; }
static uint32_t filled_ts, filled_strikes;
static uint32_t mem_spill_filled_info(uint64_t lo, uint64_t hi, uint32_t *strikes) {
    (void)lo, (void)hi;
    if (strikes) *strikes = filled_strikes;
    return filled_ts;
}
static uint64_t mem_spill(uint64_t lo, uint64_t hi) {
    printf("spill %#llx+%#llx at %llu ms\n", (unsigned long long)lo, (unsigned long long)(hi - lo),
           (unsigned long long)(clock_ns / 1000000));
    return hi - lo;
}
static void vk_mem_changed(uint64_t a, uint64_t n, int w, uint32_t *now) { (void)a, (void)n, (void)w, (void)now; }
static void mem_spill_stats(int64_t s[5]) { memset(s, 0, 5 * sizeof *s); }
static double mem_spill_hold_max_us(void) { return 0; }
static void rt_log(const char *f, ...) { (void)f; }
static void rt_fatal(const char *f, ...) { printf("fatal %s\n", f); exit(3); }

#include "spill.inc"

#define MIB (1ull << 20)
static PoolRec rec[4];
int main(int argc, char **argv) {
    knob[0] = "1000", knob[1] = "10000", knob[2] = argv[1], knob[3] = argv[2];
    if (argc > 3 && !strcmp(argv[3], "backoff")) {
        rec[0] = (PoolRec){POOL_IMPORT, 1, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS, (const pool_t *)0xa, 0x10000000, 5 * MIB, 1000};
        pool_index.e[pool_index.n++] = (pidx_ent){rec[0].key, &rec[0], rec[0].lo, rec[0].lo + rec[0].size};
        spill_age_ms = 10000;
        clock_ns = 100000ull * 1000000;
        filled_ts = 60000; filled_strikes = 1;   // 40s elapsed < 60s backoff
        printf("b1_skip=%llu\n", (unsigned long long)spill_step((const pool_t *)0xa, 0x10000000, 0x10200000));
        clock_ns = 120000ull * 1000000;          // 60s elapsed >= 60s backoff
        printf("b1_run=%llu\n", (unsigned long long)spill_step((const pool_t *)0xa, 0x10000000, 0x10200000));
        filled_ts = 60000; filled_strikes = 2;   // 60s elapsed < 120s backoff
        printf("b2_skip=%llu\n", (unsigned long long)spill_step((const pool_t *)0xa, 0x10000000, 0x10200000));
        clock_ns = 180000ull * 1000000;          // 120s elapsed >= 120s backoff
        printf("b2_run=%llu\n", (unsigned long long)spill_step((const pool_t *)0xa, 0x10000000, 0x10200000));
        return 0;
    }
    if (argc > 3) zc_lo = 0x10200000, zc_hi = 0x10300000;   // a zero-copy mapping over the second step
    clock_ns = 20000ull * 1000000;
    // a: 5 MiB, old, no CPU access; b: CPU accessible; c: too young; d: not lazy
    rec[0] = (PoolRec){POOL_IMPORT, 1, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS, (const pool_t *)0xa, 0x10000000, 5 * MIB, 1000};
    rec[1] = (PoolRec){POOL_IMPORT, 1, 0, (const pool_t *)0xb, 0x20000000, 2 * MIB, 1000};
    rec[2] = (PoolRec){POOL_IMPORT, 1, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS, (const pool_t *)0xc, 0x30000000, 2 * MIB, 15000};
    rec[3] = (PoolRec){POOL_IMPORT, 0, NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS, (const pool_t *)0xd, 0x40000000, 2 * MIB, 1000};
    for (int i = 0; i < 4; i++)
        pool_index.e[pool_index.n++] = (pidx_ent){rec[i].key, &rec[i], rec[i].lo, rec[i].lo + rec[i].size};
    if (!setjmp(done)) sweep_main(NULL);
    // a pool replaced at the same address since the sweep listed it: not spilled
    pool_index.e[0].key = (const pool_t *)0xee;
    printf("replaced %llu\n", (unsigned long long)spill_step((const pool_t *)0xa, 0x10000000, 0x10200000));
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = srccut.between(SOURCE, "#define STEP", "void vk_mem_spill_start(")
    return srccut.build(tmp_path_factory.mktemp("spill"), HARNESS, {"spill.inc": cut})


def run(exe: Path, *args: str) -> list[str]:
    r = srccut.run(exe, *args)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.splitlines()


def test_old_no_access_pools_in_paced_steps(exe: Path) -> None:
    assert run(exe, "32", "0") == [
        "spill 0x10000000+0x200000 at 21000 ms",
        "spill 0x10200000+0x200000 at 21062 ms",  # #1047: 2 MiB at 32 MiB/s
        "spill 0x10400000+0x100000 at 21125 ms",
        "replaced 0",
    ]


def test_unpaced_any_pool_and_zero_copy(exe: Path) -> None:
    assert run(exe, "0", "1") == [
        "spill 0x10000000+0x200000 at 21000 ms",
        "spill 0x10200000+0x200000 at 21000 ms",
        "spill 0x10400000+0x100000 at 21000 ms",
        "spill 0x20000000+0x200000 at 21000 ms",  # MKW_MEM_SPILL_ANY: CPU-accessible pools too
        "replaced 0",
    ]
    assert "spill 0x10200000+0x200000 at 21000 ms" not in run(exe, "0", "0", "zc")


def test_exponential_backoff_after_fill(exe: Path) -> None:
    assert run(exe, "0", "0", "backoff") == [
        "b1_skip=0",
        "spill 0x10000000+0x200000 at 120000 ms",
        "b1_run=2097152",
        "b2_skip=0",
        "spill 0x10000000+0x200000 at 180000 ms",
        "b2_run=2097152",
    ]
