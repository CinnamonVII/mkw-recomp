"""Batched clean-page checks and cache-line-striped comparison counter in runtime/gfx/vk/mem/vk_mem_lazy.c
(lazy_skip_clean, lazy_cmp_add, lazy_log), cut from the real source over host pages:

- lazy_skip_clean checks up to 32 consecutive clean trapped whole pages under one shared lazy_lock acquisition and stops
  at an inbuf page or a dirty (shadow != guest) page without double-counting s_lazy_cmp.
- lazy_log sums across all LAZY_CMP_STRIPES cache-line-striped counters and resets them to zero.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_lazy.py
"""

from __future__ import annotations

from pathlib import Path

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_lazy.c"

HARNESS = r"""
#include <assert.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int PlatMutex;
#define PLAT_MUTEX_INIT 0
static int g_slocks;
static void plat_mutex_lock_shared(PlatMutex *m) { (void)m; g_slocks++; }
static void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; }
static uint32_t plat_thread_id(void) { return 7; }
static int64_t plat_add64(volatile int64_t *p, int64_t v) { return __atomic_add_fetch(p, v, __ATOMIC_RELAXED); }
static int64_t plat_xchg64(volatile int64_t *p, int64_t v) { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }
static int64_t mem_base_pages(void) { return 0; }
static void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

typedef struct LazyBase LazyBase;
static int lazy_mode = 1;
static volatile int64_t s_lazy_n, s_lazy_bytes, s_lazy_eager, s_lazy_filled, s_check_diff, s_check_bytes;
static PlatMutex lazy_lock = PLAT_MUTEX_INIT;

#include "lazy.inc"

static _Alignas(4096) uint8_t guest[140 * 4096];
static _Alignas(4096) uint8_t shadow[140 * 4096];

int main(void) {
    for (size_t i = 0; i < sizeof guest; i++) guest[i] = shadow[i] = (uint8_t)(i * 13 + 5);
    uint64_t inbuf_bits[3] = {0, 0, 0};
    uint64_t addr = (uint64_t)(uintptr_t)guest;
    LazyBase b = {.lo = addr, .hi = addr + sizeof guest, .plo = addr, .phi = addr + sizeof guest,
                  .buf = NULL, .check = NULL, .inbuf = inbuf_bits};

    // 1. 140 clean trapped pages: capped to 128 pages (two 64-page zero words) under 1 shared lock
    g_slocks = 0;
    uint64_t s1 = lazy_skip_clean(&b, addr, shadow, sizeof shadow);
    assert(s1 == 128 * 4096 && g_slocks == 1);

    // 2. Dirty page at index 37 inside first 64-page word: skips exact 37 clean pages
    shadow[37 * 4096] ^= 0xff;
    g_slocks = 0;
    uint64_t s2 = lazy_skip_clean(&b, addr, shadow, sizeof shadow);
    assert(s2 == 37 * 4096 && g_slocks == 1);

    // 3. First page dirty: returns 0 and does NOT increment s_lazy_cmp (avoids double-counting with lazy_page_base)
    g_slocks = 0;
    uint64_t s3 = lazy_skip_clean(&b, addr + 37 * 4096, shadow + 37 * 4096, 8 * 4096);
    assert(s3 == 0 && g_slocks == 1);

    // 4. Starting mid-word past dirty page (page 38..63 clean + page 64..70 clean): skips across word boundary
    set_inbuf(&b, addr + 70 * 4096);
    g_slocks = 0;
    uint64_t s4 = lazy_skip_clean(&b, addr + 38 * 4096, shadow + 38 * 4096, 60 * 4096);
    assert(s4 == 32 * 4096 && g_slocks == 1);

    // 5. lazy_log sums 128 + 37 + 0 + 32 = 197 pages across stripes (and resets)
    lazy_log();
    return 0;
}
"""


def test_lazy_skip_clean_batches_under_one_lock_and_stripes_count(tmp_path: Path) -> None:
    cut = (
        srccut.between(SOURCE, "struct LazyBase {", "static PlatMutex lazy_lock")
        + srccut.between(SOURCE, "#define LAZY_CMP_STRIPES", "static int inbuf(")
        + srccut.function(SOURCE, "static int inbuf(")
        + srccut.function(SOURCE, "static void set_inbuf(")
        + srccut.function(SOURCE, "uint64_t lazy_skip_clean(")
        + srccut.function(SOURCE, "void lazy_log(")
    )
    exe = srccut.build(
        tmp_path, HARNESS, {"lazy.inc": cut}, flags=("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function")
    )
    r = srccut.run(exe)
    assert r.returncode == 0, r.stderr
    assert "197 pages compared with guest memory at the write-back" in r.stdout
