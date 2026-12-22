"""GPU writes into shadow pools coming back to guest memory (runtime/gfx/vk/mem/vk_mem_wback.c vk_gpu_written,
vk_mem_gpu_may_write), cut from the source with one shadow pool over a host buffer standing for guest memory:

- the write-back runs where any pool took a shadow (shadow_live), not only with MKW_SHADOW on: a pool whose host import
  the driver refused got a shadow, and the GPU's writes never reached the game (7e6f1758, #438 #628 #677); the same
  gate tells whether the GPU may still write a range.
- the written range's shadow is invalidated before its bytes are read, so a non-coherent mapping hands over the GPU's
  bytes and not stale cache lines (9748e4f8, #283 #289); a range outside the pool's import is left alone.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_wback.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_wback.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// a fix undone (tools/tests/undo_fix.py) leaves its stub unused
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"

typedef int PlatMutex, PlatRwLock;
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static int plat_mutex_trylock(PlatMutex *m) { (void)m; return 1; }
static void plat_mutex_lock_shared(PlatRwLock *m) { (void)m; }
static void plat_mutex_unlock_shared(PlatRwLock *m) { (void)m; }
#define RT_KNOB_ON(v) ((v) == 1)
static void vk_mem_grow(void **p, int *cap, size_t sz) { *cap = *cap ? *cap * 2 : 8; *p = realloc(*p, (size_t)*cap * sz); }

typedef struct LazyBase LazyBase;
typedef struct PoolRec { uint64_t import_lo, import_hi; uint8_t *smap; uint32_t flags; } PoolRec;
typedef struct { uint64_t lo, hi, fence, part; PoolRec *pool; uint8_t *mbase, *base; LazyBase *lazy; } SRange;
typedef struct { const void *buf; } pidx_ent;
typedef struct { uint64_t lo, hi, wb; } SDone;

static int shadow_on, shadow_live, lost_on, read_traps, wb_defer, watch_hi;
static int32_t n_mbase;
static PlatMutex shadow_lock, sdone_lock;
static PlatRwLock pool_lock;
static int pool_index;
static SRange spend[4];
static int nspend;
static SDone *sdone;
static int nsdone, csdone;
static volatile int32_t sdone_n;
static uint64_t s_wb_bytes;

// one pool: guest memory [0x10000, 0x12000) is guest[], its shadow smap[]
static uint8_t guest[0x2000], smap[0x2000], stale[0x2000];   // smap: the GPU's bytes; stale: the CPU's cached view
static PoolRec pool = {0x10000, 0x12000, stale, 0};
static int invalidated;
#define G(a) ((uint64_t)(uintptr_t)guest + ((a) - 0x10000))
static const pidx_ent *pidx_find(int *idx, uint64_t addr, uint64_t size) {
    static pidx_ent e = {&pool};
    (void)idx;
    return addr >= pool.import_lo && addr + size <= pool.import_hi ? &e : NULL;
}
// the mapping is non-coherent: until invalidated, the CPU reads stale lines
static void shadow_inval(PoolRec *r, uint64_t lo, uint64_t hi) {
    (void)r;
    memcpy(stale + (lo - pool.import_lo), smap + (lo - pool.import_lo), hi - lo);
    invalidated++;
}
static void sdone_drain(void) {}
static void spend_take(void) {}
static int spend_oldest(uint64_t lo, uint64_t hi) { (void)lo, (void)hi; return -1; }
static void spend_remove(uint64_t lo, uint64_t hi) { (void)lo, (void)hi; }
static void lost_writeback(uint64_t a, uint64_t n, const uint8_t *s, uint8_t *b) { (void)a, (void)n, (void)s, (void)b; }
static void mem_early_wb_check(uint64_t a, uint64_t n, uint64_t f) { (void)a, (void)n, (void)f; }
static uint64_t merge_back(uint64_t a, uint64_t n, const uint8_t *s, uint8_t *b, LazyBase *l) { (void)a, (void)s, (void)b, (void)l; return n; }
static void lazy_free(LazyBase *l) { (void)l; }
static void watch_event(const char *w, uint64_t lo, uint64_t hi, uint64_t f, uint64_t n) { (void)w, (void)lo, (void)hi, (void)f, (void)n; }
static int mem_trap(uint64_t a, uint64_t n, const uint8_t *s) { (void)a, (void)n, (void)s; return 0; }
static void mem_thaw(uint64_t a, uint64_t n) { (void)a, (void)n; }
static void vk_pool_diag_note(uint32_t f, int k, uint64_t n) { (void)f, (void)k, (void)n; }
static void vk_gpu_written_stamp(uint64_t a, uint64_t n) { (void)a, (void)n; }

#include "wback.inc"

int main(int argc, char **argv) {   // ON LIVE LO SIZE: the GPU wrote 0xAB at [LO, LO + SIZE) of a guest address
    shadow_on = atoi(argv[1]), shadow_live = atoi(argv[2]);
    uint64_t lo = strtoull(argv[3], NULL, 0), n = strtoull(argv[4], NULL, 0);
    memset(smap, 0xAB, sizeof smap);   // what the GPU wrote; the stale cache lines hold 0xCD
    memset(stale, 0xCD, sizeof stale);
    spend[0] = (SRange){.lo = 0x11000, .hi = 0x11100}, nspend = 1;
    int may = vk_mem_gpu_may_write(0x10000, 0x100), may_pending = vk_mem_gpu_may_write(0x11080, 4);
    vk_gpu_written(lo, n);
    uint64_t at = lo >= 0x10000 && lo < 0x12000 ? lo - 0x10000 : 0;
    printf("%d %d %d %02x\n", may, may_pending, invalidated, guest[at]);
    (void)argc;
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = srccut.function(SOURCE, "int vk_mem_gpu_may_write(") + srccut.function(SOURCE, "void vk_gpu_written(")
    # guest addresses are this harness's buffer: the cut writes through (void *)(uintptr_t)addr
    cut = cut.replace("memcpy((void *)(uintptr_t)addr,", "memcpy((void *)(uintptr_t)G(addr),")
    return srccut.build(tmp_path_factory.mktemp("wback"), HARNESS, {"wback.inc": cut})


def run(exe: Path, on: int, live: int, lo: int, size: int) -> str:
    r = srccut.run(exe, str(on), str(live), hex(lo), hex(size))
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.mark.parametrize(
    ("on", "live", "lo", "says"),
    [
        (1, 1, 0x10100, "0 1 1 ab"),  # MKW_SHADOW: the GPU's bytes, read after the invalidation (9748e4f8)
        (0, 1, 0x10100, "0 1 1 ab"),  # a pool fell back to a shadow (7e6f1758, #677)
        (0, 0, 0x10100, "1 1 0 00"),  # no shadow anywhere: imported pools, nothing to copy, nothing tells
        (1, 1, 0x20000, "0 1 0 00"),  # outside every pool
    ],
)
def test_the_write_back(exe: Path, on: int, live: int, lo: int, says: str) -> None:
    assert run(exe, on, live, lo, 0x40) == says
