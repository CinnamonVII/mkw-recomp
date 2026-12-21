"""The pool census of the "mem: vram" line (runtime/gfx/vk/mem/vk_memory.c vk_pool_census_log), cut from the source
over a model pool index:

- with pool_lock already held it logs "skipped" instead of waiting: a failed shadow allocation logs it from
  lazy_back, which holds the lock exclusively (73968b7f: the game froze at the first race's start).
- the records by state (shadowed, imported, lazy unbacked, physical, virtual), shadow bytes by age, and imported
  records overlapping an earlier one with their shadows' bytes.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_memory.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_memory.c"

HARNESS = r"""
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// the fix undone (tools/tests/undo_fix.py) waits on the lock instead of trying it
#pragma GCC diagnostic ignored "-Wunused-function"

enum { POOL_IMPORT, POOL_PHYS, POOL_VIRT };
typedef struct {
    int kind;
    uint64_t lo, size, import_lo, import_hi;
    void *smap, *lazy, *buf;
    uint32_t born_ms;
} PoolRec;
static struct { int n; struct { PoolRec *buf; } e[8]; } pool_index;
static int pool_lock_held, waited;
static int pool_lock;
static int plat_mutex_trylock_shared(int *m) { (void)m; return !pool_lock_held; }
static void plat_mutex_lock_shared(int *m) { (void)m; waited = 1; }
static void plat_mutex_unlock_shared(int *m) { (void)m; }
static uint64_t plat_now_ms(void) { return 1000000; }
static void nvn_pool_reinit_stats(int64_t *n, int64_t *b) { *n = 2, *b = 3 << 20; }
static int retiring_count(void) { return 1; }
__attribute__((format(printf, 1, 2))) static void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

#include "census.inc"

int main(int argc, char **argv) {
    static int x;
    static PoolRec r[] = {
        {POOL_IMPORT, 0x10000000, 4 << 20, 0x10000000, 0x10400000, &x, 0, &x, 1000000 - 1000},     // shadowed, new
        {POOL_IMPORT, 0x10200000, 2 << 20, 0x10200000, 0x10400000, &x, 0, &x, 1000000 - 900000},   // overlaps, old
        {POOL_IMPORT, 0x20000000, 1 << 20, 0, 0, 0, 0, &x, 0},                                     // imported
        {POOL_IMPORT, 0x30000000, 8 << 20, 0, 0, 0, &x, 0, 0},                                     // lazy unbacked
        {POOL_PHYS, 0x40000000, 16 << 20, 0, 0, 0, 0, &x, 0},
        {POOL_VIRT, 0x50000000, 32 << 20, 0, 0, 0, 0, 0, 0},
    };
    pool_index.n = 6;
    for (int i = 0; i < 6; i++) pool_index.e[i].buf = &r[i];
    pool_lock_held = argc > 2;
    vk_pool_census_log();
    printf("waited %d\n", waited);
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {"census.inc": srccut.function(SOURCE, "void vk_pool_census_log(")}
    return srccut.build(tmp_path_factory.mktemp("census"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def log(exe: Path, *args: str) -> list[str]:
    r = srccut.run(exe, "run", *args)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_a_held_pool_lock_is_not_waited_for(exe: Path) -> None:
    assert log(exe, "held") == ["mem: vram pools: skipped (the pool index is locked)", "waited 0"]  # 73968b7f


def test_the_records_by_state(exe: Path) -> None:
    line, waited = log(exe)
    assert waited == "waited 0"
    assert "shadowed 2 6 MiB (set up < 1 min 4, < 10 min 0, older 2)" in line
    assert "imported 1 1 MiB, lazy unbacked 1 8 MiB, physical 1 16 MiB, virtual 1 32 MiB" in line
    assert "overlapping an earlier pool 1 (shadows 2 MiB); retiring 1; initialized again while live 2 (3 MiB)" in line


RESOLVE_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVN_VPOOL_PAGE (64ull << 10)
#define PHYS_CHUNK (4ull << 20)
enum { POOL_IMPORT, POOL_PHYS, POOL_VIRT };
enum { VK_MCLS_DEVICE, VK_MCLS_HOST_NOACC, VK_MCLS_HOST_CACHED, VK_MCLS_HOST_UNC };
enum { NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS = 1, NVN_MEMORY_POOL_FLAGS_CPU_CACHED = 2 };
#define VK_NULL_HANDLE NULL

typedef void *VkBuffer, *VmaAllocation;
typedef struct { VkBuffer buffer; uint64_t offset, avail, alloc_offset; VmaAllocation alloc; int cls; void *pool; } VkMemSpan;
typedef struct { VkBuffer buf; VmaAllocation alloc; uint32_t use; } PhysChunk;
struct PoolRec;
typedef struct { struct PoolRec *phys; uint64_t off; } VPage;
typedef struct PoolRec {
    int kind;
    uint64_t lo, size, import_lo, import_hi, npages;
    uint32_t flags, nchunks, use;
    int32_t used;
    int lazy;
    void *smap;
    VkBuffer buf;
    PhysChunk *chunks;
    VPage *pt;
    int stouched;
} PoolRec;
typedef struct { uint64_t lo, hi; PoolRec *buf; } pidx_ent;
typedef struct { int n; pidx_ent e[4]; uint64_t maxhi[4]; } pidx;

static uint64_t pool_gen = 1;
static pidx pool_index;
static int pool_lock, g_slocks, g_guard, g_shadow_live, g_race_on;
#define shadow_live g_shadow_live
#define race_on g_race_on
#define GONE_N 1
static struct { uint64_t lo, hi; } gone[GONE_N];
static int32_t n_gone_hits;

static void plat_mutex_lock_shared(int *m) { (void)m; g_slocks++; }
static void plat_mutex_unlock_shared(int *m) { (void)m; }
static void plat_mutex_lock(int *m) { (void)m; }
static void plat_mutex_unlock(int *m) { (void)m; }
static int32_t plat_xchg32(int32_t *p, int32_t v) { int32_t o = *p; *p = v; return o; }
static int32_t plat_inc32(int32_t *p) { return ++*p; }
static uint64_t phys_chunk(void) { return PHYS_CHUNK; }
static uint64_t chunk_len(const PoolRec *r, uint32_t i) { (void)r, (void)i; return PHYS_CHUNK; }
static int phys_lazy(void) { return 0; }
static void phys_back(PoolRec *r, uint32_t a, uint32_t b) { (void)r, (void)a, (void)b; }
static void lazy_back(PoolRec *r) { (void)r; }
static void shadow_touch(PoolRec *r) { (void)r; }
static void race_note(PoolRec *r, uint64_t a, uint64_t b) { (void)r, (void)a, (void)b; }
static int vk_guard_on(void) { return g_guard; }
static int vk_guard_use(void) { return 0; }
static void vk_guard_note(uint32_t *u) { (void)u; }
static void rt_fatal(const char *f, ...) { (void)f; abort(); }
static void rt_log(const char *f, ...) { (void)f; }
static const char *cfg_get(const char *k) { (void)k; return NULL; }
static int ru_cap;
static void ru_note_mem(uint64_t a, uint64_t s, const VkMemSpan *o, int ok) { (void)a, (void)s, (void)o, (void)ok; }

static const pidx_ent *pidx_find(const pidx *px, uintptr_t addr, uint64_t size) {
    for (int i = 0; i < px->n; i++)
        if (addr >= px->e[i].lo && addr + size <= px->e[i].hi) return &px->e[i];
    return NULL;
}

#include "resolve.inc"

int main(void) {
    static PhysChunk pch[2] = {{(VkBuffer)0xaa, (VmaAllocation)0xbb, 0}, {(VkBuffer)0xcc, (VmaAllocation)0xdd, 0}};
    static PoolRec phys = {.kind = POOL_PHYS, .lo = 0x10000000, .size = 8ull << 20, .nchunks = 2, .chunks = pch};
    // Virtual pool maps pages 2..5 (4 * 64 KiB) to physical chunk 0 starting at offset 0x100000 (1 MiB)
    static VPage vpt[8];
    for (int i = 2; i < 6; i++) vpt[i] = (VPage){&phys, 0x100000 + (uint64_t)(i - 2) * NVN_VPOOL_PAGE};
    static PoolRec virt = {.kind = POOL_VIRT, .lo = 0x20000000, .size = 8 * NVN_VPOOL_PAGE, .npages = 8, .pt = vpt};

    pool_index.n = 2;
    pool_index.e[0] = (pidx_ent){phys.lo, phys.lo + phys.size, &phys};
    pool_index.maxhi[0] = phys.lo + phys.size;
    pool_index.e[1] = (pidx_ent){virt.lo, virt.lo + virt.size, &virt};
    pool_index.maxhi[1] = virt.lo + virt.size;

    VkMemSpan a, b, c;
    // 1. POOL_PHYS: first resolve locks once, second hits TLS (0 locks) with identical span
    g_slocks = 0;
    assert(vk_mem_resolve(0x10001000, 256, &a) && g_slocks == 1 && phys.used == 1);
    g_slocks = 0;
    assert(vk_mem_resolve(0x10001000, 256, &b) && g_slocks == 0);
    assert(!memcmp(&a, &b, sizeof a));
    assert(a.offset == 0x1000 && a.alloc_offset == 0x1000 && a.buffer == (VkBuffer)0xaa && a.pool == NULL);

    // 2. POOL_VIRT: first resolve locks once, repeat in same 4 KiB page hits TLS (0 locks)
    g_slocks = 0;
    uint64_t va1 = virt.lo + 2 * NVN_VPOOL_PAGE + 0x200;
    uint64_t va2 = virt.lo + 2 * NVN_VPOOL_PAGE + 0x400;
    assert(vk_mem_resolve(va1, 128, &a) && g_slocks == 1 && virt.used == 1);
    assert(a.buffer == (VkBuffer)0xaa && a.offset == 0x100200 && a.alloc_offset == 0x100200 && a.pool == NULL);
    g_slocks = 0;
    assert(vk_mem_resolve(va1, 128, &b) && g_slocks == 0 && !memcmp(&a, &b, sizeof a));
    g_slocks = 0;
    assert(vk_mem_resolve(va2, 128, &c) && g_slocks == 0);
    assert(c.buffer == (VkBuffer)0xaa && c.offset == 0x100400 && c.alloc_offset == 0x100400);
    assert(c.avail == 4 * NVN_VPOOL_PAGE - 0x400);

    // 3. Bumping pool_gen invalidates TLS cache
    pool_gen++;
    g_slocks = 0;
    assert(vk_mem_resolve(va1, 128, &b) && g_slocks == 1 && !memcmp(&a, &b, sizeof a));

    // 4. With vk_guard_on(), phys/virt are NOT cached in TLS
    g_guard = 1;
    pool_gen++;
    g_slocks = 0;
    assert(vk_mem_resolve(0x10001000, 256, &a) && g_slocks == 1);
    g_slocks = 0;
    assert(vk_mem_resolve(0x10001000, 256, &b) && g_slocks == 1);

    puts("ok");
    return 0;
}
"""


def test_resolve_caches_phys_and_virt_runs_in_tls(tmp_path: Path) -> None:
    cut = srccut.between(SOURCE, "int rec_class(", "int vk_mem_virt_phys(")
    exe = srccut.build(
        tmp_path,
        RESOLVE_HARNESS,
        {"resolve.inc": cut},
        name="resolve_tls",
        flags=("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function"),
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
