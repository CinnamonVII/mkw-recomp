"""A pool's shadow copy (runtime/gfx/vk/mem/vk_mem_shadow.c shadow_pool), cut from the source with VMA, the locks and
the memory report stubbed to record what they were asked:

- the shadow covers the pool's whole pages, holds the guest's bytes and is flushed after that first copy: on a GPU
  whose only cached type is non-coherent (ANV on Meteor Lake) the GPU otherwise reads stale bytes (9748e4f8, #283,
  #289).
- a failed shadow allocation asks for the VRAM report later, three times at most, instead of writing it there:
  lazy_back holds pool_lock and the report takes tex_lock (7fd358ec: a run froze at frame 1188).

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_shadow.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_shadow.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// a fix undone (tools/tests/undo_fix.py) leaves its stub unused
#pragma GCC diagnostic ignored "-Wunused-function"

typedef int VkResult;
typedef void *VkBuffer, *VmaAllocation, *VmaAllocator;
#define VK_SUCCESS 0
#define VK_NULL_HANDLE NULL
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_SHARING_MODE_EXCLUSIVE 0
#define VMA_ALLOCATION_CREATE_MAPPED_BIT 4u
typedef struct { int sType; uint64_t size; uint32_t usage; int sharingMode; } VkBufferCreateInfo;
typedef struct { uint32_t flags, requiredFlags, preferredFlags; } VmaAllocationCreateInfo;
typedef struct { void *pMappedData; } VmaAllocationInfo;
typedef struct { VmaAllocator vma; } VkCtx;
typedef struct { uint64_t import_lo, import_hi, sgen; uint32_t flags; VkBuffer buf; VmaAllocation salloc; uint8_t *smap; } PoolRec;
typedef int PlatMutex;

static int fail, logs_now, logs_later, flushed_ok;
static uint64_t flush_lo, flush_hi;
static uint8_t shadow_mem[4 * 4096];
static PlatMutex gen_lock, shadow_lock;
static uint64_t gen_now = 7;
int64_t s_live_n, s_live_bytes;   // not static: s_live_n is only counted
static int32_t n_imports;

static void rt_log(const char *fmt, ...) { (void)fmt; }
static uint32_t pool_usage(VkCtx *c) { (void)c; return 0; }
static void shadow_alloc_flags(VkCtx *c, VmaAllocationCreateInfo *ai) { (void)c, (void)ai; }
static VkResult vmaCreateBuffer(VmaAllocator a, const VkBufferCreateInfo *bi, const VmaAllocationCreateInfo *ai,
                                VkBuffer *buf, VmaAllocation *al, VmaAllocationInfo *info) {
    (void)a, (void)ai;
    if (fail || bi->size > sizeof shadow_mem) return -2;
    *buf = (VkBuffer)1, *al = (VmaAllocation)1, info->pMappedData = shadow_mem;
    return VK_SUCCESS;
}
static void shadow_alloc_note(VkCtx *c, PoolRec *r) { (void)c, (void)r; }
static void gen_lock_x(void) {}
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static void vk_pool_diag_note(uint32_t f, int k, uint64_t n) { (void)f, (void)k, (void)n; }
static void plat_inc32(int32_t *v) { ++*v; }
static void vram_log(int x) { (void)x; logs_now++; }
static void vram_log_later(void) { logs_later++; }

static _Alignas(4096) uint8_t guest[3 * 4096];
static void shadow_flush(PoolRec *r, uint64_t lo, uint64_t hi) {
    flush_lo = lo, flush_hi = hi;
    flushed_ok = !memcmp(r->smap, (const void *)(uintptr_t)r->import_lo, (size_t)(hi - lo));   // after the copy
}

#include "shadow_pool.inc"

int main(int argc, char **argv) {
    for (int i = 0; i < (int)sizeof guest; i++) guest[i] = (uint8_t)(i * 7 + 1);
    VkCtx c = {0};
    PoolRec r = {0};
    uint64_t addr = (uint64_t)(uintptr_t)guest + 0x100;
    if (!strcmp(argv[1], "ok")) {   // a pool of 0x1000 bytes from 0x100 into the first page: two whole pages
        int ok = shadow_pool(&c, &r, addr, 0x1000);
        printf("%d %llx %llx %d %llu %d %lld\n", ok, (unsigned long long)(r.import_lo - (uintptr_t)guest),
               (unsigned long long)(r.import_hi - (uintptr_t)guest), flushed_ok && flush_lo == r.import_lo &&
               flush_hi == r.import_hi, (unsigned long long)r.sgen, n_imports, (long long)s_live_bytes);
    }
    if (!strcmp(argv[1], "fail")) {   // five failed allocations
        fail = 1;
        int ok = 0;
        for (int i = 0; i < 5; i++) ok |= shadow_pool(&c, &r, addr, 0x1000);
        printf("%d %d %d %d\n", ok, r.buf == VK_NULL_HANDLE, logs_later, logs_now);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {"shadow_pool.inc": srccut.function(SOURCE, "int shadow_pool(")}
    return srccut.build(tmp_path_factory.mktemp("shadow"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def out(exe: Path, case: str) -> list[str]:
    r = srccut.run(exe, case)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_the_shadow_holds_whole_pages_and_is_flushed_after_its_copy(exe: Path) -> None:
    ok, lo, hi, flushed, gen, imports, live = out(exe, "ok")
    assert (ok, lo, hi) == ("1", "0", "2000")
    assert flushed == "1"  # 9748e4f8: non-coherent memory sees the copy
    assert (gen, imports, live) == ("7", "1", str(0x2000))


def test_a_failed_allocation_asks_for_the_report_later(exe: Path) -> None:
    assert out(exe, "fail") == ["0", "1", "3", "0"]  # 7fd358ec: not under pool_lock


SPAN_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GEN_PAGE_SHIFT 12
#define GEN_CHUNK_SHIFT 28
#define GEN_PER_CHUNK (1u << (GEN_CHUNK_SHIFT - GEN_PAGE_SHIFT))
#define REG_SHIFT 21
#define HOT_SYNCS 32

typedef struct { uint64_t import_lo, import_hi; uint8_t shist, shot; } PoolRec;

static uint32_t gen_now;
static uint64_t ww_pages, s_hot_syncs, s_hot_pages;
static int ww_peek;
static uint32_t *gen_chunk[4];
static uint32_t chunk0[GEN_PER_CHUNK];
static uint32_t reg_max[256];
static int q_count;
static uint64_t q_lo[8], q_hi[8];
static int q_peek[8];
static uint64_t stamp_addr;
static int fail_range;

static void rt_fatal(const char *m) { puts(m); abort(); }
static int shadow_query(uint64_t lo, uint64_t hi, uint32_t g) {
    assert(q_count < 8);
    q_lo[q_count] = lo, q_hi[q_count] = hi, q_peek[q_count] = ww_peek;
    q_count++;
    if (fail_range && hi - lo > (16ull << 10)) return 0;   // simulate unwatched byte in the gap
    if (stamp_addr >= lo && stamp_addr < hi) {
        chunk0[(stamp_addr >> GEN_PAGE_SHIFT) & (GEN_PER_CHUNK - 1)] = g;
        reg_max[stamp_addr >> REG_SHIFT] = g;
        ww_pages++;
    }
    return 1;
}

#include "span.inc"

static void reset(void) {
    memset(chunk0, 0, sizeof chunk0);
    memset(reg_max, 0, sizeof reg_max);
    gen_chunk[0] = chunk0;
    q_count = 0, ww_pages = 0, s_hot_syncs = 0, s_hot_pages = 0, ww_peek = 0, stamp_addr = 0, fail_range = 0;
}

int main(void) {
    // 1. Two cold neighbors (4 KiB gap <= 64 KiB) merge; far pool (>64 KiB gap) and hot neighbor stay separate.
    reset();
    PoolRec p0 = {.import_lo = 0x10000, .import_hi = 0x12000};
    PoolRec p1 = {.import_lo = 0x13000, .import_hi = 0x15000};   // 4 KiB gap from p0 -> merged
    PoolRec p2 = {.import_lo = 0x16000, .import_hi = 0x18000, .shot = 5};   // hot -> separate from cold span
    PoolRec p3 = {.import_lo = 0x40000, .import_hi = 0x42000};   // far gap (> 64 KiB) -> separate
    PoolRec *rs[4] = {&p3, &p1, &p2, &p0};   // unsorted input
    uint8_t trk[4] = {0};
    stamp_addr = 0x13000;   // only p1 is written
    shadow_query_pools(rs, trk, 4, 1);
    assert(q_count == 3);
    assert(q_lo[0] == 0x10000 && q_hi[0] == 0x15000 && q_peek[0] == 0);   // p0+p1 merged
    assert(q_lo[1] == 0x16000 && q_hi[1] == 0x18000 && q_peek[1] == 1);   // p2 hot
    assert(q_lo[2] == 0x40000 && q_hi[2] == 0x42000 && q_peek[2] == 0);   // p3 far
    assert(trk[0] && trk[1] && trk[2] && trk[3]);
    assert(p0.shist == 0 && p1.shist == 1 && p3.shist == 0 && p2.shot == 4 && s_hot_syncs == 1);

    // 1b. Two hot (peek) pools separated by 192 KiB (<= 256 KiB) merge; two cold pools with 192 KiB gap do NOT.
    reset();
    PoolRec h0 = {.import_lo = 0x10000, .import_hi = 0x12000, .shot = 5};
    PoolRec h1 = {.import_lo = 0x42000, .import_hi = 0x44000, .shot = 5};
    PoolRec *hrs[2] = {&h0, &h1};
    uint8_t htrk[2] = {0};
    shadow_query_pools(hrs, htrk, 2, 1);
    assert(q_count == 1 && q_lo[0] == 0x10000 && q_hi[0] == 0x44000 && q_peek[0] == 1);
    reset();
    PoolRec c0 = {.import_lo = 0x10000, .import_hi = 0x12000};
    PoolRec c1 = {.import_lo = 0x42000, .import_hi = 0x44000};
    PoolRec *crs[2] = {&c0, &c1};
    uint8_t ctrk[2] = {0};
    shadow_query_pools(crs, ctrk, 2, 1);
    assert(q_count == 2);

    // 2. Untracked gap triggers per-pool fallback so each pool gets its own query
    reset();
    p0 = (PoolRec){.import_lo = 0x10000, .import_hi = 0x12000};
    p1 = (PoolRec){.import_lo = 0x14000, .import_hi = 0x16000};
    PoolRec *fb[2] = {&p0, &p1};
    uint8_t ftrk[2] = {0};
    fail_range = 1;
    stamp_addr = 0x10000;
    shadow_query_pools(fb, ftrk, 2, 1);
    assert(q_count == 3);   // 1 failed merged span + 2 individual retries
    assert(q_lo[1] == 0x10000 && q_hi[1] == 0x12000);
    assert(q_lo[2] == 0x14000 && q_hi[2] == 0x16000);
    assert(ftrk[0] == 1 && ftrk[1] == 1);
    assert(p0.shist == 1 && p1.shist == 0);

    puts("ok");
    return 0;
}
"""


def test_shadow_query_pools_merges_neighbor_spans(tmp_path: Path) -> None:
    cut = srccut.between(SOURCE, "#define SHADOW_SPAN_GAP", "// shadow_lock held: syncs rs[0..n)")
    exe = srccut.build(tmp_path, SPAN_HARNESS, {"span.inc": cut}, name="span", flags=("-std=gnu11", "-Wall", "-Werror"))
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr


EARLY_YIELD_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

typedef struct { uint64_t ssub; int stouched; } PoolRec;
typedef struct { uint64_t lo, hi, part, fence; int merge, btried; PoolRec *pool; void *mbase; uint8_t eother; } SRange;

static int any_mode = 1;
static uint64_t s_part = 1, spend_gen = 5, bases_spend_gen = 0;
static int nspend, n_want, n_early_base, s_early_bases;
static volatile int32_t sync_wants;
static SRange spend[4];
static int take_calls;

static int rt_knob(const char *k, const char *d) { (void)k, (void)d; return 1; }
#define RT_KNOB_ON(x) ((x) != 0)
static void rt_log(const char *fmt, ...) { (void)fmt; }
static void spend_bloom_add(uint64_t b[4], uint64_t lo, uint64_t hi) { (void)b, (void)lo, (void)hi; }
static int spend_bloom_any(const uint64_t b[4], uint64_t lo, uint64_t hi) { (void)b, (void)lo, (void)hi; return 0; }
static void take_base(int i) {
    take_calls++;
    spend[i].btried = 1;
    spend[i].mbase = (void *)1;
    n_want--;
}

#include "early_bases.inc"

int main(void) {
    PoolRec p = {0};
    for (int i = 0; i < 3; i++)
        spend[i] = (SRange){.lo = (uint64_t)i * 4096, .hi = (uint64_t)(i + 1) * 4096, .part = 1, .merge = 1, .pool = &p};
    nspend = 3, n_want = 3;

    // Completes all pending bases on the early thread so the replay sync is not stalled with hundreds of MiB.
    early_bases();
    assert(take_calls == 3 && n_want == 0 && n_early_base == 3 && s_early_bases == 3 && bases_spend_gen == spend_gen);

    // Yields immediately without advancing bases_spend_gen when vk replay wants shadow_lock.
    take_calls = 0, n_early_base = 0, s_early_bases = 0, n_want = 3, bases_spend_gen = 0;
    for (int i = 0; i < 3; i++) spend[i].btried = 0, spend[i].mbase = NULL;
    sync_wants = 1;
    early_bases();
    assert(take_calls == 0 && n_want == 3 && bases_spend_gen == 0);
    sync_wants = 0;
    early_bases();
    assert(take_calls == 3 && n_want == 0 && bases_spend_gen == spend_gen);

    puts("ok");
    return 0;
}
"""


def test_early_bases_completes_all_pending_ranges(tmp_path: Path) -> None:
    cut = srccut.function(SOURCE, "static void early_bases(")
    exe = srccut.build(
        tmp_path,
        EARLY_YIELD_HARNESS,
        {"early_bases.inc": cut},
        name="early_complete",
        flags=("-std=gnu11", "-Wall", "-Werror"),
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
