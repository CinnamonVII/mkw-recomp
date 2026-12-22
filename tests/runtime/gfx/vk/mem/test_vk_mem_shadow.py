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
