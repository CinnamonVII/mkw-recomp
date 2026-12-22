"""The cross-frame descriptor set cache of runtime/gfx/vk/exec/vk_exec_dcache.c (vk_dcache_get, vk_destroy_note,
vk_exec_draw_cache_log), cut from the real source over a counted rwlock and fake Vulkan pool/set handles:

- a miss takes the exclusive lock, allocates and writes a set, and records its handles in the destruction set.
- a hit with matching descriptors takes only the shared lock (never the exclusive lock) and increments hits atomically.
- vk_destroy_note probes the destruction set under the shared lock: an unrelated handle leaves vk_destroy_gen alone,
  while a live handle bumps it so the next vk_dcache_get flushes and allocates a fresh set.

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_dcache.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/exec/vk_exec_dcache.c"

HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t VkDevice, VkDescriptorPool, VkDescriptorSet, VkDescriptorSetLayout;
typedef enum { VK_SUCCESS = 0, VK_ERROR_OUT_OF_POOL_MEMORY = -1, VK_ERROR_FRAGMENTED_POOL = -2 } VkResult;
typedef enum {
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 1,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 2,
} VkStructureType;
typedef enum {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC = 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 2,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 4,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE = 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 6,
    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER = 7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER = 8,
} VkDescriptorType;
#define VK_NULL_HANDLE 0

typedef struct { VkDescriptorType type; uint32_t count; } VkDescriptorPoolSize;
typedef struct {
    VkStructureType sType;
    uint32_t maxSets, poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;
typedef struct {
    VkStructureType sType;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;
typedef union { uint64_t w[3]; } VkDescSlot;

typedef struct { int unused; } PlatMutex;
#define PLAT_MUTEX_INIT {0}

static int lock_excl, lock_shared, allocs, writes, retires;
static uint64_t next_set = 0x1000, next_pool = 0x2000;
static uint64_t vk_destroy_gen;

static void plat_mutex_lock(PlatMutex *m) { (void)m; lock_excl++; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static void plat_mutex_lock_shared(PlatMutex *m) { (void)m; lock_shared++; }
static void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; }

typedef struct { VkDevice device; } VkCtx;
static VkCtx ctx = {1};
static VkCtx *vk_ctx(void) { return &ctx; }
static void rt_fatal(const char *f, ...) { (void)f; abort(); }
static char last_log[256];
static void rt_log(const char *f, ...) {
    va_list ap;
    va_start(ap, f);
    vsnprintf(last_log, sizeof last_log, f, ap);
    va_end(ap);
}
static void vk_completion_add_post(uint64_t fence, void (*fn)(void *), void *arg) { (void)fence; retires++; fn(arg); }
static void vkDestroyDescriptorPool(VkDevice d, VkDescriptorPool p, const void *a) { (void)d, (void)p, (void)a; }
static VkResult vkCreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo *ci, const void *a,
                                       VkDescriptorPool *out) {
    (void)d, (void)ci, (void)a;
    *out = ++next_pool;
    return VK_SUCCESS;
}
static VkResult vkAllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo *ai, VkDescriptorSet *out) {
    (void)d, (void)ai;
    allocs++;
    *out = ++next_set;
    return VK_SUCCESS;
}

#include "dcache.inc"

static void dummy_write(void *c, VkDescriptorSet s) { (void)c, (void)s; writes++; }

int main(void) {
    VkDescSlot d[2] = {{{0xaaaa, 0xbbbb, 0}}, {{0xcccc, 0xdddd, 0}}};
    VkDescriptorSetLayout sl = 0x42;

    // 1. First lookup: miss (shared probe fails -> exclusive insert)
    VkDescriptorSet s1 = vk_dcache_get(sl, d, 2, 1, dummy_write, NULL);
    assert(s1 != VK_NULL_HANDLE && allocs == 1 && writes == 1 && lock_excl == 1);

    // 2. Second lookup: hit under shared lock only (no exclusive lock)
    int ex_before = lock_excl, sh_before = lock_shared;
    VkDescriptorSet s2 = vk_dcache_get(sl, d, 2, 1, dummy_write, NULL);
    assert(s2 == s1 && lock_excl == ex_before && lock_shared == sh_before + 1 && allocs == 1);

    // 3. Unrelated handle in vk_destroy_note: shared lock only, no generation bump
    ex_before = lock_excl, sh_before = lock_shared;
    uint64_t g0 = vk_destroy_gen;
    vk_destroy_note(0x9999);
    assert(lock_excl == ex_before && lock_shared == sh_before + 1 && vk_destroy_gen == g0);

    // 4. Live handle in vk_destroy_note: shared lock bumps vk_destroy_gen, next lookup flushes and reallocates
    ex_before = lock_excl, sh_before = lock_shared;
    vk_destroy_note(0xaaaa);
    assert(lock_excl == ex_before && lock_shared == sh_before + 1 && vk_destroy_gen == g0 + 1);
    VkDescriptorSet s3 = vk_dcache_get(sl, d, 2, 2, dummy_write, NULL);
    assert(s3 != s1 && allocs == 2 && writes == 2 && retires == 1);

    vk_exec_draw_cache_log();
    assert(strstr(last_log, "3 sets bound, 33.3 % found, 2 made") != NULL);
    // After reset, a second log prints nothing (0 sets bound)
    last_log[0] = 0;
    vk_exec_draw_cache_log();
    assert(last_log[0] == 0);
    puts("ok");
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = srccut.between(SOURCE, "#define DC_SLOTS", "void vk_exec_draw_cache_log(") + srccut.function(
        SOURCE, "void vk_exec_draw_cache_log("
    )
    flags = ("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function")
    return srccut.build(tmp_path_factory.mktemp("vk_exec_dcache"), HARNESS, {"dcache.inc": cut}, flags=flags)


def test_dcache_shared_hit_and_destroy_invalidation(exe: Path) -> None:
    r = srccut.run(exe)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"
