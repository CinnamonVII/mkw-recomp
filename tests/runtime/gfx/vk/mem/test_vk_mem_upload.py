"""Lock order and deferred destruction of runtime/gfx/vk/mem/vk_mem_upload.c, cut from the source with the upload
lock and the sparse binds stubbed to record what ran in which order:

- vk_upload_flush and vk_mem_relieve run the pending sparse binds before taking cmd_lock, and not when this thread
  already holds it: the binds take sp_lock, and slot_get takes cmd_lock under sp_lock (73968b7f: a copy into a tile
  mapped since the last submission was lost; taking them under cmd_lock would invert the order).
- an object destroyed while a submission is recorded waits for that submission, one released idle only for what was
  sent, and vk_mem_defer_fence's submission wins over both and gives back the one before it for a nested caller
  (ddf45bac, #7: a sparse image waits for the submission of its last bind).

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_upload.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_upload.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *VmaAllocation, *VmaAllocator, *VkImageView;
typedef struct { int unused; } VkCtx;
enum { DEAD_IMAGE = 1, DEAD_IMAGE_VMA, DEAD_VIEW, DEAD_BUFFER_VMA, DEAD_CALL };
typedef struct { int kind; uint64_t handle; VmaAllocation alloc; uint64_t seq, tl, fence; VmaAllocator vma; uint64_t use; } Dead;
typedef struct { uint64_t seq; } Batch;
typedef int PlatOnce;
static struct { uint64_t owner; int depth; } cmd_lock;
static PlatOnce cmd_once;
static int open_active;
static Batch open_b;
static uint64_t next_seq = 3, tl_noted;
static Dead *dead;
static int ndead, cap_dead;
static VkCtx ctx;
static char events[64];

static void ev(char c) { size_t n = strlen(events); events[n] = c, events[n + 1] = 0; }
static void cmd_init(void *a) { (void)a; }
static void plat_once(PlatOnce *o, void (*f)(void *), void *a) { if (!*o) *o = 1, f(a); }
static uint64_t plat_thread_id(void) { return 1; }
static void plat_rmutex_lock(void *m) { (void)m; if (!cmd_lock.depth++) cmd_lock.owner = 1; ev('L'); }
static void plat_rmutex_unlock(void *m) { (void)m; if (!--cmd_lock.depth) cmd_lock.owner = 0; ev('U'); }
static void vk_sparse_binds_now(void) { ev('S'); }
static VkCtx *vk_ctx(void) { return &ctx; }
static uint64_t plat_now_ns(void) { return 0; }
static void vk_texture_trim(uint64_t b) { (void)b; }
static int vk_guard_on(void) { return 0; }
static void vk_guard_tie(const char *k, uint64_t h, int x, uint64_t use, uint64_t tl) { (void)k, (void)h, (void)x, (void)use, (void)tl; }
static void vk_mem_grow(void **arr, int *cap, size_t elem) {
    *cap = *cap ? 2 * *cap : 8;
    *arr = realloc(*arr, (size_t)*cap * elem);
}

#include "flush_head.inc"
    (void)wait;
    plat_rmutex_unlock(&cmd_lock);
    return 0;
}
#include "relieve_head.inc"
    (void)n_logged, (void)t0, (void)what;
    plat_rmutex_unlock(&cmd_lock);
}
#include "defer.inc"

int main(int argc, char **argv) {
    const char *s = argv[1];
    if (!strcmp(s, "flush")) {   // from outside, then with cmd_lock already held by this thread
        vk_upload_flush(0);
        printf("%s ", events);
        events[0] = 0;
        plat_rmutex_lock(&cmd_lock), vk_upload_flush(0), plat_rmutex_unlock(&cmd_lock);
        printf("%s\n", events);
    }
    if (!strcmp(s, "relieve")) {
        vk_mem_relieve(1, "t");
        printf("%s ", events);
        events[0] = 0;
        plat_rmutex_lock(&cmd_lock), vk_mem_relieve(1, "t"), plat_rmutex_unlock(&cmd_lock);
        printf("%s\n", events);
    }
    if (!strcmp(s, "defer")) {   // recording submission 5; idle; a fence of 9 set; nested 11 then restored
        vk_mem_recording(5);
        vk_defer_view((void *)0x10);
        vk_mem_defer_idle(1);
        vk_defer_view((void *)0x20);
        uint64_t prev0 = vk_mem_defer_fence(9);
        vk_defer_view((void *)0x30);
        uint64_t prev9 = vk_mem_defer_fence(11);
        vk_mem_defer_fence(prev9);
        vk_defer_view((void *)0x40);
        vk_mem_defer_fence(prev0);
        vk_mem_defer_idle(0);
        vk_defer_view((void *)0x50);
        for (int i = 0; i < ndead; i++) printf("%llu ", (unsigned long long)dead[i].fence);
        printf("%llu %llu %llu\n", (unsigned long long)prev0, (unsigned long long)prev9, (unsigned long long)dead[0].seq);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "flush_head.inc": srccut.between(SOURCE, "uint64_t vk_upload_flush(int wait) {", "    VkCtx *c = vk_ctx();"),
        "relieve_head.inc": srccut.between(SOURCE, "void vk_mem_relieve(", "    int outside = !depth;"),
        "defer.inc": srccut.between(SOURCE, "static _Thread_local VmaAllocator defer_vma;", "int dead_pending(void)")
        + srccut.function(SOURCE, "void vk_defer_view("),
    }
    return srccut.build(tmp_path_factory.mktemp("upload"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def out(exe: Path, case: str) -> list[str]:
    r = srccut.run(exe, case)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_flush_runs_the_sparse_binds_before_its_lock(exe: Path) -> None:
    # outside: binds, lock, unlock; held: lock, lock, unlock, unlock with no binds under it (73968b7f)
    assert out(exe, "flush") == ["SLU", "LLUU"]


def test_relieve_runs_them_as_flush_does(exe: Path) -> None:
    assert out(exe, "relieve") == ["SLU", "LLUU"]


def test_deferred_objects_wait_for_the_right_submission(exe: Path) -> None:
    *fences, prev0, prev9, seq = out(exe, "defer")
    assert fences == ["5", "0", "9", "9", "5"]  # recording, idle, the fence set (#7), restored after a nested one
    assert (prev0, prev9, seq) == ("0", "9", "3")


DRAIN_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *VmaAllocation, *VmaAllocator, *VkBuffer, *VkImage, *VkImageView, *VkFence, *VkDevice, *VkSemaphore;
typedef struct { VkDevice device; VmaAllocator vma; VkSemaphore timeline; } VkCtx;
typedef int VkResult;
#define VK_SUCCESS 0
#define VK_TRUE 1
enum { DEAD_IMAGE = 1, DEAD_IMAGE_VMA, DEAD_VIEW, DEAD_BUFFER_VMA, DEAD_CALL };
typedef struct { VkBuffer buf; VmaAllocation alloc; } Staging;
typedef struct {
    VkFence fence;
    uint64_t seq;
    Staging *stg;
    int nstg, cap;
    uint64_t stg_bytes, texels;
    uint32_t calls;
    int ut;
} Batch;
typedef struct { int kind; uint64_t handle; VmaAllocation alloc; uint64_t seq, tl, fence; VmaAllocator vma; uint64_t use; } Dead;
typedef int PlatOnce;

static struct { int depth; } cmd_lock;
static PlatOnce cmd_once;
static Batch *inflight, *spare;
static int ninflight, nspare, cap_spare;
static uint64_t done_seq;
static Dead *dead;
static int ndead;
static VkCtx ctx = {(VkDevice)1, (VmaAllocator)2, (VkSemaphore)3};
static int destroyed_buf, destroyed_img, destroyed_img_vma, destroyed_view, called_fn;
static int locked_during_destroy;

static void cmd_init(void *a) { (void)a; }
static void plat_once(PlatOnce *o, void (*f)(void *), void *a) { if (!*o) *o = 1, f(a); }
static void plat_rmutex_lock(void *m) { (void)m; cmd_lock.depth++; }
static void plat_rmutex_unlock(void *m) { (void)m; cmd_lock.depth--; }
static VkCtx *vk_ctx(void) { return &ctx; }
static void rt_fatal(const char *m) { puts(m); abort(); }
static void vk_mem_grow(void **arr, int *cap, size_t elem) {
    *cap = *cap ? 2 * *cap : 8;
    *arr = realloc(*arr, (size_t)*cap * elem);
}
static VkResult vkWaitForFences(VkDevice d, uint32_t n, const VkFence *f, int all, uint64_t t) {
    (void)d, (void)n, (void)f, (void)all, (void)t;
    return VK_SUCCESS;
}
static VkResult vkGetFenceStatus(VkDevice d, VkFence f) {
    (void)d;
    return f == (VkFence)(uintptr_t)1 ? VK_SUCCESS : -1;
}
static void vk_uptime_done(int ut, uint64_t seq, uint64_t b, uint64_t t, uint32_t c) {
    (void)ut, (void)seq, (void)b, (void)t, (void)c;
}
static uint64_t vk_sync_part_done(void) { return 10; }
static void vkGetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t *v) { (void)d, (void)s; *v = 20; }
static void vk_guard_dead(const char *k, uint64_t h, int x, uint64_t u) { (void)k, (void)h, (void)x, (void)u; }
static void vmaDestroyBuffer(VmaAllocator a, VkBuffer b, VmaAllocation al) {
    (void)a, (void)b, (void)al;
    if (cmd_lock.depth) locked_during_destroy++;
    destroyed_buf++;
}
static void vkDestroyImage(VkDevice d, VkImage i, const void *al) {
    (void)d, (void)i, (void)al;
    if (cmd_lock.depth) locked_during_destroy++;
    destroyed_img++;
}
static void vmaDestroyImage(VmaAllocator a, VkImage i, VmaAllocation al) {
    (void)a, (void)i, (void)al;
    if (cmd_lock.depth) locked_during_destroy++;
    destroyed_img_vma++;
}
static void vkDestroyImageView(VkDevice d, VkImageView v, const void *al) {
    (void)d, (void)v, (void)al;
    if (cmd_lock.depth) locked_during_destroy++;
    destroyed_view++;
}
static void cb_fn(void *arg) {
    assert(arg == (void *)(uintptr_t)0xCAFE);
    if (cmd_lock.depth) locked_during_destroy++;
    called_fn++;
}

#include "drain.inc"
#include "collect.inc"

int main(void) {
    Staging stgs0[2] = {{(VkBuffer)0x1, (VmaAllocation)0x2}, {(VkBuffer)0x3, (VmaAllocation)0x4}};
    Staging stgs1[1] = {{(VkBuffer)0x5, (VmaAllocation)0x6}};
    Staging stgs_stash[1] = {{(VkBuffer)0x7, (VmaAllocation)0x8}};
    inflight = calloc(3, sizeof *inflight);
    inflight[0] = (Batch){.fence = (VkFence)(uintptr_t)1, .seq = 1, .stg = stgs_stash, .nstg = 1, .cap = 1};
    ninflight = 1;
    // Simulate vk_upload_begin retiring a batch while cmd_lock stays held: stashed in pending_stg
    plat_rmutex_lock(&cmd_lock);
    retire_take(&ctx, 0, NULL);
    plat_rmutex_unlock(&cmd_lock);
    assert(npending_stg == 1 && destroyed_buf == 0 && nspare == 1 && done_seq == 1);

    // Next collect: 1 retired batch (2 staging) + 1 unsignaled batch + 6 dead (1 unready)
    inflight[0] = (Batch){.fence = (VkFence)(uintptr_t)1, .seq = 2, .stg = stgs0, .nstg = 2, .cap = 2};
    inflight[1] = (Batch){.fence = (VkFence)(uintptr_t)2, .seq = 3, .stg = stgs1, .nstg = 1, .cap = 1};
    ninflight = 2;
    dead = calloc(6, sizeof *dead);
    dead[0] = (Dead){DEAD_IMAGE, 0x10, NULL, 2, 10, 20, NULL, 0};
    dead[1] = (Dead){DEAD_IMAGE_VMA, 0x11, (VmaAllocation)0x21, 2, 10, 20, NULL, 0};
    dead[2] = (Dead){DEAD_VIEW, 0x12, NULL, 2, 10, 20, NULL, 0};
    dead[3] = (Dead){DEAD_BUFFER_VMA, 0x13, (VmaAllocation)0x23, 2, 10, 20, NULL, 0};
    dead[4] = (Dead){DEAD_CALL, (uint64_t)(uintptr_t)cb_fn, (VmaAllocation)(uintptr_t)0xCAFE, 2, 10, 20, NULL, 0};
    dead[5] = (Dead){DEAD_VIEW, 0x14, NULL, 2, 10, 21, NULL, 0};   // unready: fence 21 > fdone 20
    ndead = 6;

    vk_mem_collect();
    assert(locked_during_destroy == 0);
    assert(destroyed_buf == 4);       // 1 stashed + 2 retired staging + 1 DEAD_BUFFER_VMA
    assert(destroyed_img == 1);
    assert(destroyed_img_vma == 1);
    assert(destroyed_view == 1);
    assert(called_fn == 1);
    assert(nspare == 2 && ninflight == 1 && done_seq == 2);
    assert(ndead == 1 && dead[0].handle == 0x14);
    assert(npending_stg == 0 && cmd_lock.depth == 0);
    free(inflight), free(spare), free(dead), free(pending_stg);
    puts("ok");
    return 0;
}
"""


def test_collect_destroys_staging_and_dead_outside_cmd_lock(tmp_path: Path) -> None:
    cuts = {
        "drain.inc": srccut.between(SOURCE, "typedef struct { Staging *p;", "VkCommandBuffer vk_upload_begin("),
        "collect.inc": srccut.function(SOURCE, "void vk_mem_collect("),
    }
    exe = srccut.build(tmp_path, DRAIN_HARNESS, cuts, name="drain", flags=("-std=gnu11", "-Wall", "-Werror"))
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr


FLUSH_POLICY_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *VmaAllocation, *VmaAllocator, *VkBuffer, *VkImage, *VkImageView, *VkFence, *VkDevice, *VkSemaphore;
typedef void *VkCommandBuffer, *VkQueue;
typedef uint32_t VkPipelineStageFlags;
typedef int VkResult;
#define VK_SUCCESS 0
#define VK_TRUE 1
#define VK_ERROR_DEVICE_LOST (-4)
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO 1000207003
#define VK_PIPELINE_STAGE_ALL_COMMANDS_BIT 0x10000
#define VK_WHOLE_SIZE (~0ull)
enum { DEAD_IMAGE = 1, DEAD_IMAGE_VMA, DEAD_VIEW, DEAD_BUFFER_VMA, DEAD_CALL };
typedef struct { VkBuffer buf; VmaAllocation alloc; } Staging;
typedef struct {
    VkCommandBuffer cb;
    VkFence fence;
    uint64_t seq;
    Staging *stg;
    int nstg, cap;
    uint64_t stg_bytes, texels;
    uint32_t calls;
    int ut;
    uint32_t crumb;
} Batch;
typedef struct { int kind; uint64_t handle; VmaAllocation alloc; uint64_t seq, tl, fence; VmaAllocator vma; uint64_t use; } Dead;
typedef struct { VkDevice device; VmaAllocator vma; VkSemaphore timeline; VkQueue gfx_queue; } VkCtx;
typedef int PlatOnce;
typedef struct { int sType; const void *pNext; uint32_t waitSemaphoreCount; const VkSemaphore *pWaitSemaphores; const VkPipelineStageFlags *pWaitDstStageMask; uint32_t commandBufferCount; const VkCommandBuffer *pCommandBuffers; uint32_t signalSemaphoreCount; const VkSemaphore *pSignalSemaphores; } VkSubmitInfo;
typedef struct { int sType; uint32_t waitSemaphoreValueCount; const uint64_t *pWaitSemaphoreValues; uint32_t signalSemaphoreValueCount; const uint64_t *pSignalSemaphoreValues; } VkTimelineSemaphoreSubmitInfo;
typedef struct { VkSemaphore wsem, ssem; uint64_t wait, signal; } VkSparseOrder;
#define VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO 1000207003
#define VK_CRUMB_UPLOAD 0

static struct { uint64_t owner; int depth; } cmd_lock;
static PlatOnce cmd_once;
static Batch open_b;
static int open_active, fence_waiters;
static volatile int32_t open_flag;
static Batch *inflight, *spare;
static int ninflight, cap_inflight, nspare, cap_spare;
static uint64_t next_seq = 1, done_seq;
static Dead *dead;
static int ndead;
static VkCtx ctx = {(VkDevice)1, (VmaAllocator)2, (VkSemaphore)3, (VkQueue)4};
static int destroyed_buf, destroyed_img, locked_during_destroy;

static void cmd_init(void *a) { (void)a; }
static void plat_once(PlatOnce *o, void (*f)(void *), void *a) { if (!*o) *o = 1, f(a); }
static uint64_t plat_thread_id(void) { return 1; }
static void plat_rmutex_lock(void *m) { (void)m; cmd_lock.depth++; }
static void plat_rmutex_unlock(void *m) { (void)m; cmd_lock.depth--; }
static void vk_sparse_binds_now(void) {}
static VkCtx *vk_ctx(void) { return &ctx; }
static void vk_texpre_reads_wait(void) {}
static void vmaFlushAllocation(VmaAllocator a, VmaAllocation al, uint64_t o, uint64_t s) { (void)a, (void)al, (void)o, (void)s; }
static void vk_uptime_end(VkCommandBuffer cb, int ut) { (void)cb, (void)ut; }
static void vk_crumb_end(VkCommandBuffer cb, int k, uint32_t c) { (void)cb, (void)k, (void)c; }
static void vkEndCommandBuffer(VkCommandBuffer cb) { (void)cb; }
static void vk_queue_lock(void) {}
static void vk_queue_unlock(void) {}
static VkSparseOrder vk_sparse_order(uint64_t f, int b) { (void)f, (void)b; return (VkSparseOrder){0}; }
static VkResult vkQueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) { (void)q, (void)n, (void)si, (void)f; return VK_SUCCESS; }
static void vk_exec_recent_log(void) {}
static void rt_fatal(const char *m, ...) { puts(m); abort(); }
static void vk_mem_grow(void **arr, int *cap, size_t elem) { *cap = *cap ? 2 * *cap : 8; *arr = realloc(*arr, (size_t)*cap * elem); }
static VkResult vkWaitForFences(VkDevice d, uint32_t n, const VkFence *f, int all, uint64_t t) { (void)d, (void)n, (void)f, (void)all, (void)t; return VK_SUCCESS; }
static VkResult vkGetFenceStatus(VkDevice d, VkFence f) { (void)d; return f == (VkFence)(uintptr_t)1 ? VK_SUCCESS : -1; }
static void vk_uptime_done(int ut, uint64_t seq, uint64_t b, uint64_t t, uint32_t c) { (void)ut, (void)seq, (void)b, (void)t, (void)c; }
static uint64_t vk_sync_part_done(void) { return 10; }
static void vkGetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t *v) { (void)d, (void)s; *v = 20; }
static void vk_guard_dead(const char *k, uint64_t h, int x, uint64_t u) { (void)k, (void)h, (void)x, (void)u; }
static void vmaDestroyBuffer(VmaAllocator a, VkBuffer b, VmaAllocation al) {
    (void)a, (void)b, (void)al;
    if (cmd_lock.depth) locked_during_destroy++;
    destroyed_buf++;
}
static void vkDestroyImage(VkDevice d, VkImage i, const void *al) {
    (void)d, (void)i, (void)al;
    if (cmd_lock.depth) locked_during_destroy++;
    destroyed_img++;
}
static void vmaDestroyImage(VmaAllocator a, VkImage i, VmaAllocation al) { (void)a, (void)i, (void)al; }
static void vkDestroyImageView(VkDevice d, VkImageView v, const void *al) { (void)d, (void)v, (void)al; }

#include "drain.inc"
#include "flush.inc"

int main(void) {
    Staging s0[1] = {{(VkBuffer)1, (VmaAllocation)1}}, s1[1] = {{(VkBuffer)2, (VmaAllocation)2}};
    Staging s2[1] = {{(VkBuffer)3, (VmaAllocation)3}}, s3[1] = {{(VkBuffer)4, (VmaAllocation)4}};
    inflight = calloc(4, sizeof *inflight);
    cap_inflight = 4;
    inflight[0] = (Batch){.fence = (VkFence)(uintptr_t)1, .seq = 1, .stg = s0, .nstg = 1, .cap = 1};
    ninflight = 1;
    dead = calloc(2, sizeof *dead);
    dead[0] = (Dead){DEAD_IMAGE, 0x10, NULL, 1, 10, 20, NULL, 0};
    dead[1] = (Dead){DEAD_IMAGE, 0x11, NULL, 1, 10, 20, NULL, 0};
    ndead = 2;

    // 1. Non-waiting flush with ninflight < 4: leaves both staging and dead untouched
    vk_upload_flush(0);
    assert(ndead == 2 && destroyed_img == 0 && destroyed_buf == 0 && ninflight == 1);

    // 2. Non-waiting flush with ninflight == 4 (first 2 signaled): retires staging only, outside cmd_lock
    inflight[1] = (Batch){.fence = (VkFence)(uintptr_t)1, .seq = 2, .stg = s1, .nstg = 1, .cap = 1};
    inflight[2] = (Batch){.fence = (VkFence)(uintptr_t)2, .seq = 3, .stg = s2, .nstg = 1, .cap = 1};
    inflight[3] = (Batch){.fence = (VkFence)(uintptr_t)2, .seq = 4, .stg = s3, .nstg = 1, .cap = 1};
    ninflight = 4;
    vk_upload_flush(0);
    assert(locked_during_destroy == 0);
    assert(destroyed_buf == 2 && ninflight == 2 && done_seq == 2);
    assert(ndead == 2 && destroyed_img == 0);

    // 3. Waiting flush drains ready dead[] items too, outside cmd_lock
    next_seq = 2;
    vk_upload_flush(1);
    assert(locked_during_destroy == 0);
    assert(ndead == 0 && destroyed_img == 2 && fence_waiters == 0);

    // 4. vk_upload_flush_if_open skips when closed, flushes non-blocking and clears open_flag when open
    open_flag = 0;
    assert(vk_upload_flush_if_open() == 0);
    open_flag = 1;
    assert(vk_upload_flush_if_open() == 1);

    free(inflight), free(spare), free(dead);
    puts("ok");
    return 0;
}
"""


def test_nonwaiting_flush_leaves_dead_for_completion_and_retires_burst_staging(tmp_path: Path) -> None:
    cuts = {
        "drain.inc": srccut.between(SOURCE, "typedef struct { Staging *p;", "VkCommandBuffer vk_upload_begin("),
        "flush.inc": srccut.function(SOURCE, "uint64_t vk_upload_flush(")
        + srccut.function(SOURCE, "int vk_upload_flush_if_open("),
    }
    exe = srccut.build(
        tmp_path, FLUSH_POLICY_HARNESS, cuts, name="flush_policy", flags=("-std=gnu11", "-Wall", "-Werror")
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
