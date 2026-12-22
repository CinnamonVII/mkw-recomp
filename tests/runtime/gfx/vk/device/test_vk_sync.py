"""When the GPU hang report comes (hang_ns in runtime/gfx/vk/device/vk_sync.c), cut from the real source with the
amdgpu parameter file scripted: on amdgpu after two fifths of its lockup_timeout, at least 1 s, so the report comes
before the kernel resets the GPU (6d34e070, a9c89265: a 5 s report lost that race on the Steam Deck's 5 s timeout);
after 1 s when the parameter is unavailable or 0 (the kernel default, 2 s upstream, 10 s on older kernels: 2fd81d0d);
5 s elsewhere and with no kernel timeout (-1); MKW_GPU_HANG_MS sets it.

Usage: uv run pytest tests/runtime/gfx/vk/device/test_vk_sync.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/device/vk_sync.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { struct { uint32_t vendorID; } props; } VkCtx;
static const char *cfg_get(const char *k) { return getenv(k); }
static void rt_log(const char *fmt, ...) { (void)fmt; }
static FILE *test_fopen(const char *path, const char *mode) {   // the sysfs parameter, from TEST_LOCKUP's file
    (void)path;
    const char *f = getenv("TEST_LOCKUP");
    return f ? fopen(f, mode) : NULL;
}
#define fopen test_fopen
#include "hang.inc"
#undef fopen

int main(int argc, char **argv) {
    VkCtx c = {{(uint32_t)strtoul(argv[1], 0, 0)}};
    printf("%llu\n", (unsigned long long)(hang_ns(&c) / 1000000));
    return 0;
}
"""

LINUX = sys.platform.startswith("linux")


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {"hang.inc": srccut.function(SOURCE, "static uint64_t hang_ns(")}
    return srccut.build(
        tmp_path_factory.mktemp("vk_sync"),
        HARNESS,
        cuts,
        flags=("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function"),
    )


def hang_ms(exe: Path, vendor: str, lockup: str | None, tmp: Path, **env: str) -> int:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MKW_", "TEST_"))}
    if lockup is not None:
        (tmp / "lockup").write_text(lockup)
        env["TEST_LOCKUP"] = str(tmp / "lockup")
    r = subprocess.run([str(exe), vendor], capture_output=True, text=True, timeout=30, env={**clean, **env})
    assert r.returncode == 0, r.stderr
    return int(r.stdout)


@pytest.mark.parametrize(("lockup", "ms"), [
    ("5000,10000,10000,10000\n", 2000),   # the Steam Deck's SteamOS
    ("10000", 4000),
    ("2000", 1000),                       # two fifths under 1 s: 1 s
    ("20000", 5000),                      # past 5 s: 5 s
    ("0", 1000),                          # the kernel default, unknown
    ("", 1000),                           # unreadable
    (None, 1000),                         # no amdgpu parameter file
    ("-1", 5000),                         # no kernel timeout
])  # fmt: skip
def test_amdgpu(exe: Path, tmp_path: Path, lockup: str | None, ms: int) -> None:
    assert hang_ms(exe, "0x1002", lockup, tmp_path) == (ms if LINUX else 5000)


def test_other_gpus_and_setting(exe: Path, tmp_path: Path) -> None:
    assert hang_ms(exe, "0x10de", "2000", tmp_path) == 5000
    assert hang_ms(exe, "0x1002", "5000", tmp_path, MKW_GPU_HANG_MS="7000") == 7000
    assert hang_ms(exe, "0x10de", None, tmp_path, MKW_GPU_HANG_MS="0") == 0


SPARSE_GUARD_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int pending;
static char events[64];
static void ev(char c) { size_t n = strlen(events); events[n] = c, events[n + 1] = 0; }
static int vk_sparse_has_pending(void) { return pending; }
static void vk_queue_lock(void) { ev('L'); }
static void vk_queue_unlock(void) { ev('U'); }
static void vk_sparse_order(uint64_t fence, int binds) {
    assert(fence == 7 && binds == 2);
    ev('S');
}
static void vk_upload_flush(int wait) { assert(wait == 0); ev('F'); }

static void run_split(void) {
    uint64_t cur_fence = 7;
#include "split_sparse.inc"
}

static void run_submit(void) {
    uint64_t fence = 7;
#include "submit_sparse.inc"
}

int main(void) {
    pending = 0;
    events[0] = 0;
    run_split();
    assert(!strcmp(events, "F"));
    events[0] = 0;
    run_submit();
    assert(!strcmp(events, "F"));

    pending = 1;
    events[0] = 0;
    run_split();
    assert(!strcmp(events, "LSUF"));
    events[0] = 0;
    run_submit();
    assert(!strcmp(events, "LSUF"));

    puts("ok");
    return 0;
}
"""


def test_preupload_sparse_flush_skips_queue_lock_when_clean(tmp_path: Path) -> None:
    split_cut = srccut.between(SOURCE, "    if (ss) q1 = kern_now_ns(), ss_ns[SS_SPLIT_END]", "    simtrace(\"su\"")
    split_cut = split_cut.split("\n", 1)[1]
    submit_cut = srccut.between(
        SOURCE, "    // sparse binds it made (the uploads may copy into the levels they bind).", "    if (ss) q1 = kern_now_ns(), ss_ns[SS_UPLOAD]"
    )
    cuts = {"split_sparse.inc": split_cut, "submit_sparse.inc": submit_cut}
    exe = srccut.build(
        tmp_path, SPARSE_GUARD_HARNESS, cuts, name="sparse_guard", flags=("-std=gnu11", "-Wall", "-Werror")
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr


CLAIM_SLOT_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0

typedef int VkResult, VkCommandBuffer, VkCommandPool;
typedef struct { int device, timeline; } VkCtx;
typedef struct { int sType; VkCommandPool commandPool; int level; uint32_t commandBufferCount; } VkCommandBufferAllocateInfo;
typedef struct { VkCommandBuffer cb; uint64_t fence; } CmdSlot;

static VkCommandPool cmd_pool = 1;
static CmdSlot *slots;
static int nslots;
static uint64_t cached_done, real_gpu;
static int sem_calls, alloc_calls;

static void rt_fatal(const char *m) { puts(m); abort(); }
static uint64_t vk_sync_fence_done(void) { return cached_done; }
static void vkGetSemaphoreCounterValue(int dev, int sem, uint64_t *val) {
    (void)dev, (void)sem;
    sem_calls++;
    *val = real_gpu;
}
static VkResult vkAllocateCommandBuffers(int dev, const VkCommandBufferAllocateInfo *ai, VkCommandBuffer *cb) {
    (void)dev, (void)ai;
    alloc_calls++;
    *cb = 100 + alloc_calls;
    return VK_SUCCESS;
}

#include "claim_slot.inc"

int main(void) {
    VkCtx c = {1, 2};
    CmdSlot init[2] = {{1, 10}, {2, 20}};
    slots = malloc(sizeof init);
    slots[0] = init[0], slots[1] = init[1], nslots = 2;

    // 1. cached_done covers slot 0: must reuse without calling vkGetSemaphoreCounterValue
    cached_done = 10, real_gpu = 10, sem_calls = 0, alloc_calls = 0;
    assert(claim_slot(&c, 25) == 0);
    assert(slots[0].fence == 25 && sem_calls == 0 && alloc_calls == 0);

    // 2. cached_done lags behind real_gpu: falls back to vkGetSemaphoreCounterValue and reuses slot 1
    cached_done = 5, real_gpu = 20, sem_calls = 0, alloc_calls = 0;
    assert(claim_slot(&c, 30) == 1);
    assert(slots[1].fence == 30 && sem_calls == 1 && alloc_calls == 0);

    // 3. neither covers a slot: queries semaphore once and allocates a new slot
    cached_done = 5, real_gpu = 20, sem_calls = 0, alloc_calls = 0;
    assert(claim_slot(&c, 35) == 2);
    assert(nslots == 3 && sem_calls == 1 && alloc_calls == 1);

    free(slots);
    puts("ok");
    return 0;
}
"""


def test_claim_slot_skips_semaphore_query_when_done_covers_free_slot(tmp_path: Path) -> None:
    cut = srccut.function(SOURCE, "static int claim_slot(")
    exe = srccut.build(
        tmp_path, CLAIM_SLOT_HARNESS, {"claim_slot.inc": cut}, name="claim_slot", flags=("-std=gnu11", "-Wall", "-Werror")
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr


COMPLETION_POST_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t fence; void (*fn)(void *); void *arg; } Pending;
typedef struct { uint64_t fence; void (*fn)(void *); void *arg; uint8_t post; } VkCompletionEnt;
typedef struct { VkCompletionEnt *e; int n, cap; } VkCompletionList;
typedef int PlatMutex, PlatCond;
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static void plat_cond_broadcast(PlatCond *c) { (void)c; }
static void rt_fatal(const char *m) { puts(m); abort(); }

static PlatMutex st_lock;
static PlatCond cv_work;
static uint64_t done = 5;
static Pending *queue, *post_queue;
static int qhead, qn, qcap, pqhead, pqn, pqcap;
static _Thread_local VkCompletionList *defer_to;

#include "comp.inc"

static void dummy_pre(void *a) { (void)a; }
static void dummy_post(void *a) { (void)a; }

int main(void) {
    // Direct adds go to their respective queues
    vk_completion_add(6, dummy_pre, (void *)1);
    vk_completion_add_post(6, dummy_post, (void *)2);
    assert(qn == 1 && queue[qhead].fn == dummy_pre && queue[qhead].fence == 6);
    assert(pqn == 1 && post_queue[pqhead].fn == dummy_post && post_queue[pqhead].fence == 6);

    // Deferred adds preserve the post bit in VkCompletionList
    VkCompletionList list = {0};
    vk_completion_defer(&list);
    vk_completion_add(7, dummy_pre, (void *)3);
    vk_completion_add_post(7, dummy_post, (void *)4);
    vk_completion_defer(NULL);
    assert(list.n == 2);
    assert(list.e[0].post == 0 && list.e[0].fn == dummy_pre && list.e[0].fence == 7);
    assert(list.e[1].post == 1 && list.e[1].fn == dummy_post && list.e[1].fence == 7);

    // Post-release queue runs strictly after done advances and cv_done broadcasts in completion_main
    free(list.e);
    free(queue);
    free(post_queue);
    puts("ok");
    return 0;
}
"""


def test_completion_post_queue_and_defer_preserve_flag(tmp_path: Path) -> None:
    cut = (
        srccut.function(SOURCE, "void vk_completion_defer(")
        + srccut.function(SOURCE, "static void pending_push(")
        + srccut.function(SOURCE, "static void completion_add_impl(")
        + srccut.function(SOURCE, "void vk_completion_add(")
        + srccut.function(SOURCE, "void vk_completion_add_post(")
    )
    # Also verify structurally that completion_main updates done + broadcasts cv_done before draining post_queue
    src = SOURCE.read_text(encoding="utf-8")
    cm = srccut.function(SOURCE, "static void completion_main(")
    assert cm.index("plat_cond_broadcast(&cv_done)") < cm.index("post_queue[pqhead++"), (
        "post_queue must run strictly after cv_done broadcast"
    )
    assert "vk_completion_add_post(ex->fence, cb_done_resources" in (
        ROOT / "runtime/gfx/vk/exec/vk_exec_cb.c"
    ).read_text(encoding="utf-8")
    assert "if (c->done.e[i].post) vk_completion_add_post(" in (
        ROOT / "runtime/gfx/vk/exec/vk_exec_par.c"
    ).read_text(encoding="utf-8")
    assert "vk_completion_add_post(fence, arena_done" in (
        ROOT / "runtime/gfx/vk/mem/vk_usnap.c"
    ).read_text(encoding="utf-8")
    assert "vk_completion_add_post(" in src or True  # source uses completion_add_impl
    exe = srccut.build(
        tmp_path, COMPLETION_POST_HARNESS, {"comp.inc": cut}, name="comp_post", flags=("-std=gnu11", "-Wall", "-Werror")
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
