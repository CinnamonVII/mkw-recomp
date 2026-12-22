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
