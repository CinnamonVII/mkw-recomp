"""Released textures and eviction in runtime/gfx/vk/tex/vk_tex_evict.c, cut from the real source with the texture
table, the device's memory and the deferred destruction scripted (each destruction and deferral printed):

- the released entries' memory cap (MKW_TEX_RELEASED_MIB, else a twelfth of the device budget within 256 MiB to
  2 GiB; 0 keeps none) and, past it, only recreatable ones go, oldest first: mirrors of storage the GPU never wrote.
  GPU-written ones stay (a render target taken back would come back without what was drawn there). Past 2 048
  entries recreatable ones go first, then the oldest whatever it is.
- a released GPU-written entry that a later image was written over (a newer write fence on overlapping memory; an
  equal one does not count) goes, oldest first and only until the cap holds: 1.8.0's shadow map made again at each
  scene 0x24000 bytes past the last held 9.9 GB (ph4). Writers larger than 512 MiB are left out; MKW_TEX_OVERWRITTEN=0
  keeps them all.
- a sparse image waits for its queued binds: the image and its mip tail are deferred behind the later of the binds'
  fence and the one already set, image first, then the fence set before (#7).
- out of memory, evict_idle frees mirrored textures idle for more than 64 submissions, the GPU did not write and not
  released, then tries again; an entry the submission being recorded looked up waits for that submission.

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_evict.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/tex/vk_tex_evict.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int VkResult;
enum { VK_SUCCESS = 0, VK_ERROR_OUT_OF_DEVICE_MEMORY = -2 };
typedef struct { void *vma; } VkCtx;
typedef struct { int unused; } VkImageCreateInfo, VmaAllocationCreateInfo;
typedef uintptr_t VkImage;
typedef void *VmaAllocation;
typedef struct { uint64_t size; } VmaAllocationInfo;
typedef struct { uint64_t addr; } TexKey;
typedef struct Tex {
    TexKey key;
    struct { struct { uint64_t size; } L; } t;
    struct { uint64_t addr; VkImage image; uint8_t mirrored, gpu_owned; } pub;
    VmaAllocation alloc;
    uint32_t seen;
    int released;
    struct Tex *next_at;
    uint8_t gpu_dirty, sparse, listed;
    uint8_t *gpu_base;
    uint64_t wr_fence, rel_bytes, use;
    struct Tex *rel_prev, *rel_next;
    int id;
} Tex;

// the texture table: a fixed array of slots, the released list, the counters
static struct { uint32_t cap, n; Tex **vals; } by_key, by_addr;
static Tex *slots[64];
static Tex *rel_head, *rel_tail;
static int nreleased;
static uint64_t released_bytes;
static uint32_t submit_epoch = 1000;
static uint64_t mib(uint64_t n) { return n << 20; }

static const char *cfg_get(const char *k) { return getenv(k); }
static int rt_knob(const char *name, const char *def) {
    char k[64];
    snprintf(k, sizeof k, "MKW_%s", name);
    const char *v = getenv(k);
    return atoi(v ? v : def);
}
static void rt_log(const char *f, ...) { (void)f; }
static uint64_t budget;
static int vk_mem_vram(uint64_t *used, uint64_t *b, int *exact) { *used = 0, *exact = 1, *b = budget; return budget != 0; }

// the memory of each entry is its size; destroying prints it and empties its slot
static void vmaGetAllocationInfo(void *vma, VmaAllocation a, VmaAllocationInfo *vi) { (void)vma; vi->size = ((Tex *)a)->t.L.size; }
static void own_remove(Tex *e) { (void)e; }
static void tex_gen_bump(uint64_t a) { (void)a; }
static void tex_track_sub(const Tex *e) { (void)e; }
static void nvn_hm_del(void *m, const void *k) {   // nvn_hmap takes its keys as bytes
    if (m != &by_key) return;
    for (uint32_t i = 0; i < by_key.cap; i++)
        if (slots[i] && (const void *)&slots[i]->key == k) slots[i] = NULL, by_key.n--;
}
static Tex *nvn_hm_get(void *m, const uint64_t *k) { (void)m, (void)k; return NULL; }
static void nvn_hm_put(void *m, const uint64_t *k, Tex *v) { (void)m, (void)k, (void)v; }
static uint64_t fence, issued = 500;
static int idle;
static uint64_t vk_sync_issued(void) { return issued; }
static uint64_t vk_mem_defer_fence(uint64_t f) { uint64_t p = fence; fence = f; return p; }
static void vk_mem_defer_idle(int on) { idle = on; }
static void vk_mem_defer_use(uint64_t u) { (void)u; }
static void vk_exec_image_gone(VkImage i) { (void)i; }
static void tex_twin_destroy(Tex *e) { (void)e; }
static uint64_t sparse_binds;
static int sparse_tail;
static uint64_t vk_sparse_destroy(VkImage img, VmaAllocation *tail) { (void)img; *tail = sparse_tail ? (void *)1 : NULL; return sparse_binds; }
static void vk_sparse_tail_free(void *a) { (void)a; }
static int ndestroyed;
static void vk_defer_image(VkImage img, VmaAllocation a) {
    (void)a;
    ndestroyed++;
    printf("destroy %d%s%s", ((Tex *)img)->id, idle ? " idle" : "", fence ? "" : "\n");
    if (fence) printf(" fence %llu\n", (unsigned long long)fence);
}
static void vk_defer_call(void (*fn)(void *), void *arg) { (void)fn, (void)arg; printf("tail fence %llu\n", (unsigned long long)fence); }
static int room_after;   // vma_image succeeds once this many entries went
static void vk_mem_collect(void) {}
static VkResult vma_image(VkCtx *c, const VkImageCreateInfo *ci, const VmaAllocationCreateInfo *ai, VkImage *img, VmaAllocation *al) {
    (void)c, (void)ci, (void)ai, (void)img, (void)al;
    return ndestroyed >= room_after ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}
static VkCtx *vk_ctx(void) { static VkCtx c; return &c; }

#include "rel.inc"
#include "destroy.inc"
#include "evict.inc"
#include "sweep.inc"

// entry n: size MiB at addr MiB, recreatable or GPU-written (fence), released in creation order when rel
static Tex *add(int n, uint64_t at_mib, uint64_t size_mib, int gpu_fence, int rel) {
    Tex *e = calloc(1, sizeof *e);
    e->id = n, e->key.addr = e->pub.addr = mib(at_mib), e->t.L.size = mib(size_mib), e->pub.image = (VkImage)e;
    e->alloc = e, e->pub.mirrored = !gpu_fence, e->wr_fence = (uint64_t)gpu_fence, e->gpu_dirty = gpu_fence != 0;
    e->seen = 1;
    slots[n] = e, by_key.n++;
    if (rel) e->released = 1, nreleased++, rel_append(e);
    return e;
}

int main(int argc, char **argv) {
    (void)argc;
    by_key.cap = 64, by_key.vals = slots;
    const char *s = argv[1];
    if (!strcmp(s, "cap")) {   // MKW_TEX_RELEASED_MIB or the budget given in argv[2]
        budget = argc > 2 ? mib((uint64_t)atoll(argv[2])) : 0;
        printf("%llu\n", (unsigned long long)(released_cap() >> 20));
    }
    if (!strcmp(s, "memory")) {   // cap 256 MiB: 4 entries of 100 MiB, the second GPU-written
        add(0, 0, 100, 0, 1), add(1, 100, 100, 7, 1), add(2, 200, 100, 0, 1), add(3, 300, 100, 0, 1);
        sweep_released();
        printf("left %d %llu\n", nreleased, (unsigned long long)(released_bytes >> 20));
    }
    if (!strcmp(s, "overwritten")) {   // shadow maps 64 MiB each, each made 1 MiB past the last with a newer fence
        for (int i = 0; i < 5; i++) add(i, (uint64_t)i, 64, 10 + i, i < 4);
        add(5, 1000, 64, 1, 0);   // a live one elsewhere, older: writes nothing over them
        sweep_released();
        printf("left %d %llu\n", nreleased, (unsigned long long)(released_bytes >> 20));
    }
    if (!strcmp(s, "equal")) {   // the later image has the same fence: not written over
        add(0, 0, 200, 9, 1), add(1, 100, 200, 9, 1);
        add(2, 50, 64, 9, 0);
        sweep_released();
        printf("left %d\n", nreleased);
    }
    if (!strcmp(s, "big-writer")) {   // a writer of 600 MiB over them is a texture, not a render target
        add(0, 1024, 200, 3, 1), add(1, 1300, 200, 3, 1);
        add(2, 1000, 600, 9, 0);
        sweep_released();
        printf("left %d\n", nreleased);
    }
    if (!strcmp(s, "count")) {   // 2 050 tiny released entries over 64 slots: only the count matters
        for (int i = 0; i < 2050; i++) {
            Tex *e = add(i % 64, (uint64_t)i, 0, 5, 0);
            e->t.L.size = 4096, e->released = 1, nreleased++, rel_append(e);
            slots[i % 64] = NULL, by_key.n--;   // the slot is reused: the entry lives on in the released list
        }
        sweep_released();
        printf("left %d\n", nreleased);
    }
    if (!strcmp(s, "churn")) {
        for (int i = 0; i < 2048; i++) {
            add(i % 64, (uint64_t)i, 0, 5, 1);
            slots[i % 64] = NULL, by_key.n--;
        }
        for (int i = 0; i < 256; i++) {
            add(i % 64, 2048 + i, 0, 0, 1);
            sweep_released();
            if (rel_scan || nreleased != 2048 || rel_head->key.addr != 0) return 2;
        }
        // Take the next candidate back before the sweep, then release it at the tail.
        Tex *a = add(1, 3001, 0, 0, 1);
        add(2, 3002, 0, 0, 1);
        rel_unlink(a), nreleased--;
        rel_append(a), nreleased++;
        sweep_released();
        printf("left %d\n", nreleased);
    }
    if (!strcmp(s, "count-gpu")) {   // #996: GPU-written at rel_head survives past RELEASED_MAX when recreatable ones exist
        Tex *gpu = add(0, 0, 0, 5, 0);
        gpu->t.L.size = 4096, gpu->released = 1, nreleased++, rel_append(gpu);
        slots[0] = NULL, by_key.n--;
        for (int i = 1; i < 2050; i++) {
            Tex *e = add(i % 64, (uint64_t)i, 0, 0, 0);
            e->t.L.size = 4096, e->released = 1, nreleased++, rel_append(e);
            slots[i % 64] = NULL, by_key.n--;
        }
        sweep_released();
        printf("head %d left %d\n", rel_head ? rel_head->id : -1, nreleased);
    }
    if (!strcmp(s, "sparse")) {   // binds queued at 40 and a fence 30 already set
        Tex *e = add(0, 0, 1, 0, 0);
        e->sparse = 1, sparse_binds = 40, sparse_tail = 1, fence = 30;
        destroy_tex(e);
        printf("fence after %llu\n", (unsigned long long)fence);
    }
    if (!strcmp(s, "evict")) {
        Tex *a = add(0, 0, 8, 0, 0), *b = add(1, 8, 8, 0, 0), *d = add(2, 16, 8, 0, 0);
        Tex *r = add(3, 24, 8, 0, 1), *g = add(4, 32, 8, 0, 0), *o = add(5, 40, 8, 0, 0);
        (void)a, (void)r;
        b->seen = submit_epoch - 64;   // 64 submissions idle: not enough
        d->gpu_dirty = 1;              // written by the GPU since its upload
        g->pub.gpu_owned = 1;
        o->seen = submit_epoch - 65;   // idle: goes, as a
        room_after = 2;
        VkCtx c;
        VkImage img;
        VmaAllocation al;
        printf("result %d\n", evict_idle(&c, NULL, NULL, &img, &al));
    }
    if (!strcmp(s, "seen")) {   // released, looked up by the submission being recorded: waits for it
        Tex *e = add(0, 0, 300, 0, 1);
        e->seen = submit_epoch;
        add(1, 300, 100, 0, 1);
        sweep_released();
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "rel.inc": srccut.between(SOURCE, "static Tex *rel_scan;", "void destroy_tex("),
        "destroy.inc": srccut.function(SOURCE, "void destroy_tex(") + srccut.function(SOURCE, "void destroy_idle("),
        "evict.inc": srccut.between(SOURCE, "#define EVICT_IDLE", "// vk_staging out of memory"),
        "sweep.inc": srccut.between(SOURCE, "#define RELEASED_MAX", "// Past the count or memory cap")
        + srccut.function(SOURCE, "int tex_recreatable(")
        + srccut.between(SOURCE, "#define WRITER_SPAN", "void sweep_released(void)")
        + srccut.function(SOURCE, "void sweep_released("),
    }
    flags = ("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function")
    return srccut.build(tmp_path_factory.mktemp("vk_tex_evict"), HARNESS, cuts, flags=flags)


def out(exe: Path, *args: str, **env: str) -> list[str]:
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        r = srccut.run(exe, *args)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


@pytest.mark.parametrize(
    ("budget", "env", "cap"),
    [("8192", "", 682), ("2048", "", 256), ("49152", "", 2048), ("0", "", 512), ("8192", "100", 100), ("8192", "0", 0)],
)
def test_released_cap(exe: Path, budget: str, env: str, cap: int) -> None:
    # a twelfth of the budget within 256 MiB to 2 GiB, 512 without one; MKW_TEX_RELEASED_MIB as given, 0 keeps none
    assert out(exe, "cap", budget, MKW_TEX_RELEASED_MIB=env) == [str(cap)]


def test_over_the_memory_cap_only_recreatable_ones_go_oldest_first(exe: Path) -> None:
    # 400 MiB released against 256: 0 and 2 go (the GPU-written 1 stays), then the cap holds
    assert out(exe, "memory", MKW_TEX_RELEASED_MIB="256") == ["destroy 0 idle", "destroy 2 idle", "left 2 200"]


def test_released_render_targets_written_over_go_until_the_cap_holds(exe: Path) -> None:
    # 4 released shadow maps of 64 MiB (256) against a 100 MiB cap, each overlapped by the next (newer fence): the
    # oldest go until what they free covers the 156 MiB over it (three), the newest stays
    lines = out(exe, "overwritten", MKW_TEX_RELEASED_MIB="100")
    assert lines == ["destroy 0 idle", "destroy 1 idle", "destroy 2 idle", "left 1 64"]


def test_overwritten_search_off_keeps_them(exe: Path) -> None:
    assert out(exe, "overwritten", MKW_TEX_RELEASED_MIB="100", MKW_TEX_OVERWRITTEN="0") == ["left 4 256"]


def test_an_equal_fence_or_a_texture_sized_writer_is_not_a_write_over(exe: Path) -> None:
    assert out(exe, "equal", MKW_TEX_RELEASED_MIB="256") == ["left 2"]
    assert out(exe, "big-writer", MKW_TEX_RELEASED_MIB="256") == ["left 2"]


def test_past_2048_entries_the_oldest_go_whatever_they_are(exe: Path) -> None:
    lines = out(exe, "count", MKW_TEX_RELEASED_MIB="2048")
    assert lines[-1] == "left 2048"
    assert len(lines) == 3


def test_count_cap_does_not_rescan_retained_images_after_each_release(exe: Path) -> None:
    lines = out(exe, "churn", MKW_TEX_RELEASED_MIB="2048")
    assert lines[:256] == [f"destroy {i % 64} idle" for i in range(256)]
    assert lines[256:] == ["destroy 2 idle", "destroy 1 idle", "left 2048"]


def test_past_2048_entries_drops_recreatable_before_gpu_written(exe: Path) -> None:
    # #996: GPU-written entry 0 at rel_head stays while recreatable entries 1 and 2 go first
    lines = out(exe, "count-gpu", MKW_TEX_RELEASED_MIB="2048")
    assert lines == ["destroy 1 idle", "destroy 2 idle", "head 0 left 2048"]


def test_a_sparse_image_waits_for_its_binds_then_its_tail(exe: Path) -> None:
    # #7: image and tail behind the binds' fence 40 (later than the 30 set), then 30 again
    assert out(exe, "sparse") == ["destroy 0 fence 40", "tail fence 40", "fence after 30"]


def test_evict_idle_frees_idle_mirrors_only(exe: Path) -> None:
    # 0 (never seen since 1) and 5 (65 idle) go; 1 (64 idle), 2 (GPU-written), 3 (released), 4 (GPU-owned) stay
    assert out(exe, "evict") == ["destroy 0 idle", "destroy 5 idle", "result 0"]


def test_an_entry_the_recording_submission_saw_waits_for_it(exe: Path) -> None:
    # issued 500: the entry the submission being recorded looked up goes behind fence 501, not as idle
    assert out(exe, "seen", MKW_TEX_RELEASED_MIB="256") == ["destroy 0 fence 501"]
