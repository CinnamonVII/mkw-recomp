"""The texture upload decisions of runtime/gfx/vk/tex/vk_tex_upload.c that need no GPU, cut from the real source with
guest memory and its write watch scripted:

- expand_rgb / shrink_rgb: 3-component texels widened with the format's own one in alpha (0xFF, 0x3C00 for half,
  1.0f for float, 1 for integers) and back.
- up_group: an upload's regions grouped into runs of at most 8 MiB of staging, offsets made relative to each run.
- storage_rewritten / rewritten_since_gpu: storage that fills no whole page is judged by its own bytes, so a write to
  a neighbour on the page does not throw away the GPU's render (#740), with 4 KiB and 16 KiB host pages (#914);
  MKW_TEX_WB_BYTES=0 lets the page decide.
- same_storage: without a write watch the storage's hash, once per submission, tells a rewrite apart (#241).

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_upload.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/tex/vk_tex_upload.c"

HARNESS = r"""
#include <assert.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t VkDeviceSize;
typedef struct { VkDeviceSize bufferOffset; } VkBufferImageCopy;
typedef struct {
    struct { uint64_t addr; } pub;
    struct { struct { uint64_t size; } L; struct { uint32_t width, height, format; } d; const uint8_t *mem; } t;
    uint8_t *gpu_base;
    uint32_t gpu_gen, shash_epoch;
    uint64_t shash;
} Tex;
static uint8_t guest[0x20000];   // guest memory: an address is an offset into it
static uint64_t page = 0x1000;
static uint64_t plat_page_size(void) { return page; }
static void mem_copy_out(void *dst, uint64_t addr, uint64_t n) { memcpy(dst, guest + addr, n); }
static int changed;              // what the write watch says for any range: 1 written, 0 clean, -1 not tracked
static uint64_t asked_lo, asked_n;
static int vk_mem_changed(uint64_t lo, uint64_t n, uint32_t since, uint32_t *now) {
    (void)since;
    asked_lo = lo, asked_n = n;
    if (now) *now = 7;
    return changed;
}
static void log_limited(volatile int32_t *n, const char *fmt, ...) { (void)n, (void)fmt; }
static void rt_fatal(const char *fmt, ...) { (void)fmt; abort(); }
static void rt_log(const char *fmt, ...) { (void)fmt; }
static const char *cfg_get(const char *k) { return getenv(k); }
static uint64_t plat_mem_written(uint64_t a, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    (void)a, (void)n, (void)pages, (void)max, (void)reset;
    return getenv("TEST_NO_WATCH") ? UINT64_MAX : 0;
}
static struct { struct { uint64_t base; } heap; } layout;
static const void *mem_layout_(void) { return &layout; }
#define mem_layout() ((const __typeof__(layout) *)mem_layout_())
static uint32_t submit_epoch = 1;
static int hashes;
static uint64_t vk_texpre_hash(const uint8_t *p, uint64_t n) {
    hashes++;
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

#include "rgb.inc"
#include "group.inc"
#include "pages.inc"
#include "hash.inc"

static void rgb(void) {
    uint8_t src[6] = {1, 2, 3, 4, 5, 6}, dst[8], back[6];
    expand_rgb(0x19, src, dst, 2);
    assert(!memcmp(dst, (uint8_t[]){1, 2, 3, 0xff, 4, 5, 6, 0xff}, 8));
    shrink_rgb(0x19, dst, back, 2);
    assert(!memcmp(back, src, 6));
    uint16_t h[3] = {1, 2, 3}, h4[4];
    expand_rgb(0x1D, (const uint8_t *)h, (uint8_t *)h4, 1);
    assert(h4[3] == 0x3C00);                         // half 1.0
    float f[3] = {0.5f, 0.25f, 2}, f4[4];
    expand_rgb(0x22, (const uint8_t *)f, (uint8_t *)f4, 1);
    assert(f4[3] == 1.0f && f4[0] == 0.5f);
    uint32_t u[3] = {9, 9, 9}, u4[4];
    expand_rgb(0x23, (const uint8_t *)u, (uint8_t *)u4, 1);
    assert(u4[3] == 1);
}

static void groups(void) {
    const VkDeviceSize M = 1 << 20;
    VkBufferImageCopy rg[5] = {{0}, {3 * M}, {6 * M}, {9 * M}, {10 * M}};
    VkDeviceSize total = 12 * M, got;
    uint32_t g1 = up_group(rg, 0, 5, total, 0, &got);
    assert(g1 == 2 && got == 6 * M);                 // 0..6 MiB; with the next it would pass 8
    g1 = up_group(rg, 2, 5, total, 0, &got);
    assert(g1 == 5 && got == 6 * M && rg[2].bufferOffset == 0 && rg[3].bufferOffset == 3 * M && rg[4].bufferOffset == 4 * M);
    VkBufferImageCopy all[3] = {{0}, {9 * M}, {20 * M}};
    assert(up_group(all, 0, 3, 30 * M, 1, &got) == 3 && got == 30 * M);   // whole: one group
}

static Tex tex(uint64_t addr, uint64_t size) {
    Tex e = {{addr}, {{size}, {16, 1, 0x30}, guest + addr}, NULL, 0, 0, 0};
    return e;
}

static void pages(void) {
    Tex big = tex(0x800, 0x3000);                    // 0x800..0x3800: pages 0x1000-0x3000 wholly inside
    changed = 1;
    assert(storage_rewritten(&big, 0, NULL) == 1);
    assert(asked_lo == (page == 0x1000 ? 0x1000 : 0x800) && asked_n == (page == 0x1000 ? 0x2000 : 0x3000));
    Tex small = tex(0x5040, 128);                    // 1.8.0's 16x1 R16F pitch target: fills no page
    memset(guest + 0x5040, 0xAB, 128);
    gpu_base_note(&small);
    assert(small.gpu_base);
    guest[0x5000] = 1;                               // a neighbour on the page written, its own bytes not
    changed = 1;
    assert(rewritten_since_gpu(&small) == (getenv("MKW_TEX_WB_BYTES") ? 1 : 0));
    guest[0x5041] = 2;                               // its own bytes written
    assert(rewritten_since_gpu(&small) == 1);
    changed = 0;
    assert(rewritten_since_gpu(&small) == 0);
    free(small.gpu_base);
}

static void hashing(void) {
    Tex e = tex(0x9000, 0x100);
    note_storage(&e);
    int none = !hash_untracked();
    if (none) { assert(!same_storage(&e)); return; }   // a write watch: the hash stays off
    assert(same_storage(&e) && hashes == 1);         // the same submission: no hash
    submit_epoch++;
    assert(same_storage(&e) && hashes == 2);         // unchanged
    guest[0x9010] ^= 0xFF;
    assert(same_storage(&e));                        // checked once a submission: a rewrite waits for the next
    submit_epoch++;
    assert(!same_storage(&e) && hashes == 3);
}

int main(int argc, char **argv) {
    if (argc > 1) page = strtoull(argv[1], 0, 0);
    rgb();
    groups();
    pages();
    hashing();
    printf("ok %d\n", hash_untracked());
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "rgb.inc": srccut.between(SOURCE, "static uint32_t texel_alpha_one(", "// MKW_ASTC=check"),
        "group.inc": srccut.between(SOURCE, "#define UP_CHUNK", "// An ASTC texture re-encoded"),
        "pages.inc": srccut.between(SOURCE, "static uint64_t watch_page(void)", "// Without a write watch"),
        "hash.inc": srccut.between(SOURCE, "static int hash_untracked(void)", "// A mirrored texture is uploaded"),
    }
    return srccut.build(tmp_path_factory.mktemp("vk_tex_upload"), HARNESS, cuts,
                        flags=("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function"))  # fmt: skip


def run(exe: Path, *args: str, **env: str) -> str:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MKW_", "TEST_"))}
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=30, env={**clean, **env})
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.strip()


@pytest.mark.parametrize("page", ["0x1000", "0x4000"])  # 4 KiB, and Apple silicon's 16 KiB (#914)
def test_uploads(exe: Path, page: str) -> None:
    assert run(exe, page) == "ok 0"


def test_page_decides_without_wb_bytes(exe: Path) -> None:
    assert run(exe, MKW_TEX_WB_BYTES="0") == "ok 0"


def test_hash_without_a_write_watch(exe: Path) -> None:
    assert run(exe, TEST_NO_WATCH="1") == "ok 1"  # on by default where the watch is missing (#241)
    assert run(exe, TEST_NO_WATCH="1", MKW_TEX_HASH_UNTRACKED="0") == "ok 0"
    assert run(exe, MKW_TEX_HASH_UNTRACKED="1") == "ok 1"


BATCH_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define UP_BAND (128u << 10)
#define UP_PAR_MIN (512ull << 10)
#define UP_CHUNK (8ull << 20)
#define UP_FLUSH (32ull << 20)
#define NVN_TEXTURE_TARGET_3D 3
#define VK_IMAGE_TYPE_1D 0
#define VK_IMAGE_LAYOUT_GENERAL 1
#define VK_PIPELINE_STAGE_2_COPY_BIT 1
#define VK_ACCESS_2_TRANSFER_WRITE_BIT 2
#define ALL_RW 0, 0
#define PERF_TEX 0
#define PERF_ASTC 1
#define PERF_CNT_TEX_UP 2
#define PERF_CNT_TEX_REUP 3
#define TT_FLUSH 0
#define TT_STAGE 1
#define TT_DESW 2
#define TT_ASTC 3
#define TT_ASTC_CPU 4
#define TT_ASTC_REG 5
#define TT_ASTC_CALLS 6
#define VK_NULL_HANDLE 0

typedef uint64_t VkBuffer, VkCommandBuffer, VkDeviceSize, VkImage;
typedef struct { uint32_t aspect, mip, layer, count; } VkImageSubresourceLayers;
typedef struct { uint32_t width, height, depth; } VkExtent3D;
typedef struct {
    VkDeviceSize bufferOffset; uint32_t bufferRowLength, bufferImageHeight;
    VkImageSubresourceLayers imageSubresource; VkExtent3D imageExtent;
} VkBufferImageCopy;
typedef struct { uint64_t src; uint32_t w, h, slices, level, layer, layers; } VkAstcRegion;
typedef struct { uint32_t width, height, depth, format, target; } nvn_texdesc;
typedef struct { nvn_texdesc d; const void *mem; struct { uint64_t size; } L; } tex_t;
typedef struct { uint32_t flags; } pool_t;
typedef struct {
    struct { uint64_t addr; VkImage image; uint32_t aspect, type, levels, layers, drop; int mirrored, gpu_owned, astc_store; } pub;
    struct { int astc_bw, astc_bh, astc_srgb, astc_bc7, expand_rgb; } f;
    tex_t t;
    uint64_t texpre_ticket;
    struct { VkImage image; } dtwin;
    int uploaded, released;
    uint32_t n_up, wt_n, checked, seen;
    uint8_t pf;
} Tex;

static uint64_t trace_addr = 0, n_uploads = 0, n_reuploads = 0, g_glyph_addr = 0;
static uint32_t submit_epoch = 3, g_glyph_gen = 0;
static int g_glyph_known = 0, tex_tt_on = 0, rt_trace = 0, RT_TRACE_PERF = 1;
static int64_t tex_tt[8];
static uint8_t staging[16 << 20], mem_buf[4096];
static int n_par_calls, n_barriers, n_copies, n_astc_rec, n_flushes;

static const char *cfg_get(const char *k) { (void)k; return NULL; }
static void rt_fatal(const char *fmt, ...) { (void)fmt; abort(); }
static void log_limited(volatile int32_t *n, const char *fmt, ...) { (void)n, (void)fmt; }
static void rt_log(const char *fmt, ...) { (void)fmt; }
static uint32_t mip(uint32_t v, unsigned lv) { v >>= lv; return v ? v : 1; }
static int nvn_tex_is_linear(const nvn_texdesc *d) { return d->format == 0x99; }
static int nvn_fmt_bpb(uint32_t fmt, int *bw, int *bh) {
    if (fmt == 0x80) { *bw = *bh = 4; return 16; }   // ASTC 4x4
    if (fmt == 0x25) { *bw = *bh = 1; return 4; }    // RGBA8
    return 0;
}
static int vk_astc_gpu(void) { return 1; }
enum { VK_ASTC_CHECK = 9 };
static int vk_astc_mode(void) { return 1; }
static int vk_texpre_on(void) { return 0; }
static uint64_t perf_begin(void) { return 0; }
static void perf_end(int k, uint64_t t) { (void)k, (void)t; }
static void perf_count(int k) { (void)k; }
static uint64_t tt_begin(void) { return 0; }
static void tt_end(int k, uint64_t t) { (void)k, (void)t; }
static uint64_t plat_now_ns(void) { return 0; }
static int32_t plat_inc32(volatile int32_t *p) { return ++(*p); }
static void mem_spill_thaw(uint64_t a, uint64_t b) { (void)a, (void)b; }
static void vk_tex_dup_note(const Tex *e) { (void)e; }
static void vk_upload_flush_over(uint64_t b) { (void)b; n_flushes++; }
static VkCommandBuffer vk_upload_begin_staging(uint64_t sz, VkBuffer *sb, void **stg) {
    (void)sz;
    *sb = 11, *stg = staging;
    return 22;
}
static void vk_upload_end(void) {}
static int nvn_deswizzle_rows(const nvn_texdesc *d, uint32_t lv, uint32_t ly, const void *src, void *dst, size_t pitch,
                              uint32_t r0, uint32_t r1, uint32_t *all) {
    (void)d, (void)lv, (void)ly, (void)src, (void)dst, (void)pitch, (void)r0, (void)r1;
    if (all) *all = 64;   // banded: 64 block rows
    return 0;
}
static int nvn_deswizzle(const nvn_texdesc *d, uint32_t lv, uint32_t ly, const void *src, void *dst, size_t pitch) {
    (void)d, (void)lv, (void)ly, (void)src, (void)dst, (void)pitch;
    return 0;
}
static void tex_par_for(uint32_t n, void (*fn)(void *, uint32_t), void *ctx) {
    n_par_calls++;
    for (uint32_t i = 0; i < n; i++) fn(ctx, i);
}
static int vk_pool_diag_on(void) { return 0; }
static const pool_t *nvn_pool_find(uint64_t a, uint64_t n) { (void)a, (void)n; return NULL; }
static void vk_pool_diag_note(uint32_t f, int k, uint64_t n) { (void)f, (void)k, (void)n; }
static int glyphs_apply(uint64_t a, uint32_t f, uint32_t w, uint32_t h, void *dst, uint32_t rb) {
    (void)a, (void)f, (void)w, (void)h, (void)dst, (void)rb;
    return 0;
}
static uint32_t glyphs_generation(void) { return 0; }
static void barrier(VkCommandBuffer cb, int s, int sa, int d, int da) { (void)cb, (void)s, (void)sa, (void)d, (void)da; n_barriers++; }
static void vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer sb, VkImage im, int lay, uint32_t n, const VkBufferImageCopy *r) {
    (void)cb, (void)sb, (void)im, (void)lay, (void)n, (void)r;
    n_copies++;
}
static VkDeviceSize region_in_bytes(const VkAstcRegion *r, uint32_t bw, uint32_t bh) {
    return (VkDeviceSize)((r->w + bw - 1) / bw) * ((r->h + bh - 1) / bh) * r->slices * 16;
}
static void vk_astc_store_next(uint32_t w, uint32_t h) { (void)w, (void)h; }
static int vk_astc_record(VkCommandBuffer cb, VkBuffer sb, uint64_t tot, const VkAstcRegion *ar, int n, int bw, int bh,
                          int srgb, VkImage img, uint32_t asp, int bc7, VkBuffer rb) {
    (void)cb, (void)sb, (void)tot, (void)ar, (void)n, (void)bw, (void)bh, (void)srgb, (void)img, (void)asp, (void)bc7, (void)rb;
    n_astc_rec++;
    return 1;
}
static void note_storage(Tex *e) { (void)e; }

#include "batch.inc"

static Tex make_tex(uint64_t addr, uint32_t w, uint32_t h, uint32_t fmt, uint64_t sz, int astc) {
    Tex e = {0};
    e.pub.addr = addr, e.pub.image = addr + 1, e.pub.type = 1, e.pub.levels = 1, e.pub.layers = 1, e.pub.mirrored = 1;
    e.t.d = (nvn_texdesc){w, h, 1, fmt, 0};
    e.t.mem = mem_buf;
    e.t.L.size = sz;
    if (astc) e.f.astc_bw = e.f.astc_bh = 4;
    return e;
}

int main(void) {
    Tex ok_t = make_tex(0x1000, 128, 128, 0x25, 65536, 0);
    Tex big_t = make_tex(0x2000, 1024, 1024, 0x25, 1024 * 1024, 0);
    Tex lin_t = make_tex(0x3000, 64, 64, 0x99, 16384, 0);
    Tex up_t = ok_t; up_t.uploaded = 1;
    assert(vk_tex_batch_eligible(&ok_t) == 1);
    assert(vk_tex_batch_eligible(&big_t) == 0);
    assert(vk_tex_batch_eligible(&lin_t) == 0);
    assert(vk_tex_batch_eligible(&up_t) == 1);   // dirty small re-uploads batch too

    // 3 non-ASTC small textures (2 first-time + 1 re-upload; 3 * 64 KiB = 192 KiB >= 128 KiB):
    // 1 tex_par_for, 1 barrier pair (2 barriers), 3 copies, accurate upload vs re-upload counters.
    Tex a = make_tex(0x1000, 128, 128, 0x25, 65536, 0);
    Tex b = make_tex(0x2000, 128, 128, 0x25, 65536, 0);
    Tex c = make_tex(0x3000, 128, 128, 0x25, 65536, 0);
    c.uploaded = 1;
    Tex *list[3] = {&a, &b, &c};
    vk_tex_upload_batch(list, 3);
    assert(n_par_calls == 1 && n_barriers == 2 && n_copies == 3 && n_astc_rec == 0 && n_uploads == 2 && n_reuploads == 1);
    assert(a.uploaded == 1 && b.uploaded == 1 && c.uploaded == 1);
    assert(a.checked == submit_epoch && b.checked == submit_epoch && c.checked == submit_epoch);

    // Mix of 2 non-ASTC + 1 ASTC: 1 barrier pair for non-ASTC (2) + 1 bracketed pair for ASTC (2) = 4 barriers
    Tex d = make_tex(0x4000, 128, 128, 0x25, 65536, 0);
    Tex e = make_tex(0x5000, 128, 128, 0x25, 65536, 0);
    Tex f = make_tex(0x6000, 128, 128, 0x80, 16384, 1);
    Tex *mix[3] = {&d, &e, &f};
    n_par_calls = n_barriers = n_copies = n_astc_rec = 0;
    vk_tex_upload_batch(mix, 3);
    assert(n_par_calls == 1 && n_barriers == 4 && n_copies == 2 && n_astc_rec == 1 && n_uploads == 5 && n_reuploads == 1);
    assert(n_flushes == 2 && g_glyph_addr == 0 && g_glyph_gen == 0);
    puts("ok");
    return 0;
}
"""


def test_batch_eligible_and_upload_batch(tmp_path: Path) -> None:
    cut = srccut.between(SOURCE, "// Shared deswizzle perf counters", "static void upload_(Tex *e) {")
    exe = srccut.build(
        tmp_path,
        BATCH_HARNESS,
        {"batch.inc": cut},
        name="batch_upload",
        flags=("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function"),
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
