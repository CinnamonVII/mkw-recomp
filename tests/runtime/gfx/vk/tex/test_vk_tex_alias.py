"""Aliases and GPU writes in runtime/gfx/vk/tex/vk_tex_alias.c, cut from the real source with the texture table,
guest memory, its write watch and the replay's command buffer scripted (each copy, destruction and mark printed):

- which live image a new descriptor at the same storage takes its content from (MKW_TEX_ALIAS): colour, one sample,
  the same shape, storage size and layout, image formats of one block size; GPU-written content only, and one that
  differs only in swizzle first. Released entries there go through destroy_idle.
- a mirrored source whose storage page a neighbour wrote still has its GPU content when its own bytes are those of the
  GPU write (#740), and so does one without a write watch.
- the copy goes level by level and layer by layer through a buffer (16-byte aligned regions); images with different
  dropped levels are not copied (Adreno).
- a GPU write marks a mirrored texture for write-back, at the fence when it is small or pitch of any size (#72), and
  keeps the bytes of storage that fills no page; a compute store by slot does the same (#410).
- a pool's range going away destroys its entries through destroy_idle, like every other destruction (#599).

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_alias.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/tex/vk_tex_alias.c"
UPLOAD = ROOT / "runtime/gfx/vk/tex/vk_tex_upload.c"
TEXTURE = ROOT / "runtime/gfx/vk/tex/vk_texture.c"
INTERNAL = ROOT / "runtime/gfx/vk/tex/vk_tex_internal.h"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Vulkan, as far as the cut uses it (no Vulkan headers in the CI)
typedef struct Img *VkImage;
typedef void *VkCommandBuffer, *VkBuffer, *VmaAllocation;
typedef uint64_t VkDeviceSize, VkPipelineStageFlags2, VkAccessFlags2;
enum { VK_IMAGE_ASPECT_COLOR_BIT = 1, VK_IMAGE_LAYOUT_UNDEFINED = 0, VK_IMAGE_LAYOUT_GENERAL = 1,
       VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 = 1, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 = 2,
       VK_STRUCTURE_TYPE_DEPENDENCY_INFO = 3 };
#define VK_QUEUE_FAMILY_IGNORED (~0u)
#define VK_REMAINING_MIP_LEVELS (~0u)
#define VK_REMAINING_ARRAY_LAYERS (~0u)
#define VK_PIPELINE_STAGE_2_COPY_BIT 1ull
#define VK_ACCESS_2_TRANSFER_READ_BIT 2ull
#define VK_ACCESS_2_TRANSFER_WRITE_BIT 4ull
#define ALL_RW 8ull, 16ull
typedef struct { uint32_t aspectMask, mipLevel, baseArrayLayer, layerCount; } VkImageSubresourceLayers;
typedef struct { uint32_t width, height, depth; } VkExtent3D;
typedef struct { int32_t x, y, z; } VkOffset3D;
typedef struct {
    VkDeviceSize bufferOffset;
    uint32_t bufferRowLength, bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D imageOffset;
    VkExtent3D imageExtent;
} VkBufferImageCopy;
typedef struct { int sType; const void *pNext; VkPipelineStageFlags2 srcStageMask; VkAccessFlags2 srcAccessMask;
                 VkPipelineStageFlags2 dstStageMask; VkAccessFlags2 dstAccessMask; } VkMemoryBarrier2;
typedef struct { uint32_t aspectMask, baseMipLevel, levelCount, baseArrayLayer, layerCount; } VkImageSubresourceRange;
typedef struct { int sType; const void *pNext; VkPipelineStageFlags2 srcStageMask; VkAccessFlags2 srcAccessMask;
                 VkPipelineStageFlags2 dstStageMask; VkAccessFlags2 dstAccessMask; int oldLayout, newLayout;
                 uint32_t srcQueueFamilyIndex, dstQueueFamilyIndex; VkImage image;
                 VkImageSubresourceRange subresourceRange; } VkImageMemoryBarrier2;
typedef struct { int sType; const void *pNext; uint32_t dependencyFlags, memoryBarrierCount;
                 const VkMemoryBarrier2 *pMemoryBarriers; uint32_t bufferMemoryBarrierCount; const void *pBufferMemoryBarriers;
                 uint32_t imageMemoryBarrierCount; const VkImageMemoryBarrier2 *pImageMemoryBarriers; } VkDependencyInfo;

// the texture records, with the fields the cut reads
typedef struct { uint32_t format, width, height, depth, flags, target, levels; uint8_t swizzle_r, swizzle_g, swizzle_b, swizzle_a; } nvn_texdesc;
typedef struct { void *mem; nvn_texdesc d; struct { uint64_t size; } L; } tex_t;
typedef struct { uint64_t addr; nvn_texdesc d; } TexKey;
typedef struct {
    VkImage image;
    int type;
    uint32_t width, height, depth, levels, layers, samples;
    uint64_t addr;
    uint8_t mirrored, gpu_owned, drop;
} VkTexImage;
typedef struct { int vk, ideal; uint8_t depth, stencil, astc_bc7, astc_bw, expand_rgb; } TexVkFormat;
typedef struct Tex {
    VkTexImage pub;   // first, as in vk_tex_internal.h
    TexKey key;
    tex_t t;
    TexVkFormat f;
    VmaAllocation bound_to;
    uint32_t wgen, n_up, gpu_gen, seen;
    uint64_t texpre_ticket, gpu_seq, gpu_fence, wr_fence;
    int uploaded, released;
    struct Tex *next_at;
    uint8_t gpu_dirty, pf, *gpu_base;
    int id;
} Tex;
typedef int view_t;

static int nvn_tex_is_linear(const nvn_texdesc *d) { return (d->flags & 0x50) != 0; }
// formats: 1 and 6 RGBA8 (4 bytes), 2 BC7 (16 bytes 4x4), 3 BC1 (8 bytes 4x4), 4 RGB8 (3 bytes, expanded)
static int nvn_fmt_bpb(uint32_t f, int *bw, int *bh) {
    *bw = *bh = f == 2 || f == 3 ? 4 : 1;
    return f == 2 ? 16 : f == 3 ? 8 : f == 4 ? 3 : 4;
}

// guest memory: 64 KiB from 0x100000, written on 4 KiB pages
#define GUEST 0x100000ull
static uint8_t guest[1 << 16];
static uint64_t plat_page_size(void) { return 4096; }
static void mem_copy_out(void *dst, uint64_t addr, uint64_t n) { memcpy(dst, guest + (addr - GUEST), n); }
static int changed;   // what the write watch says: 1 written, 0 clean, -1 not tracked
static int vk_mem_changed(uint64_t lo, uint64_t n, uint32_t since, uint32_t *now) {
    (void)lo, (void)n, (void)since;
    *now = 7;
    return changed;
}

static const char *cfg_get(const char *k) { return getenv(k); }
static int cfg_bool(const char *k) { const char *v = getenv(k); return v && atoi(v); }
static void rt_log(const char *f, ...) { (void)f; }
static void rt_fatal(const char *f) { fprintf(stderr, "%s\n", f); exit(1); }
static int plat_inc32(volatile int32_t *p) { return ++*p; }
static void log_limited(volatile int32_t *n, const char *f, ...) { (void)n, (void)f; }
static void lock(void) {}
static void unlock(void) {}
static void vk_texture_lock(void) {}
static void vk_texture_unlock(void) {}

// the replay's command buffer: present unless no_cb, a buffer unless no_buf
static int no_cb, no_buf;
static VkCommandBuffer vk_exec_inline_begin(int *reopen) { *reopen = 0; return no_cb ? NULL : (VkCommandBuffer)1; }
static void vk_exec_inline_end(int reopen) { (void)reopen; }
static VkBuffer vk_exec_inline_buffer(VkDeviceSize n) { printf("buffer %llu\n", (unsigned long long)n); return no_buf ? NULL : (VkBuffer)1; }
static void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 a, VkAccessFlags2 b, VkPipelineStageFlags2 c, VkAccessFlags2 d) {
    (void)cb, (void)a, (void)b, (void)c, (void)d;
}
static int img_id(VkImage i) { return (int)(uintptr_t)i; }
static void vkCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage i, int l, VkBuffer b, uint32_t n, const VkBufferImageCopy *rg) {
    (void)cb, (void)l, (void)b;
    for (uint32_t k = 0; k < n; k++)
        printf("from %d level %u layer %u at %llu %ux%ux%u\n", img_id(i), rg[k].imageSubresource.mipLevel,
               rg[k].imageSubresource.baseArrayLayer, (unsigned long long)rg[k].bufferOffset, rg[k].imageExtent.width,
               rg[k].imageExtent.height, rg[k].imageExtent.depth);
}
static void vkCmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo *di) {
    (void)cb;
    for (uint32_t k = 0; k < di->imageMemoryBarrierCount; k++)
        printf("image %d from layout %d\n", img_id(di->pImageMemoryBarriers[k].image), di->pImageMemoryBarriers[k].oldLayout);
}
static void vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer b, VkImage i, int l, uint32_t n, const VkBufferImageCopy *rg) {
    (void)cb, (void)b, (void)l, (void)rg;
    printf("to %d regions %u\n", img_id(i), n);
}

// the texture table: by_key a list of entries, by_addr the head of each address's chain
typedef struct { uint32_t cap, n; Tex **vals; } Map;
static Tex *vals[64];
static Map by_key = {64, 0, vals};
static struct { uint64_t a; Tex *h; } heads[64];
static int nheads;
static int by_addr;
static void *nvn_hm_get(void *m, const void *k) {
    if (m == &by_key) {
        for (uint32_t i = 0; i < by_key.cap; i++)
            if (vals[i] && !memcmp(&vals[i]->key, k, sizeof(TexKey))) return vals[i];
        return NULL;
    }
    for (int i = 0; i < nheads; i++)
        if (heads[i].a == *(const uint64_t *)k) return heads[i].h;
    return NULL;
}
static void nvn_hm_put(void *m, const void *k, Tex *v) {
    if (m == &by_key) {
        for (uint32_t i = 0; i < by_key.cap; i++)
            if (!vals[i]) { vals[i] = v, by_key.n++; return; }
    }
    for (int i = 0; i < nheads; i++)
        if (heads[i].a == *(const uint64_t *)k) { heads[i].h = v; return; }
    heads[nheads].a = *(const uint64_t *)k, heads[nheads++].h = v;
}
#define TEX_BUCKET_SHIFT 20
#define TEX_BUCKETS 2048
static volatile int32_t tex_addr_buckets[TEX_BUCKETS];
static volatile int32_t tex_bound_count;
static inline void tex_track_add(const Tex *e) {
    __atomic_add_fetch(&tex_addr_buckets[(e->key.addr >> TEX_BUCKET_SHIFT) & (TEX_BUCKETS - 1)], 1, __ATOMIC_RELEASE);
    if (e->bound_to) __atomic_add_fetch(&tex_bound_count, 1, __ATOMIC_RELEASE);
}
static inline void tex_track_sub(const Tex *e) {
    __atomic_sub_fetch(&tex_addr_buckets[(e->key.addr >> TEX_BUCKET_SHIFT) & (TEX_BUCKETS - 1)], 1, __ATOMIC_RELEASE);
    if (e->bound_to) __atomic_sub_fetch(&tex_bound_count, 1, __ATOMIC_RELEASE);
}
static int lock_calls;
static void lock_count(void) { lock_calls++; }
#define lock() lock_count()
static void unlink_tex(Tex *e) {
    for (uint32_t i = 0; i < by_key.cap; i++)
        if (vals[i] == e) vals[i] = NULL, by_key.n--, tex_track_sub(e);
    for (int i = 0; i < nheads; i++) {
        Tex **p = &heads[i].h;
        while (*p && *p != e) p = &(*p)->next_at;
        if (*p) *p = e->next_at;
    }
}
static uint32_t submit_epoch = 1000;
static void destroy_idle(Tex *e) { printf("destroy_idle %d%s\n", e->id, e->seen == submit_epoch ? " seen" : ""); unlink_tex(e); }
static void destroy_tex(Tex *e) { printf("destroy_tex %d\n", e->id); unlink_tex(e); }

enum { PERF_CNT_TEX_NEW, PERF_CNT_TEX_ALIAS };
static void perf_count(int c) { (void)c; }
static uint64_t gfx_frame_next(void) { return 0; }
static void tex_gen_bump(uint64_t a) { (void)a; }
static void tex_pf_first_use(Tex *e, uint32_t n) { (void)e, (void)n; }
static void rel_unlink(Tex *e) { (void)e; }
static int nreleased, tex_alias = -1, n_alias_copied, n_alias_upload, n_alias_uninit;
static void make_key(const tex_t *t, TexKey *k) { memset(k, 0, sizeof *k); k->addr = (uintptr_t)t->mem, k->d = t->d; }
static int next_id = 10, gpu_only;
static Tex *create_tex(const tex_t *t, const TexKey *k, int alias) {
    (void)alias;
    Tex *e = calloc(1, sizeof *e);
    e->key = *k, e->t = *t, e->id = next_id++;
    e->pub.image = (VkImage)(uintptr_t)e->id, e->pub.addr = k->addr, e->pub.mirrored = !gpu_only;
    e->pub.width = t->d.width, e->pub.height = t->d.height, e->pub.depth = 1, e->pub.levels = e->pub.layers = 1;
    return e;
}
static int vk_upload_begin(void) { return 0; }
static void vk_upload_end(void) {}
static void init_image(Tex *e, int u) { (void)u; printf("init %d\n", e->id); }

// GPU writes
static int pre_failed;
static uint64_t gpu_writes, recording = 40;
static int small_pending;
static void vk_texpre_reads_wait(void) { printf("reads wait\n"); }
static int vk_texpre_failed(uint64_t t) { (void)t; return pre_failed; }
static void upload_again(Tex *e) { printf("upload again %d\n", e->id); }
static void make_fresh(Tex *e) { printf("fresh %d\n", e->id); }
static uint64_t vk_exec_recording_fence(void) { return recording; }
static void own_add(Tex *e) { printf("owned %d\n", e->id); }
static int32_t owned_dirty_n;
static void tex_set_gpu_dirty(Tex *e, uint8_t v) {
    uint8_t prev = __atomic_exchange_n(&e->gpu_dirty, v, __ATOMIC_ACQ_REL);
    if (prev != v) __atomic_fetch_add(&owned_dirty_n, v ? 1 : -1, __ATOMIC_RELEASE);
}
static Tex *slot[4];
static const VkTexImage *vk_texture_by_id_locked(int id, view_t *v, int *hv) { (void)v, (void)hv; return id < 4 && slot[id] ? &slot[id]->pub : NULL; }

#include "internal.inc"
#include "upload.inc"
#include "swizzle.inc"
#include "alias.inc"

static Tex *mk(int id, uint32_t fmt, uint64_t addr, uint64_t size) {
    Tex *e = calloc(1, sizeof *e);
    e->id = id, e->pub.image = (VkImage)(uintptr_t)id, e->pub.addr = e->key.addr = addr;
    e->t.d.format = e->key.d.format = fmt, e->t.L.size = size, e->t.mem = (void *)(uintptr_t)addr;
    e->pub.width = e->t.d.width = e->key.d.width = 64, e->pub.height = e->t.d.height = e->key.d.height = 64;
    e->pub.depth = e->pub.levels = e->pub.layers = e->pub.samples = 1;
    e->pub.mirrored = 1;
    return e;
}
static void put(Tex *e) { tex_track_add(e); nvn_hm_put(&by_key, &e->key, e); e->next_at = nvn_hm_get(&by_addr, &e->key.addr); nvn_hm_put(&by_addr, &e->key.addr, e); }
static void gpu(Tex *e) { e->pub.gpu_owned = 1, e->gpu_dirty = 1; }

int main(int argc, char **argv) {
    (void)argc;
    const char *s = argv[1];
    if (!strcmp(s, "compat")) {   // pairs printed as 0 / 1
        Tex *a = mk(1, 1, GUEST, 16384), *b = mk(2, 6, GUEST, 16384);
        printf("same block %d\n", alias_compatible(a, b));
        b->pub.width = 32;
        printf("width %d\n", alias_compatible(a, b));
        b->pub.width = 64, b->t.L.size = 8192;
        printf("size %d\n", alias_compatible(a, b));
        b->t.L.size = 16384, b->t.d.flags = 0x10;
        printf("pitch %d\n", alias_compatible(a, b));
        b->t.d.flags = 0, b->f.depth = 1;
        printf("depth %d\n", alias_compatible(a, b));
        b->f.depth = 0, b->pub.samples = 4;
        printf("samples %d\n", alias_compatible(a, b));
        b->pub.samples = 1, b->t.d.format = 2;
        printf("bc7 %d\n", alias_compatible(a, b));
        a->t.d.format = 2, a->f.astc_bc7 = 1;
        printf("astc as bc7 %d\n", alias_compatible(a, b));
        a->f.astc_bc7 = 2;
        printf("astc as bc1 %d\n", alias_compatible(a, b));
        a->f.astc_bc7 = 0, a->f.astc_bw = 1, b->t.d.format = 1;
        printf("astc decoded %d\n", alias_compatible(a, b));
        a->f.astc_bw = 0, a->t.d.format = 4, a->f.expand_rgb = 1;
        printf("rgb expanded %d\n", alias_compatible(a, b));
        a->f.expand_rgb = 0, a->t.d.format = 1, a->f.vk = 5;
        printf("stand-in %d\n", alias_compatible(a, b));
    }
    if (!strcmp(s, "content")) {   // alias_has_gpu_content after a GPU write noted by gpu_written_locked
        Tex *big = mk(1, 1, GUEST, 16384), *small = mk(2, 1, GUEST + 0x100, 128);
        printf("not GPU-owned %d\n", alias_has_gpu_content(big));
        gpu(big), big->pub.mirrored = 0;
        printf("not mirrored %d\n", alias_has_gpu_content(big));
        big->pub.mirrored = 1;
        changed = 0;
        printf("clean %d\n", alias_has_gpu_content(big));
        changed = -1;
        printf("untracked %d\n", alias_has_gpu_content(big));
        changed = 1;
        printf("rewritten %d\n", alias_has_gpu_content(big));
        memset(guest + 0x100, 0xab, 128);
        gpu(small), gpu_base_note(small);
        guest[0x80] = 1;   // a neighbour on the page
        printf("neighbour written %d\n", alias_has_gpu_content(small));
        guest[0x110] = 1;   // its own bytes
        printf("own bytes written %d\n", alias_has_gpu_content(small));
        small->gpu_dirty = 0;
        printf("written back %d\n", alias_has_gpu_content(small));
    }
    if (!strcmp(s, "copy")) {   // BC7 64x64: e 3 levels 2 layers, src 2 levels 3 layers; argv[2] what differs
        Tex *e = mk(1, 2, GUEST, 65536), *src = mk(2, 2, GUEST, 65536);
        e->pub.levels = 3, e->pub.layers = 2, src->pub.levels = 2, src->pub.layers = 3;
        e->pub.width = src->pub.width = 20;   // 5 blocks wide
        if (argc > 2 && !strcmp(argv[2], "drop")) e->pub.drop = 1;
        if (argc > 2 && !strcmp(argv[2], "no-cb")) no_cb = 1;
        if (argc > 2 && !strcmp(argv[2], "no-buffer")) no_buf = 1;
        printf("result %d\n", alias_copy(e, src));
    }
    if (!strcmp(s, "entry")) {   // a new descriptor at an address holding entries; argv[2] which
        const char *w = argv[2];
        Tex *rel = mk(1, 1, GUEST, 16384), *other = mk(2, 6, GUEST, 16384), *twin = mk(3, 1, GUEST, 16384);
        rel->released = 1, nreleased = 1, rel->key.d.width = 32;   // another descriptor
        twin->key.d.swizzle_r = twin->t.d.swizzle_r = 3;
        gpu(other), gpu(twin);
        if (!strcmp(w, "live-drop")) twin->pub.drop = 1;
        if (!strcmp(w, "cpu-only")) other->pub.gpu_owned = twin->pub.gpu_owned = 0;
        put(twin), put(other), put(rel);   // chain: rel, other, twin
        tex_t t = {(void *)(uintptr_t)GUEST, {1, 64, 64, 0, 0, 0, 0, 0, 0}, {16384}};
        Tex *e = entry_of(&t);
        printf("new %d gpu_owned %d uploaded %d copied %d upload %d uninit %d chain", e->id, e->pub.gpu_owned,
               e->uploaded, n_alias_copied, n_alias_upload, n_alias_uninit);
        for (Tex *p = nvn_hm_get(&by_addr, &e->key.addr); p; p = p->next_at) printf(" %d", p->id);
        printf("\nagain %d\n", entry_of(&t) == e);
    }
    if (!strcmp(s, "entry-rel")) {   // #996: only a released GPU-written entry at the address: copy before destroying it
        Tex *rel = mk(1, 1, GUEST, 16384);
        rel->released = 1, nreleased = 1;
        rel->key.d.swizzle_r = rel->t.d.swizzle_r = 3;
        gpu(rel);
        put(rel);
        tex_t t = {(void *)(uintptr_t)GUEST, {1, 64, 64, 0, 0, 0, 0, 0, 0}, {16384}};
        Tex *e = entry_of(&t);
        printf("new %d gpu_owned %d copied %d\n", e->id, e->pub.gpu_owned, n_alias_copied);
    }
    if (!strcmp(s, "chain")) {
        const char *mode = argv[2];
        gpu_only = !strcmp(mode, "gpu");
        Tex *a = mk(1, 1, GUEST, 16384);
        a->released = 1, nreleased = 1;
        a->key.d.swizzle_r = a->t.d.swizzle_r = 3;
        gpu(a);
        a->pub.mirrored = !gpu_only;
        a->gpu_gen = 4, a->gpu_seq = 9;
        int shared = !strcmp(mode, "neighbour") || !strcmp(mode, "own");
        if (shared) {
            a->t.L.size = 128;
            gpu_base_note(a);
        }
        if (!strcmp(mode, "drop")) a->pub.drop = 1;
        if (!strcmp(mode, "levels")) a->pub.levels = 2;
        if (!strcmp(mode, "mixed")) a->pub.mirrored = 0;
        if (!strcmp(mode, "layers")) a->pub.layers = 2;
        if (!strcmp(mode, "no-cb")) no_cb = 1;
        if (!strcmp(mode, "no-buffer")) no_buf = 1;
        put(a);
        tex_t t = {(void *)(uintptr_t)GUEST, {1, 64, 64, 0, 0, 0, 0, 0, 0}, {16384}};
        if (shared) t.L.size = 128;
        Tex *b = entry_of(&t);
        if (shared && (a->gpu_base || !b->gpu_base || !small_pending || b->gpu_fence != recording)) return 2;
        printf("B owned %d dirty %d gen %u seq %llu fence %llu copies %d\n", b->pub.gpu_owned, b->gpu_dirty,
               b->gpu_gen, (unsigned long long)b->gpu_seq, (unsigned long long)b->wr_fence, n_alias_copied);
        b->released = 1;
        changed = shared || !strcmp(mode, "cpu");
        if (shared) guest[!strcmp(mode, "own") ? 1 : 256] = 1;
        t.d.swizzle_r = 2;
        recording++;
        Tex *c = entry_of(&t);
        printf("C owned %d dirty %d fence %llu copies %d\n", c->pub.gpu_owned, c->gpu_dirty,
               (unsigned long long)c->wr_fence, n_alias_copied);
    }
    if (!strcmp(s, "reuse")) {   // a released entry looked up again comes back
        Tex *e = mk(1, 1, GUEST, 16384);
        e->released = 1, nreleased = 1;
        put(e);
        tex_t t = {(void *)(uintptr_t)GUEST, {1, 64, 64, 0, 0, 0, 0, 0, 0}, {16384}};
        int same = entry_of(&t) == e;   // before the printf: MSVC's ABI evaluates its arguments right to left
        printf("same %d released %d nreleased %d\n", same, e->released, nreleased);
    }
    if (!strcmp(s, "written")) {   // argv[2]: small, pitch, big, plain, failed-read
        const char *w = argv[2];
        Tex *e = mk(1, 1, GUEST + 0x100, 128);
        if (!strcmp(w, "pitch")) e->t.L.size = 1 << 20, e->t.d.flags = 0x10, e->pub.addr = GUEST;
        if (!strcmp(w, "big")) e->t.L.size = 1 << 20, e->pub.addr = GUEST;
        if (!strcmp(w, "plain")) e->pub.mirrored = 0;
        if (!strcmp(w, "failed-read")) e->texpre_ticket = 9, pre_failed = 1;
        e->wr_fence = 50;
        gpu_written_locked(e);
        printf("gpu_owned %d dirty %d wr_fence %llu gpu_fence %llu seq %llu base %d small_pending %d ticket %llu\n",
               e->pub.gpu_owned, e->gpu_dirty, (unsigned long long)e->wr_fence, (unsigned long long)e->gpu_fence,
               (unsigned long long)e->gpu_seq, e->gpu_base != NULL, small_pending, (unsigned long long)e->texpre_ticket);
    }
    if (!strcmp(s, "compute")) {   // stores into slot 1; ids out of range or empty do nothing
        slot[1] = mk(1, 1, GUEST + 0x100, 128);
        vk_texture_compute_written(-1);
        vk_texture_compute_written(1 << 20);
        vk_texture_compute_written(2);
        vk_texture_compute_written(1);
        printf("gpu_owned %d dirty %d\n", slot[1]->pub.gpu_owned, slot[1]->gpu_dirty);
    }
    if (!strcmp(s, "gone")) {   // a pool at 0x100000 of 0x10000 bytes bound into allocation 7
        Tex *in = mk(1, 1, GUEST + 0x8000, 4096), *out = mk(2, 1, GUEST + 0x10000, 4096), *bound = mk(3, 1, 0x900000, 4096);
        Tex *edge = mk(4, 1, GUEST, 4096);
        bound->bound_to = (VmaAllocation)7;
        put(in), put(out), put(bound), put(edge);
        vk_texture_range_gone(GUEST, 0x10000, (VmaAllocation)7);
        printf("left %u\n", by_key.n);
    }
    if (!strcmp(s, "gone-skip")) {   // lockless bucket skip & batched vk_texture_allocs_gone
        Tex *a = mk(1, 1, 0x200000, 4096), *b = mk(2, 1, 0x300000, 4096);
        b->bound_to = (VmaAllocation)9;
        put(a), put(b);
        lock_calls = 0;
        vk_texture_range_gone(0x500000, 0x10000, NULL);   // empty bucket: skips lock
        printf("skip_empty %d\n", lock_calls);
        lock_calls = 0;
        VmaAllocation list[2] = {(VmaAllocation)9, (VmaAllocation)10};
        vk_texture_allocs_gone(list, 2);   // removes b in 1 lock
        printf("batch_locks %d bound %d left %u\n", lock_calls, tex_bound_count, by_key.n);
        lock_calls = 0;
        vk_texture_allocs_gone(list, 2);   // bound_count == 0: skips lock
        printf("skip_bound %d\n", lock_calls);
    }
    if (!strcmp(s, "host")) {   // the host rewrote the storage of a GPU-written mirrored texture
        Tex *a = mk(1, 1, GUEST, 16384), *b = mk(2, 6, GUEST, 16384), *c = mk(3, 6, GUEST, 16384);
        gpu(a), gpu(b), gpu(c);
        b->pub.mirrored = 0, c->released = 1;
        put(a), put(b), put(c);
        vk_texture_host_rewrote(GUEST);
        printf("%d%d %d%d %d%d\n", a->pub.gpu_owned, a->gpu_dirty, b->pub.gpu_owned, b->gpu_dirty, c->pub.gpu_owned, c->gpu_dirty);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "internal.inc": srccut.between(INTERNAL, "enum { WB_SMALL", "// What goes back")
        + srccut.function(INTERNAL, "static inline int wb_at_fence(")
        + srccut.function(INTERNAL, "static inline uint32_t umax(")
        + srccut.function(INTERNAL, "static inline uint32_t mip("),
        "upload.inc": srccut.between(UPLOAD, "static uint64_t watch_page(void)", "// Without a write watch"),
        "swizzle.inc": srccut.function(TEXTURE, "int same_but_swizzle("),
        "alias.inc": srccut.between(SOURCE, "static int img_block(", "// vk_dump: upload bookkeeping")
        + srccut.between(SOURCE, "// e was written by the GPU", "void vk_texture_gpu_written(")
        + srccut.function(SOURCE, "void vk_texture_compute_written(")
        + srccut.function(SOURCE, "void vk_texture_range_gone(")
        + srccut.function(SOURCE, "void vk_texture_allocs_gone("),
    }
    flags = ("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function", "-Wno-unused-variable")
    return srccut.build(tmp_path_factory.mktemp("vk_tex_alias"), HARNESS, cuts, flags=flags)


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


def test_compatible_images_share_shape_storage_and_block_size(exe: Path) -> None:
    # RGBA8 under two formats aliases; shape, storage size and layout, depth and samples do not; BC7 takes an ASTC
    # re-encoded as BC7 (16 bytes 4x4) but not as BC1, RGBA8 takes decoded ASTC and expanded RGB, not a stand-in
    assert out(exe, "compat") == [
        "same block 1",
        "width 0",
        "size 0",
        "pitch 0",
        "depth 0",
        "samples 0",
        "bc7 0",
        "astc as bc7 1",
        "astc as bc1 0",
        "astc decoded 1",
        "rgb expanded 1",
        "stand-in 0",
    ]


def test_gpu_content_survives_a_neighbour_on_its_page(exe: Path) -> None:
    # #740: a 128-byte texture shares its page; a neighbour's write leaves its GPU content, its own bytes do not.
    # Without a write watch the GPU content stays too.
    assert out(exe, "content", MKW_TEX_WB_BYTES="") == [
        "not GPU-owned 0",
        "not mirrored 1",
        "clean 1",
        "untracked 1",
        "rewritten 0",
        "neighbour written 1",
        "own bytes written 0",
        "written back 0",
    ]


def test_byte_comparison_off_lets_the_page_decide(exe: Path) -> None:
    assert out(exe, "content", MKW_TEX_WB_BYTES="0")[5] == "neighbour written 0"


def test_alias_copy_goes_through_a_buffer_per_level_and_layer(exe: Path) -> None:
    # the common 2 levels x 2 layers of a 20x64 BC7 image: 5x16 blocks of 16 bytes (1280), then 3x8 (384); the new
    # image leaves UNDEFINED once, between the two copies
    assert out(exe, "copy") == [
        "buffer 3328",
        "from 2 level 0 layer 0 at 0 20x64x1",
        "from 2 level 0 layer 1 at 1280 20x64x1",
        "from 2 level 1 layer 0 at 2560 10x32x1",
        "from 2 level 1 layer 1 at 2944 10x32x1",
        "image 1 from layout 0",
        "to 1 regions 4",
        "result 1",
    ]


def test_alias_copy_skips_images_with_different_dropped_levels(exe: Path) -> None:
    # Adreno: distinguish a protected live alias from a successful copy and the normal init fallback.
    assert out(exe, "copy", "drop") == ["result -1"]


def test_alias_copy_without_a_replay_or_a_buffer_is_not_done(exe: Path) -> None:
    assert out(exe, "copy", "no-cb") == ["result 0"]
    assert out(exe, "copy", "no-buffer") == ["buffer 3328", "result 0"]


def test_new_entry_takes_the_swizzle_twin_and_released_ones_go(exe: Path) -> None:
    # chain rel, other (another RGBA8 format), twin (only the swizzle differs): rel goes through destroy_idle, the
    # twin is preferred though other comes first; the content is the GPU's, newer than the storage
    lines = out(exe, "entry", "twin", MKW_TEX_ALIAS="1")
    assert lines == [
        "destroy_idle 1",
        "buffer 16384",
        "from 3 level 0 layer 0 at 0 64x64x1",
        "image 10 from layout 0",
        "to 10 regions 1",
        "new 10 gpu_owned 1 uploaded 1 copied 1 upload 0 uninit 0 chain 10 2 3",
        "again 1",
    ]


def test_live_drop_mismatch_neither_initialises_over_the_alias_nor_claims_a_copy(exe: Path) -> None:
    assert out(exe, "entry", "live-drop", MKW_TEX_ALIAS="1") == [
        "destroy_idle 1",
        "new 10 gpu_owned 0 uploaded 0 copied 0 upload 0 uninit 0 chain 10 2 3",
        "again 1",
    ]


def test_without_gpu_content_the_new_entry_uploads_its_storage(exe: Path) -> None:
    lines = out(exe, "entry", "cpu-only", MKW_TEX_ALIAS="1")
    assert lines == [
        "destroy_idle 1",
        "init 10",
        "new 10 gpu_owned 0 uploaded 0 copied 0 upload 1 uninit 0 chain 10 2 3",
        "again 1",
    ]


def test_aliases_off_start_the_new_entry_empty(exe: Path) -> None:
    lines = out(exe, "entry", "twin", MKW_TEX_ALIAS="0")
    assert lines == [
        "destroy_idle 1",
        "new 10 gpu_owned 0 uploaded 0 copied 0 upload 0 uninit 0 chain 10 2 3",
        "again 1",
    ]


def test_a_released_entry_looked_up_again_comes_back(exe: Path) -> None:
    assert out(exe, "reuse") == ["same 1 released 0 nreleased 0"]


def test_new_entry_copies_from_released_gpu_alias_before_destroying_it(exe: Path) -> None:
    lines = out(exe, "entry-rel", MKW_TEX_ALIAS="1")
    assert lines == [
        "buffer 16384",
        "from 1 level 0 layer 0 at 0 64x64x1",
        "image 10 from layout 0",
        "to 10 regions 1",
        "owned 10",
        "destroy_idle 1 seen",
        "new 10 gpu_owned 1 copied 1",
    ]


@pytest.mark.parametrize(
    ("kind", "lines"),
    [
        # small: marked dirty, its bytes kept (fills no page), at the fence
        (
            "small",
            [
                "fresh 1",
                "owned 1",
                "gpu_owned 1 dirty 1 wr_fence 50 gpu_fence 40 seq 1 base 1 small_pending 1 ticket 0",
            ],
        ),
        # #72: a pitch texture of 1 MiB goes back at the fence too
        (
            "pitch",
            [
                "fresh 1",
                "owned 1",
                "gpu_owned 1 dirty 1 wr_fence 50 gpu_fence 40 seq 1 base 0 small_pending 1 ticket 0",
            ],
        ),
        (
            "big",
            [
                "fresh 1",
                "owned 1",
                "gpu_owned 1 dirty 1 wr_fence 50 gpu_fence 40 seq 1 base 0 small_pending 0 ticket 0",
            ],
        ),
        # not mirrored: GPU-owned, no write-back
        ("plain", ["fresh 1", "gpu_owned 1 dirty 0 wr_fence 50 gpu_fence 0 seq 0 base 0 small_pending 0 ticket 0"]),
        # a queued cache read that failed: waited for, uploaded again, the ticket dropped
        (
            "failed-read",
            [
                "reads wait",
                "fresh 1",
                "reads wait",
                "upload again 1",
                "owned 1",
                "gpu_owned 1 dirty 1 wr_fence 50 gpu_fence 40 seq 1 base 1 small_pending 1 ticket 0",
            ],
        ),
    ],
)
def test_gpu_write_marks_the_texture(exe: Path, kind: str, lines: list[str]) -> None:
    assert out(exe, "written", kind) == lines


def test_compute_store_marks_the_slot_texture(exe: Path) -> None:
    # #410: the water height map written by a compute pass goes back to the storage like a render
    assert out(exe, "compute") == ["fresh 1", "owned 1", "gpu_owned 1 dirty 1"]


def test_a_pool_going_away_destroys_through_destroy_idle(exe: Path) -> None:
    # #599: inside the range (its first byte included) and bound into its allocation; past its end stays
    lines = out(exe, "gone")
    assert sorted(lines[:-1]) == ["destroy_idle 1", "destroy_idle 3", "destroy_idle 4"]
    assert lines[-1] == "left 1"


def test_range_gone_bucket_skip_and_batched_allocs_gone(exe: Path) -> None:
    assert out(exe, "gone-skip") == [
        "skip_empty 0",
        "destroy_idle 2",
        "batch_locks 1 bound 0 left 1",
        "skip_bound 0",
    ]


def test_host_rewrite_takes_back_gpu_written_mirrors(exe: Path) -> None:
    # the live mirrored one gives up its GPU render; not mirrored and released ones keep theirs
    assert out(exe, "host") == ["00 11 11"]


@pytest.mark.parametrize("mode", ["mirror", "gpu"])
def test_released_content_survives_two_descriptor_changes(exe: Path, mode: str) -> None:
    lines = out(exe, "chain", mode, MKW_TEX_ALIAS="1")
    assert "to 10 regions 1" in lines and "to 11 regions 1" in lines
    assert "destroy_idle 10 seen" in lines
    if mode == "mirror":
        assert "B owned 1 dirty 1 gen 4 seq 9 fence 40 copies 1" in lines
        assert "owned 10" in lines and "owned 11" in lines
    else:
        assert "B owned 1 dirty 0 gen 0 seq 0 fence 40 copies 1" in lines
        assert not any(line.startswith("owned ") for line in lines)
    assert lines[-1] == f"C owned 1 dirty {int(mode == 'mirror')} fence 41 copies 2"


def test_shared_page_after_released_copy(exe: Path) -> None:
    # The original bytes follow the owner. Only a write inside them supersedes the GPU image.
    assert out(exe, "chain", "neighbour", MKW_TEX_ALIAS="1", MKW_TEX_WB_BYTES="1")[-1] == (
        "C owned 1 dirty 1 fence 41 copies 2"
    )
    assert out(exe, "chain", "own", MKW_TEX_ALIAS="1", MKW_TEX_WB_BYTES="1")[-1] == (
        "C owned 0 dirty 0 fence 0 copies 1"
    )


def test_cpu_rewrite_between_released_copies_wins(exe: Path) -> None:
    lines = out(exe, "chain", "cpu", MKW_TEX_ALIAS="1")
    assert "B owned 1 dirty 1 gen 4 seq 9 fence 40 copies 1" in lines
    assert "init 11" in lines
    assert lines[-1] == "C owned 0 dirty 0 fence 0 copies 1"


@pytest.mark.parametrize("mode", ["drop", "levels", "layers", "mixed", "no-cb", "no-buffer"])
def test_released_alias_without_a_full_copy_does_not_claim_ownership(exe: Path, mode: str) -> None:
    lines = out(exe, "chain", mode, MKW_TEX_ALIAS="1")
    assert "init 10" in lines
    assert "B owned 0 dirty 0 gen 0 seq 0 fence 0 copies 0" in lines
    assert "destroy_idle 1" in lines
