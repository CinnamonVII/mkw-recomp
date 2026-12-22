"""Texture cache key folding and sRGB / UNORM twin sharing in runtime/gfx/vk/tex/vk_texture.c (key_format, make_key,
same_but_swizzle), together with entry_of (vk_tex_alias.c) and slot_resolve (vk_tex_slots.c), cut from the real
sources with the texture hash tables scripted:

- uncompressed 8-bit sRGB / UNORM twins (RGBA8, RGBX8, BGRX8, BGRA8) fold onto one TexKey, while compressed sRGB
  formats (BC7, ASTC) and formats with different alpha semantics (RGBA8 vs RGBX8) keep separate keys.
- MKW's Television / AdBoardMovie pattern (#537, #598): rendering the fade overlay to an RGBA8_SRGB (0x38) descriptor
  and video frames to an RGBA8 (0x25) descriptor at the same address shares one UNORM VkImage regardless of which
  descriptor is created first; sampling through either slot resolves that image with its own UNORM / sRGB format view,
  and storage usage + copy format compatibility stay identical in both creation orders.

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_texture.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
TEXTURE = ROOT / "runtime/gfx/vk/tex/vk_texture.c"
ALIAS = ROOT / "runtime/gfx/vk/tex/vk_tex_alias.c"
SLOTS = ROOT / "runtime/gfx/vk/tex/vk_tex_slots.c"
IMAGE = ROOT / "runtime/gfx/vk/tex/vk_tex_image.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    VK_FORMAT_UNDEFINED = 0,
    VK_FORMAT_R8_UNORM = 9,
    VK_FORMAT_R8_SRGB = 15,
    VK_FORMAT_R8G8_UNORM = 16,
    VK_FORMAT_R8G8_SRGB = 22,
    VK_FORMAT_R8G8B8A8_UNORM = 37,
    VK_FORMAT_R8G8B8A8_SRGB = 43,
    VK_FORMAT_B8G8R8A8_UNORM = 44,
    VK_FORMAT_B8G8R8A8_SRGB = 50,
    VK_FORMAT_A8B8G8R8_UNORM_PACK32 = 51,
    VK_FORMAT_A8B8G8R8_SRGB_PACK32 = 57,
    VK_FORMAT_BC7_UNORM_BLOCK = 145,
    VK_FORMAT_BC7_SRGB_BLOCK = 146,
} VkFormat;

enum {
    VK_IMAGE_USAGE_STORAGE_BIT = 1 << 3,
    NVN_TEXTURE_FLAGS_COMPRESSIBLE = 1 << 1,
    NVN_TEXTURE_FLAGS_IMAGE = 1 << 7,
    NVN_TEXTURE_FLAGS_ADAPTIVE_ZCULL = 1 << 8,
    NVN_TEXTURE_FLAGS_ZCULL_SUPPORT_STENCIL = 1 << 9,
};
enum {
    NVN_TEXTURE_SWIZZLE_ZERO = 0,
    NVN_TEXTURE_SWIZZLE_ONE = 1,
    NVN_TEXTURE_SWIZZLE_R = 2,
    NVN_TEXTURE_SWIZZLE_G = 3,
    NVN_TEXTURE_SWIZZLE_B = 4,
    NVN_TEXTURE_SWIZZLE_A = 5,
};

typedef struct {
    int target, format, flags, samples;
    uint32_t width, height, depth, levels, stride;
    signed int pkg_block_h : 8;
    unsigned int swizzle_r : 3, swizzle_g : 3, swizzle_b : 3, swizzle_a : 3, swizzle_pad : 12;
} nvn_texdesc;

typedef struct {
    void *mem;
    nvn_texdesc d;
    uint8_t has_layout, layout[8];
    struct { uint64_t size; } L;
} tex_t;

typedef struct {
    uint8_t set_levels : 1, set_layers : 1, set_format : 1, set_target : 1, set_swizzle : 1, set_dsmode : 1, dsmode : 2;
    uint8_t base_level, nlevels, target;
    uint16_t min_layer, nlayers, format;
    uint8_t swz[4], pad1[2];
} view_t;

typedef struct {
    uint64_t addr;
    nvn_texdesc d;
    uint8_t has_layout, layout[8], pad[7];
} TexKey;

typedef struct {
    VkFormat vk, ideal;
} TexVkFormat;

typedef struct {
    uint64_t image, addr;
    VkFormat format;
    uint32_t usage;
    uint32_t width, height, depth, levels, layers, samples;
    uint8_t mirrored, gpu_owned, swz[4];
} VkTexImage;

typedef struct Tex {
    VkTexImage pub;
    TexKey key;
    tex_t t;
    uint32_t wgen, n_up, seen;
    int uploaded, released;
    uint8_t pf;
    struct Tex *next_at;
    int id;
} Tex;

typedef struct {
    Tex *ce;
    uint32_t cgen, cepoch;
    view_t cview;
    uint8_t chas_view, used, has_view;
    view_t v;
    tex_t t;
} TexSlot;

static int tex_vk_format(int nvn_format, TexVkFormat *o) {
    memset(o, 0, sizeof *o);
    switch (nvn_format) {
    case 0x25: case 0x6D: o->vk = o->ideal = VK_FORMAT_R8G8B8A8_UNORM; return 1;
    case 0x38: case 0x37: o->vk = o->ideal = VK_FORMAT_R8G8B8A8_SRGB; return 1;
    case 0x99: case 0x9A: o->vk = o->ideal = VK_FORMAT_B8G8R8A8_UNORM; return 1;
    case 0x9B: case 0x9C: o->vk = o->ideal = VK_FORMAT_B8G8R8A8_SRGB; return 1;
    case 0x4D: o->vk = o->ideal = VK_FORMAT_BC7_UNORM_BLOCK; return 1;
    case 0x4E: o->vk = o->ideal = VK_FORMAT_BC7_SRGB_BLOCK; return 1;
    default: return 0;
    }
}

#include "twin.inc"
#include "key.inc"

// Scripted hash maps and texture cache hooks for entry_of + slot_resolve
static Tex *entries[32];
static int nentries;
static struct { uint64_t addr; Tex *head; } addr_heads[32];
static int nheads;
static int by_key, by_addr;

static void *nvn_hm_get(void *m, const void *k) {
    if (m == &by_key) {
        for (int i = 0; i < nentries; i++)
            if (entries[i] && !memcmp(&entries[i]->key, k, sizeof(TexKey))) return entries[i];
        return NULL;
    }
    uint64_t a = *(const uint64_t *)k;
    for (int i = 0; i < nheads; i++)
        if (addr_heads[i].addr == a) return addr_heads[i].head;
    return NULL;
}

static void nvn_hm_put(void *m, const void *k, Tex *v) {
    if (m == &by_key) {
        for (int i = 0; i < nentries; i++)
            if (entries[i] && !memcmp(&entries[i]->key, k, sizeof(TexKey))) { entries[i] = v; return; }
        entries[nentries++] = v;
        return;
    }
    uint64_t a = *(const uint64_t *)k;
    for (int i = 0; i < nheads; i++)
        if (addr_heads[i].addr == a) { addr_heads[i].head = v; return; }
    addr_heads[nheads].addr = a, addr_heads[nheads++].head = v;
}

uint32_t submit_epoch = 1000;
static int tex_alias = 1, created;
int nreleased, n_alias_copied, n_alias_upload, n_alias_uninit;
enum { PERF_CNT_TEX_NEW, PERF_CNT_TEX_ALIAS };
static void perf_count(int c) { (void)c; }
static int cfg_bool(const char *k) { (void)k; return 1; }
static const char *cfg_get(const char *k) { (void)k; return NULL; }
static uint64_t gfx_frame_next(void) { return 0; }
static void rt_log(const char *f, ...) { (void)f; }
static void tex_gen_bump(uint64_t a) { (void)a; }
static void tex_track_add(const Tex *e) { (void)e; }
static void tex_pf_first_use(Tex *e, uint32_t n) { (void)e, (void)n; }
static void rel_unlink(Tex *e) { (void)e; }
static void destroy_idle(Tex *e) { (void)e; }
static int alias_compatible(const Tex *e, const Tex *src) { (void)e, (void)src; return 0; }
static int alias_has_gpu_content(const Tex *src) { (void)src; return 0; }
static int released_match(const Tex *e, const Tex *src) { (void)e, (void)src; return 0; }
static void inherit_released(Tex *e, Tex *src) { (void)e, (void)src; }
static int alias_copy(Tex *e, const Tex *src) { (void)e, (void)src; return 0; }
static int vk_mem_changed(uint64_t a, uint64_t s, uint32_t g, uint32_t *now) { (void)a, (void)s, (void)g, *now = 1; return 0; }
static int vk_upload_begin(void) { return 0; }
static void vk_upload_end(void) {}
static void init_image(Tex *e, int cb) { (void)e, (void)cb; }

static int format_has_storage(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_B8G8R8A8_UNORM;
}

static Tex *create_tex(const tex_t *t, const TexKey *k, int defer) {
    (void)defer;
    TexVkFormat f;
    // Stub mirroring vk_tex_image.c image_format(); the real choice is tested in test_vk_tex_image.py.
    if (!tex_vk_format(k->d.format, &f)) return NULL;
    Tex *e = calloc(1, sizeof *e);
    e->id = ++created;
    e->key = *k;
    e->t = *t;
    e->pub.image = (uint64_t)e->id;
    e->pub.addr = k->addr;
    e->pub.format = f.vk;
    if (format_has_storage(f.vk)) e->pub.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    e->pub.width = t->d.width, e->pub.height = t->d.height, e->pub.levels = t->d.levels;
    e->pub.swz[0] = (uint8_t)t->d.swizzle_r;
    e->pub.swz[1] = (uint8_t)t->d.swizzle_g;
    e->pub.swz[2] = (uint8_t)t->d.swizzle_b;
    e->pub.swz[3] = (uint8_t)t->d.swizzle_a;
    if (!(e->pub.swz[0] | e->pub.swz[1] | e->pub.swz[2] | e->pub.swz[3]))
        e->pub.swz[0] = NVN_TEXTURE_SWIZZLE_R, e->pub.swz[1] = NVN_TEXTURE_SWIZZLE_G,
        e->pub.swz[2] = NVN_TEXTURE_SWIZZLE_B, e->pub.swz[3] = NVN_TEXTURE_SWIZZLE_A;
    return e;
}

#include "entry.inc"
#include "slot.inc"

static tex_t mk_tex(uint64_t addr, int fmt, int flags, uint32_t w, uint32_t h, uint32_t levels) {
    tex_t t;
    memset(&t, 0, sizeof t);
    t.mem = (void *)(uintptr_t)addr;
    t.d.target = 1;
    t.d.format = fmt;
    t.d.flags = flags;
    t.d.width = w, t.d.height = h, t.d.depth = 1, t.d.levels = levels;
    t.d.swizzle_r = NVN_TEXTURE_SWIZZLE_R;
    t.d.swizzle_g = NVN_TEXTURE_SWIZZLE_G;
    t.d.swizzle_b = NVN_TEXTURE_SWIZZLE_B;
    t.d.swizzle_a = NVN_TEXTURE_SWIZZLE_A;
    t.L.size = (uint64_t)w * h * 4;
    return t;
}

static void reset(void) {
    for (int i = 0; i < nentries; i++) free(entries[i]);
    nentries = nheads = created = 0;
}

int main(int argc, char **argv) {
    (void)argc;
    const char *s = argv[1];
    if (!strcmp(s, "keys")) {
        int pairs[][2] = {{0x38, 0x25}, {0x37, 0x6D}, {0x9B, 0x99}, {0x9C, 0x9A}};
        for (int i = 0; i < 4; i++) {
            tex_t a = mk_tex(0x80001000ull, pairs[i][0], NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
            tex_t b = mk_tex(0x80001000ull, pairs[i][1], NVN_TEXTURE_FLAGS_IMAGE, 640, 360, 10);
            TexKey ka, kb;
            make_key(&a, &ka), make_key(&b, &kb);
            printf("twin %#x %#x same %d\n", pairs[i][0], pairs[i][1], !memcmp(&ka, &kb, sizeof ka));
        }
        int apart[][2] = {{0x4E, 0x4D}, {0x8E, 0x80}, {0x38, 0x37}, {0x25, 0x6D}};
        for (int i = 0; i < 4; i++) {
            tex_t a = mk_tex(0x80001000ull, apart[i][0], 0, 640, 360, 10);
            tex_t b = mk_tex(0x80001000ull, apart[i][1], 0, 640, 360, 10);
            TexKey ka, kb;
            make_key(&a, &ka), make_key(&b, &kb);
            printf("apart %#x %#x same %d\n", apart[i][0], apart[i][1], !memcmp(&ka, &kb, sizeof ka));
        }
    } else if (!strcmp(s, "tv_srgb_first")) {
        // MKW Television (#537, #598): fade renders RGBA8_SRGB (0x38) first, then MovieRenderer renders RGBA8 (0x25)
        reset();
        tex_t srgb = mk_tex(0x80002000ull, 0x38, NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
        tex_t unorm = mk_tex(0x80002000ull, 0x25, NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
        Tex *e1 = entry_of(&srgb);
        Tex *e2 = entry_of(&unorm);
        tex_t dst = mk_tex(0x80009000ull, 0x25, NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
        Tex *ed = entry_of(&dst);
        TexSlot sl_srgb = {.used = 1, .t = srgb};
        TexSlot sl_unorm = {.used = 1, .t = unorm};
        view_t vs, vu;
        int hvs, hvu;
        Tex *rs = slot_resolve(&sl_srgb, &vs, &hvs);
        Tex *ru = slot_resolve(&sl_unorm, &vu, &hvu);
        printf("created %d same_entry %d img_fmt %d storage %d copy_same_fmt %d\n", created, e1 == e2,
               (int)e1->pub.format, !!(e1->pub.usage & VK_IMAGE_USAGE_STORAGE_BIT), e1->pub.format == ed->pub.format);
        printf("slot_srgb same %d hv %d set_fmt %d fmt %#x\n", rs == e1, hvs, vs.set_format, vs.format);
        printf("slot_unorm same %d hv %d set_fmt %d fmt %#x\n", ru == e1, hvu, vu.set_format, vu.format);
    } else if (!strcmp(s, "tv_unorm_first")) {
        reset();
        tex_t unorm = mk_tex(0x80003000ull, 0x25, NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
        tex_t srgb = mk_tex(0x80003000ull, 0x38, NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
        Tex *e1 = entry_of(&unorm);
        Tex *e2 = entry_of(&srgb);
        tex_t dst = mk_tex(0x80009000ull, 0x25, NVN_TEXTURE_FLAGS_COMPRESSIBLE, 640, 360, 10);
        Tex *ed = entry_of(&dst);
        TexSlot sl_srgb = {.used = 1, .t = srgb};
        TexSlot sl_unorm = {.used = 1, .t = unorm};
        view_t vs, vu;
        int hvs, hvu;
        Tex *rs = slot_resolve(&sl_srgb, &vs, &hvs);
        Tex *ru = slot_resolve(&sl_unorm, &vu, &hvu);
        printf("created %d same_entry %d img_fmt %d storage %d copy_same_fmt %d\n", created, e1 == e2,
               (int)e1->pub.format, !!(e1->pub.usage & VK_IMAGE_USAGE_STORAGE_BIT), e1->pub.format == ed->pub.format);
        printf("slot_srgb same %d hv %d set_fmt %d fmt %#x\n", rs == e1, hvs, vs.set_format, vs.format);
        printf("slot_unorm same %d hv %d set_fmt %d fmt %#x\n", ru == e1, hvu, vu.set_format, vu.format);
    } else if (!strcmp(s, "swizzle")) {
        tex_t a = mk_tex(0x80004000ull, 0x38, 0, 640, 360, 1);
        tex_t b = mk_tex(0x80004000ull, 0x25, 0, 640, 360, 1);
        b.d.swizzle_a = NVN_TEXTURE_SWIZZLE_ONE;
        TexKey ka, kb;
        make_key(&a, &ka), make_key(&b, &kb);
        printf("same_key %d same_but_swizzle %d\n", !memcmp(&ka, &kb, sizeof ka), same_but_swizzle(&ka, &kb));
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "twin.inc": srccut.function(IMAGE, "VkFormat vk_srgb_twin("),
        "key.inc": srccut.between(TEXTURE, "#define KEY_FREE_FLAGS", "// MNG nvn_mtl.m tex_mirrored:"),
        "entry.inc": srccut.function(ALIAS, "Tex *entry_of("),
        "slot.inc": srccut.function(SLOTS, "static Tex *slot_resolve("),
    }
    flags = ("-std=gnu11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function")
    return srccut.build(tmp_path_factory.mktemp("vk_texture"), HARNESS, cuts, flags=flags)


def out(exe: Path, case: str) -> list[str]:
    r = srccut.run(exe, case)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_srgb_unorm_twins_share_one_key(exe: Path) -> None:
    assert out(exe, "keys") == [
        "twin 0x38 0x25 same 1",
        "twin 0x37 0x6d same 1",
        "twin 0x9b 0x99 same 1",
        "twin 0x9c 0x9a same 1",
        "apart 0x4e 0x4d same 0",
        "apart 0x8e 0x80 same 0",
        "apart 0x38 0x37 same 0",
        "apart 0x25 0x6d same 0",
    ]


def test_television_both_orders_share_one_unorm_image_with_storage_and_copies(exe: Path) -> None:
    want = [
        "created 2 same_entry 1 img_fmt 37 storage 1 copy_same_fmt 1",
        "slot_srgb same 1 hv 1 set_fmt 1 fmt 0x38",
        "slot_unorm same 1 hv 0 set_fmt 0 fmt 0",
    ]
    assert out(exe, "tv_srgb_first") == want
    assert out(exe, "tv_unorm_first") == want


def test_same_but_swizzle_matches_across_srgb_twin(exe: Path) -> None:
    assert out(exe, "swizzle") == ["same_key 0 same_but_swizzle 1"]
