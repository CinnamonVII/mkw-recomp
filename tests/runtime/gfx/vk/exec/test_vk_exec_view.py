"""Sampled and storage image views of runtime/gfx/vk/exec/vk_exec_view.c (get_view), cut from the real source with
vkCreateImageView printing the view it is asked for (format, type, levels, layers, the usage it narrows to):

- the levels of an image whose first levels were dropped (huge textures on Adreno / Turnip, 4a5fa6a1): NVN levels map
  to image levels, and a view that starts in the dropped ones starts at level 0.
- a storage view the shader declares R32 (MKW's compute atomics on RGBA8) is an R32_UINT view of a 32-bit texel image
  unless the image lists its view formats (4d8830fb); a sampled view in the sRGB twin of the image's format samples
  through it (the cup movies' grey); a view in another format narrows its usage, so it does not inherit the image's
  STORAGE usage that RGBA8_SRGB lacks on RADV (6b8e8ea3).
- storage views: one level, a cube as a 2D array, none on an image without STORAGE usage or multisampled.
- MKW_TEX_QUALITY=half starts sampled views of the game's textures a level down, counting levels dropped at creation,
  never on a render target or a view that narrowed its levels.

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_view.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/exec/vk_exec_view.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Vulkan's values where the code compares ranges of them
typedef int VkFormat;
enum { VK_FORMAT_R8G8B8A8_UNORM = 37, VK_FORMAT_R8G8B8A8_SRGB = 43, VK_FORMAT_A2B10G10R10_SINT_PACK32 = 69,
       VK_FORMAT_R16G16_UNORM = 77, VK_FORMAT_R16G16_SFLOAT = 83, VK_FORMAT_R16G16B16A16_SFLOAT = 97,
       VK_FORMAT_R32_UINT = 98, VK_FORMAT_R32_SFLOAT = 100, VK_FORMAT_B10G11R11_UFLOAT_PACK32 = 122,
       VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 = 123, VK_FORMAT_BC1_RGB_SRGB_BLOCK = 132,
       VK_FORMAT_BC7_SRGB_BLOCK = 146 };
typedef int VkImageViewType, VkImageType, VkComponentSwizzle, VkResult;
enum { VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE,
       VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY };
enum { VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D };
enum { VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_R,
       VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A };
typedef uint32_t VkImageAspectFlags, VkImageUsageFlags;
enum { VK_IMAGE_ASPECT_COLOR_BIT = 1, VK_IMAGE_ASPECT_DEPTH_BIT = 2, VK_IMAGE_ASPECT_STENCIL_BIT = 4 };
enum { VK_IMAGE_USAGE_SAMPLED_BIT = 4, VK_IMAGE_USAGE_STORAGE_BIT = 8, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT = 16,
       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT = 32 };
enum { VK_SUCCESS, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO };
typedef uintptr_t VkImage, VkImageView;
#define VK_NULL_HANDLE 0
typedef struct { int sType; const void *pNext; VkImageUsageFlags usage; } VkImageViewUsageCreateInfo;
typedef struct {
    int sType; const void *pNext; VkImage image; VkImageViewType viewType; VkFormat format;
    struct { VkComponentSwizzle r, g, b, a; } components;
    struct { VkImageAspectFlags aspectMask; uint32_t baseMipLevel, levelCount, baseArrayLayer, layerCount; } subresourceRange;
} VkImageViewCreateInfo;
enum { NVN_TEXTURE_SWIZZLE_ZERO, NVN_TEXTURE_SWIZZLE_ONE, NVN_TEXTURE_SWIZZLE_R, NVN_TEXTURE_SWIZZLE_G,
       NVN_TEXTURE_SWIZZLE_B, NVN_TEXTURE_SWIZZLE_A };
enum { NVN_TEXTURE_DEPTH_STENCIL_MODE_DEPTH, NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL };
typedef struct {
    VkImage image; VkFormat format; VkImageType type; VkImageViewType view_type; VkImageUsageFlags usage;
    uint32_t samples, levels, layers, width, height, drop, aspect;
    uint8_t swz[4], chan[4], alpha_one, listed, block_views, astc_store;
} VkTexImage;
typedef struct {
    uint8_t set_levels, set_layers, set_swizzle, set_format, set_dsmode;
    uint32_t base_level, nlevels, min_layer, nlayers, dsmode;
    uint8_t swz[4];
    int format;
} view_t;
typedef struct { VkFormat vk; } TexVkFormat;
static int tex_vk_format(int f, TexVkFormat *o) { o->vk = f; return 1; }   // the NVN format as its Vulkan one
static VkFormat vk_srgb_twin(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_UNORM ? VK_FORMAT_R8G8B8A8_SRGB : f == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : 0;
}
typedef struct { uint32_t klen; int n; uint8_t keys[8][64]; void *vals[8]; } nvn_hmap;
static void nvn_hm_init(nvn_hmap *m, uint32_t k) { m->klen = k, m->n = 0; }
static void *nvn_hm_get(nvn_hmap *m, const void *k) {
    for (int i = 0; i < m->n; i++)
        if (!memcmp(m->keys[i], k, m->klen)) return m->vals[i];
    return NULL;
}
static void nvn_hm_put(nvn_hmap *m, const void *k, void *v) {
    if (m->n < 8) memcpy(m->keys[m->n], k, m->klen), m->vals[m->n++] = v;
}
static void *nvn_hm_del(nvn_hmap *m, const void *k) {
    for (int i = 0; i < m->n; i++)
        if (!memcmp(m->keys[i], k, m->klen)) {
            void *v = m->vals[i];
            m->n--;
            if (i < m->n) memcpy(m->keys[i], m->keys[m->n], m->klen), m->vals[i] = m->vals[m->n];
            return v;
        }
    return NULL;
}
static void vk_bl_view_gone(VkImageView v) { (void)v; }
static void vk_defer_view(VkImageView v) { (void)v; }
typedef int PlatMutex;
#define PLAT_MUTEX_INIT 0
static int g_xlocks, g_slocks;
static void plat_mutex_lock(PlatMutex *m) { (void)m; g_xlocks++; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static void plat_mutex_lock_shared(PlatMutex *m) { (void)m; g_slocks++; }
static void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; }
static const char *cfg_value(const char *k) { return getenv(k) ? getenv(k) : "full"; }
enum { W_LISTED_R32 };
#define warn_once(w, ...) printf("warn\n")
static void rt_fatal(const char *f, ...) { printf("fatal %s\n", f); exit(3); }
static struct { int device; } ctx;
static typeof(ctx) *vk_ctx(void) { return &ctx; }
static VkResult vkCreateImageView(int dev, const VkImageViewCreateInfo *ci, const void *a, VkImageView *out) {
    (void)dev, (void)a;
    static VkImageView next = 1;
    const VkImageViewUsageCreateInfo *u = ci->pNext;
    printf("view format %d type %d levels %u+%u layers %u+%u usage %s\n", ci->format, ci->viewType,
           ci->subresourceRange.baseMipLevel, ci->subresourceRange.levelCount, ci->subresourceRange.baseArrayLayer,
           ci->subresourceRange.layerCount, !u ? "image's" : u->usage == VK_IMAGE_USAGE_STORAGE_BIT ? "storage" : "sampled");
    *out = next++;
    return VK_SUCCESS;
}
typedef struct VkExec VkExec;

#include "view.inc"

int main(int argc, char **argv) {
    (void)argc;
    // a 512x512 RGBA8 2D image of 10 levels, sampled and storage
    VkTexImage img = {1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 1, 10, 1, 512, 512, 0,
                      VK_IMAGE_ASPECT_COLOR_BIT, {2, 3, 4, 5}, {0}, 0, 0, 0, 0};
    view_t v = {0};
    int hv = 0, storage = 0, both = 0;
    uint16_t rtype = 3;   // 2D
    uint8_t res_format = 0;
    for (int i = 2; argv[1][0] && i < argc; i++) {
        const char *a = argv[i];
        if (!strncmp(a, "drop=", 5)) img.drop = (uint32_t)atoi(a + 5), img.levels = 10 - img.drop;
        else if (!strncmp(a, "levels=", 7)) hv = 1, v.set_levels = 1, sscanf(a + 7, "%u+%u", &v.base_level, &v.nlevels);
        else if (!strcmp(a, "storage")) storage = 1;
        else if (!strcmp(a, "both")) both = 1, img.levels = 1, img.astc_store = 1;
        else if (!strcmp(a, "r32")) res_format = 11;
        else if (!strcmp(a, "listed")) img.listed = 1;
        else if (!strcmp(a, "srgb")) hv = 1, v.set_format = 1, v.format = VK_FORMAT_R8G8B8A8_SRGB;
        else if (!strcmp(a, "no-storage-usage")) img.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        else if (!strcmp(a, "target")) img.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        else if (!strcmp(a, "cube")) img.view_type = VK_IMAGE_VIEW_TYPE_CUBE, img.layers = 6, rtype = 5;
        else if (!strcmp(a, "ms")) img.samples = 4;
        else if (!strcmp(a, "astc-bc1")) img.format = VK_FORMAT_BC1_RGB_SRGB_BLOCK, img.astc_store = 1;
        else if (!strcmp(a, "astc-bc7")) img.format = VK_FORMAT_BC7_SRGB_BLOCK, img.astc_store = 1;
        else if (!strcmp(a, "astc-srgb")) img.format = VK_FORMAT_R8G8B8A8_SRGB, img.astc_store = 1;
        else if (!strcmp(a, "tls")) {
            VkImageView v1 = get_view(NULL, &img, &v, hv, rtype, 0, res_format);
            int x1 = g_xlocks, s1 = g_slocks;
            g_xlocks = g_slocks = 0;
            VkImageView v2 = get_view(NULL, &img, &v, hv, rtype, 0, res_format);   // TLS hit: 0 locks
            int x2 = g_xlocks, s2 = g_slocks;
            memset(view_tls, 0, sizeof view_tls);
            g_xlocks = g_slocks = 0;
            VkImageView v3 = get_view(NULL, &img, &v, hv, rtype, 0, res_format);   // shared-lock hit: 0 exclusive locks
            int x3 = g_xlocks, s3 = g_slocks;
            vk_exec_image_gone(img.image);
            uint32_t ep_after = view_epoch;
            g_xlocks = g_slocks = 0;
            VkImageView v4 = get_view(NULL, &img, &v, hv, rtype, 0, res_format);   // invalidated: recreated
            printf("tls %d %d:%d %d:%d %d:%d %u %d\n",
                   v1 == v2 && v2 == v3 && v4 != v1, x1, s1, x2, s2, x3, s3, ep_after, g_xlocks > 0);
            return 0;
        }
    }
    if (both) {
        VkImageView sv = get_view(NULL, &img, &v, hv, rtype, 1, res_format);
        VkImageView tv = get_view(NULL, &img, &v, hv, rtype, 0, res_format);
        printf("handles %llu %llu\n", (unsigned long long)sv, (unsigned long long)tv);
        return 0;
    }
    VkImageView view = get_view(NULL, &img, &v, hv, rtype, storage, res_format);
    if (!view) printf("none\n");
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = (
        srccut.between(SOURCE, "typedef struct {\n    VkImage image;", "_Static_assert(sizeof(ViewKey)")
        + srccut.function(SOURCE, "static VkImageViewType res_view_type(")
        + srccut.function(SOURCE, "static VkComponentSwizzle swz_of(")
        + srccut.function(SOURCE, "VkImageAspectFlags vk_exec_view_aspect(")
        + srccut.between(SOURCE, "typedef struct ViewNode", "// An image view of a registered texture for a shader")
        + srccut.between(SOURCE, "static int texel32(", "int vk_exec_res_numeric(")
        + srccut.function(SOURCE, "static VkImageView get_view(")
        + srccut.function(SOURCE, "void vk_exec_image_gone(")
    )
    flags = ("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function")
    return srccut.build(tmp_path_factory.mktemp("vk_exec_view"), HARNESS, {"view.inc": cut}, flags=flags)


def view(exe: Path, *args: str, quality: str = "") -> str:
    old = os.environ.pop("MKW_TEX_QUALITY", None)
    if quality:
        os.environ["MKW_TEX_QUALITY"] = quality
    try:
        r = srccut.run(exe, "x", *args)
    finally:
        os.environ.pop("MKW_TEX_QUALITY", None)
        if old is not None:
            os.environ["MKW_TEX_QUALITY"] = old
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


RGBA8, SRGB, R32UI, BC1_SRGB, BC7_SRGB = 37, 43, 98, 132, 146


@pytest.mark.parametrize(
    ("args", "levels"),
    [
        (("drop=2",), "0+8"),  # the whole kept chain
        (("drop=2", "levels=3+2"), "1+2"),  # NVN levels 3-4: image levels 1-2
        (("drop=2", "levels=1+4"), "0+3"),  # starts in the dropped ones: from 0, to NVN level 4
        (("levels=3+2",), "3+2"),
    ],
)
def test_levels_of_an_image_with_dropped_levels(exe: Path, args: tuple[str, ...], levels: str) -> None:
    assert f"levels {levels} " in view(exe, *args)


def test_an_r32_storage_view_of_rgba8_reads_uint_texels(exe: Path) -> None:
    assert view(exe, "storage", "r32") == f"view format {R32UI} type 1 levels 0+1 layers 0+1 usage storage"


def test_a_listed_image_keeps_its_format_and_says_so(exe: Path) -> None:
    assert (
        view(exe, "storage", "r32", "listed") == f"warn\nview format {RGBA8} type 1 levels 0+1 layers 0+1 usage image's"
    )


def test_a_sampled_srgb_view_samples_through_the_twin_without_storage_usage(exe: Path) -> None:
    assert view(exe, "srgb") == f"view format {SRGB} type 1 levels 0+10 layers 0+1 usage sampled"


def test_storage_views(exe: Path) -> None:
    assert view(exe, "storage", "cube") == f"view format {RGBA8} type 5 levels 0+1 layers 0+6 usage image's"
    assert view(exe, "storage", "no-storage-usage") == "none"
    assert view(exe, "storage", "ms") == "none"


@pytest.mark.parametrize(
    ("args", "levels"),
    [((), "1+9"), (("drop=1",), "0+9"), (("target",), "0+10"), (("levels=0+10",), "0+10")],
)
def test_half_texture_quality(exe: Path, args: tuple[str, ...], levels: str) -> None:
    # a level down; not again for a level dropped at creation, a render target or a view that narrowed its levels
    assert f"levels {levels} " in view(exe, *args, quality="half")


@pytest.mark.parametrize(("flag", "fmt"), [("astc-bc1", BC1_SRGB), ("astc-bc7", BC7_SRGB), ("astc-srgb", SRGB)])
def test_astc_direct_store_sampled_view_narrows_usage(exe: Path, flag: str, fmt: int) -> None:
    assert view(exe, flag) == f"view format {fmt} type 1 levels 0+10 layers 0+1 usage sampled"


def test_storage_and_sampled_views_do_not_share_cache_entry(exe: Path) -> None:
    out = view(exe, "both").splitlines()
    assert out == [
        f"view format {RGBA8} type 1 levels 0+1 layers 0+1 usage storage",
        f"view format {RGBA8} type 1 levels 0+1 layers 0+1 usage sampled",
        "handles 1 2",
    ]


def test_get_view_uses_tls_then_shared_lock_and_invalidates_on_image_gone(exe: Path) -> None:
    lines = view(exe, "tls").splitlines()
    assert lines[-1] == "tls 1 1:1 0:0 0:1 2 1"
