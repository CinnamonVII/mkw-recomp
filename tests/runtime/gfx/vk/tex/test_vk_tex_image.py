"""The pieces of the texture image maker (runtime/gfx/vk/tex/vk_tex_image.c) that decide without a GPU, cut from the
real source and built against a stand-in Vulkan (the names the cuts use, no headers, so the CI runs it too):

- tex_drop: Adreno / Turnip cuts 2D images of 8192 texels or more to 1024 (MKW_TEX_MAX), the Odin 2's 5.5 GiB of
  sparse terrain at the first race (4a5fa6a1); other GPUs keep them whole, 3D and multisampled images always.
- tex_quality_drop: re-encoded ASTC textures of 1024-4095 texels lose MKW_TEX_DROP top levels (auto: from the GPU's
  type and VRAM), the menu's Texture quality 1 or 2 from any size, never below a 32-texel level (4cc60a2e).
- usage_ok: an image the driver refuses with its usages together is refused (#174, R8G8_UNORM with STORAGE and an
  sRGB twin in its view list on ANV), and one past the query's maxExtent / mips / layers / samples is refused before
  vkCreateImage fails (319006e2: the old check took the VkResult alone); the driver is asked once per kind of image,
  not once per shape.
- vk_format_numeric: compute images with an integer format are read as integer images (4d8830fb).
- vk_srgb_twin and vk_texture_view_format: a listed render target is viewed in its own format or its twin only.
- image_format: folded sRGB / UNORM twins create their VkImage in the key's UNORM format (RGBA8_SRGB -> R8G8B8A8_UNORM,
  RGBX8_SRGB -> RGBX8), while compressed sRGB formats (BC7_SRGB) keep their own format.
- image_never_fits: an image larger than every heap fails without the out-of-memory relief (#1244: an RX 580's 22.9 GB
  terrain array with sparse images off trimmed every texture and waited for the GPU each frame, 3 fps).
- vma_image: without a custom texture pool, tries VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT pinned to the preferred
  memory type first before falling back to an unrestricted vmaCreateImage.

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_image.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/tex/vk_tex_image.c"
TEXTURE = ROOT / "runtime/gfx/vk/tex/vk_texture.c"

HARNESS = r"""
#include <assert.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    VK_FORMAT_UNDEFINED = 0, VK_FORMAT_R8_UNORM = 9, VK_FORMAT_R8_SRGB = 15, VK_FORMAT_R8G8_UNORM = 16,
    VK_FORMAT_R8G8_SRGB = 22, VK_FORMAT_R8G8B8A8_UNORM = 37, VK_FORMAT_R8G8B8A8_SRGB = 43,
    VK_FORMAT_B8G8R8A8_UNORM = 44, VK_FORMAT_B8G8R8A8_SRGB = 50, VK_FORMAT_A8B8G8R8_UNORM_PACK32 = 51,
    VK_FORMAT_A8B8G8R8_SRGB_PACK32 = 57, VK_FORMAT_R16_UNORM = 70, VK_FORMAT_R32_SFLOAT = 100,
    VK_FORMAT_R8_UINT = 13, VK_FORMAT_R8G8_UINT = 20, VK_FORMAT_R8G8B8A8_UINT = 41, VK_FORMAT_R16_UINT = 74,
    VK_FORMAT_R16G16_UINT = 81, VK_FORMAT_R16G16B16A16_UINT = 95, VK_FORMAT_R32_UINT = 98, VK_FORMAT_R32G32_UINT = 101,
    VK_FORMAT_R32G32B32A32_UINT = 107, VK_FORMAT_A2B10G10R10_UINT_PACK32 = 62, VK_FORMAT_R8_SINT = 14,
    VK_FORMAT_R8G8_SINT = 21, VK_FORMAT_R8G8B8A8_SINT = 42, VK_FORMAT_R16_SINT = 75, VK_FORMAT_R16G16_SINT = 82,
    VK_FORMAT_R16G16B16A16_SINT = 96, VK_FORMAT_R32_SINT = 99, VK_FORMAT_R32G32_SINT = 102,
    VK_FORMAT_R32G32B32A32_SINT = 108, VK_FORMAT_BC7_UNORM_BLOCK = 145, VK_FORMAT_BC7_SRGB_BLOCK = 146,
} VkFormat;
typedef enum { VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D } VkImageType;
typedef enum { VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TILING_LINEAR } VkImageTiling;
typedef enum { VK_SUCCESS = 0, VK_ERROR_FORMAT_NOT_SUPPORTED = -11 } VkResult;
typedef enum { VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2 } VkPhysicalDeviceType;
typedef enum {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2 = 1, VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2 = 2,
} VkStructureType;
typedef uint32_t VkImageUsageFlags, VkImageCreateFlags, VkSampleCountFlags, VkMemoryHeapFlags;
enum { VK_IMAGE_USAGE_SAMPLED_BIT = 4, VK_IMAGE_USAGE_STORAGE_BIT = 8, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1 };
typedef struct { uint32_t width, height, depth; } VkExtent3D;
typedef struct {
    VkStructureType sType; const void *pNext; VkImageCreateFlags flags; VkImageType imageType; VkFormat format;
    VkExtent3D extent; uint32_t mipLevels, arrayLayers; uint32_t samples; VkImageTiling tiling; VkImageUsageFlags usage;
} VkImageCreateInfo;
typedef struct {
    VkStructureType sType; const void *pNext; VkFormat format; VkImageType type; VkImageTiling tiling;
    VkImageUsageFlags usage; VkImageCreateFlags flags;
} VkPhysicalDeviceImageFormatInfo2;
typedef struct { VkExtent3D maxExtent; uint32_t maxMipLevels, maxArrayLayers; VkSampleCountFlags sampleCounts; }
    VkImageFormatProperties;
typedef struct { VkStructureType sType; void *pNext; VkImageFormatProperties imageFormatProperties; }
    VkImageFormatProperties2;
typedef struct {
    void *phys;
    struct { uint32_t vendorID; VkPhysicalDeviceType deviceType; } props;
    struct { uint32_t memoryHeapCount; struct { uint64_t size; VkMemoryHeapFlags flags; } memoryHeaps[2]; } mem_props;
} VkCtx;
typedef struct { int astc_bc7, alpha_one; VkFormat vk; } TexVkFormat;
typedef struct { int listed; VkFormat format, twin; } VkTexImage;
enum {
    NVN_TEXTURE_FLAGS_COMPRESSIBLE = 1 << 1,
    NVN_TEXTURE_FLAGS_IMAGE = 1 << 7,
    NVN_TEXTURE_FLAGS_ADAPTIVE_ZCULL = 1 << 8,
    NVN_TEXTURE_FLAGS_ZCULL_SUPPORT_STENCIL = 1 << 9,
};
typedef struct { int target, format, flags; } nvn_texdesc;
typedef struct { void *mem; nvn_texdesc d; uint8_t has_layout, layout[8]; } tex_t;
typedef struct { uint64_t addr; nvn_texdesc d; uint8_t has_layout, layout[8]; } TexKey;

static int tex_vk_format(int nvn_format, TexVkFormat *o) {
    memset(o, 0, sizeof *o);
    switch (nvn_format) {
    case 0x25: o->vk = VK_FORMAT_R8G8B8A8_UNORM; return 1;
    case 0x38: o->vk = VK_FORMAT_R8G8B8A8_SRGB; return 1;
    case 0x6D: o->vk = VK_FORMAT_R8G8B8A8_UNORM; o->alpha_one = 1; return 1;
    case 0x37: o->vk = VK_FORMAT_R8G8B8A8_SRGB; o->alpha_one = 1; return 1;
    case 0x4D: o->vk = VK_FORMAT_BC7_UNORM_BLOCK; return 1;
    case 0x4E: o->vk = VK_FORMAT_BC7_SRGB_BLOCK; return 1;
    default: return 0;
    }
}
enum { GFX_TYPE_FLOAT, GFX_TYPE_SINT, GFX_TYPE_UINT };
typedef int PlatMutex;
#define PLAT_MUTEX_INIT 0
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }

static VkCtx ctx;
static VkCtx *vk_ctx(void) { return &ctx; }
static const char *cfg_get(const char *k) { return getenv(k); }
static const char *cfg_value(const char *k) { const char *v = getenv(k); return v ? v : "full"; }
static void rt_log(const char *fmt, ...) { (void)fmt; }
static int auto_discrete = -1;
static unsigned long long auto_mib;
static uint32_t vk_default_tex_drop(int discrete, uint64_t vram_mib) {   // vk_defaults.c, tested on its own
    auto_discrete = discrete, auto_mib = (unsigned long long)vram_mib;
    return 1;
}
static int queries;
static VkResult vkGetPhysicalDeviceImageFormatProperties2(void *phys, const VkPhysicalDeviceImageFormatInfo2 *fi,
                                                          VkImageFormatProperties2 *p) {
    (void)phys;
    queries++;
    if (fi->format == VK_FORMAT_R8G8_UNORM && (fi->usage & VK_IMAGE_USAGE_STORAGE_BIT) && fi->pNext)
        return VK_ERROR_FORMAT_NOT_SUPPORTED;   // ANV, #174
    p->imageFormatProperties = (VkImageFormatProperties){{16384, 16384, 2048}, 15, 2048, 1 | 2 | 4};
    return VK_SUCCESS;
}

#include "tex_drop.inc"
#include "tex_quality_drop.inc"
#include "usage_ok.inc"
#include "numeric.inc"
#include "twin.inc"
#include "view_format.inc"
#include "make_key.inc"
#include "image_format.inc"

static VkImageCreateInfo image(VkFormat f, uint32_t w, uint32_t h, uint32_t mips) {
    return (VkImageCreateInfo){.imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {w, h, 1}, .mipLevels = mips,
                               .arrayLayers = 1, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL,
                               .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
}

static void usage(void) {
    int list = 1;
    VkImageCreateInfo ci = image(VK_FORMAT_R8G8_UNORM, 256, 256, 1);
    ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    ci.pNext = &list;
    assert(!usage_ok(&ci));                          // refused together (#174)
    ci.pNext = NULL;
    assert(usage_ok(&ci));                           // without the view list, taken
    ci = image(VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 9);
    assert(usage_ok(&ci));
    int asked = queries;
    ci.extent = (VkExtent3D){512, 512, 1}, ci.mipLevels = 10;
    assert(usage_ok(&ci) && queries == asked);       // another shape of the same kind: no new query
    ci.extent.width = 32768;
    assert(!usage_ok(&ci) && queries == asked);      // past maxExtent: refused from the kept limits
    ci.extent.width = 512, ci.mipLevels = 16;
    assert(!usage_ok(&ci));
    ci.mipLevels = 10, ci.arrayLayers = 4096;
    assert(!usage_ok(&ci));
    ci.arrayLayers = 1, ci.samples = 8;
    assert(!usage_ok(&ci));
    ci.samples = 4;
    assert(usage_ok(&ci) && queries == asked);
    ci.tiling = VK_IMAGE_TILING_LINEAR;
    assert(usage_ok(&ci) && queries == asked + 1);   // the tiling is part of the kind
}

static void formats(void) {
    assert(vk_format_numeric(VK_FORMAT_R32_UINT) == GFX_TYPE_UINT);
    assert(vk_format_numeric(VK_FORMAT_A2B10G10R10_UINT_PACK32) == GFX_TYPE_UINT);
    assert(vk_format_numeric(VK_FORMAT_R16G16_SINT) == GFX_TYPE_SINT);
    assert(vk_format_numeric(VK_FORMAT_R8G8B8A8_UNORM) == GFX_TYPE_FLOAT);
    assert(vk_format_numeric(VK_FORMAT_R32_SFLOAT) == GFX_TYPE_FLOAT);
    assert(vk_srgb_twin(VK_FORMAT_R8G8B8A8_UNORM) == VK_FORMAT_R8G8B8A8_SRGB);
    assert(vk_srgb_twin(VK_FORMAT_B8G8R8A8_SRGB) == VK_FORMAT_B8G8R8A8_UNORM);
    assert(vk_srgb_twin(VK_FORMAT_R16_UNORM) == VK_FORMAT_UNDEFINED);
    VkTexImage img = {0, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB};
    assert(vk_texture_view_format(&img, VK_FORMAT_R32_UINT) == VK_FORMAT_R32_UINT);   // not listed: any view
    img.listed = 1;
    assert(vk_texture_view_format(&img, VK_FORMAT_R8G8B8A8_SRGB) == VK_FORMAT_R8G8B8A8_SRGB);
    assert(vk_texture_view_format(&img, VK_FORMAT_R32_UINT) == VK_FORMAT_R8G8B8A8_UNORM);
}

static void imgfmt(void) {
    const struct { int nvn; VkFormat vk; int alpha_one; } cases[] = {
        {0x38, VK_FORMAT_R8G8B8A8_UNORM, 0},   // RGBA8_SRGB -> R8G8B8A8_UNORM (37)
        {0x25, VK_FORMAT_R8G8B8A8_UNORM, 0},   // RGBA8 -> R8G8B8A8_UNORM (37)
        {0x4E, VK_FORMAT_BC7_SRGB_BLOCK, 0},   // BC7_SRGB stays BC7_SRGB (compressed not folded)
        {0x37, VK_FORMAT_R8G8B8A8_UNORM, 1},   // RGBX8_SRGB -> RGBX8 (UNORM + alpha_one)
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        tex_t t = {.mem = (void *)(uintptr_t)0x80001000ull, .d = {.target = 1, .format = cases[i].nvn}};
        TexKey k;
        make_key(&t, &k);
        TexVkFormat f;
        assert(image_format(&t, &k, &f));
        assert(f.vk == cases[i].vk && f.alpha_one == cases[i].alpha_one);
    }
}

int main(int argc, char **argv) {
    const char *e = getenv("TEST_VENDOR"), *d = getenv("TEST_DISCRETE"), *v = getenv("TEST_VRAM_MIB");
    ctx.props.vendorID = e ? (uint32_t)strtoul(e, 0, 0) : 0x1002;
    ctx.props.deviceType = d && atoi(d) ? VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU : VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    ctx.mem_props.memoryHeapCount = 2;
    ctx.mem_props.memoryHeaps[0].size = 256ull << 20, ctx.mem_props.memoryHeaps[0].flags = 0;
    ctx.mem_props.memoryHeaps[1].size = (v ? strtoull(v, 0, 10) : 2048) << 20;
    ctx.mem_props.memoryHeaps[1].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    for (int i = 2; i + 4 < argc + 1 && !strcmp(argv[1], "drop"); i += 5)   // W H LEVELS TYPE SAMPLES ...
        printf("%u\n", tex_drop((VkImageType)atoi(argv[i + 3]), (uint32_t)atoi(argv[i]), (uint32_t)atoi(argv[i + 1]),
                                (uint32_t)atoi(argv[i + 2]), (uint32_t)atoi(argv[i + 4])));
    for (int i = 2; i + 3 < argc + 1 && !strcmp(argv[1], "qdrop"); i += 4) {   // W H LEVELS ASTC ...
        TexVkFormat f = {atoi(argv[i + 3])};
        printf("%u\n", tex_quality_drop(&f, (uint32_t)atoi(argv[i]), (uint32_t)atoi(argv[i + 1]), (uint32_t)atoi(argv[i + 2])));
    }
    if (!strcmp(argv[1], "qdrop")) printf("auto %d %llu\n", auto_discrete, auto_mib);
    if (!strcmp(argv[1], "usage")) usage(), puts("ok");
    if (!strcmp(argv[1], "formats")) formats(), puts("ok");
    if (!strcmp(argv[1], "imgfmt")) imgfmt(), puts("ok");
    return 0;
}
"""

CUTS = {
    "tex_drop.inc": "static uint32_t tex_drop(",
    "tex_quality_drop.inc": "static uint32_t tex_quality_drop(",
    "usage_ok.inc": "static int usage_ok(",
    "numeric.inc": "int vk_format_numeric(",
    "twin.inc": "VkFormat vk_srgb_twin(",
    "view_format.inc": "VkFormat vk_texture_view_format(",
    "image_format.inc": "static int image_format(",
}


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("vk_tex_image")
    cuts = {name: srccut.function(SOURCE, head) for name, head in CUTS.items()}
    cuts["make_key.inc"] = srccut.between(TEXTURE, "#define KEY_FREE_FLAGS", "int same_but_swizzle(")
    return srccut.build(tmp, HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def run(exe: Path, args: list[str], **env: str) -> list[str]:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MKW_", "TEST_"))}
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=30, env={**clean, **env})
    assert r.returncode == 0, r.stderr
    return r.stdout.split("\n")[:-1]


# (w, h, levels, type, samples): VK_IMAGE_TYPE_2D is 1, 3D 2
SHAPES = [
    (8192, 8192, 14, 1, 1),
    (8192, 8192, 3, 1, 1),
    (4096, 4096, 13, 1, 1),
    (8192, 8192, 14, 2, 1),
    (8192, 8192, 14, 1, 4),
    (16384, 8192, 15, 1, 1),
]


@pytest.mark.parametrize(("env", "expected"), [
    ({"TEST_VENDOR": "0x5143"}, ["3", "2", "0", "0", "0", "4"]),          # Adreno: 1024 by default, levels kept >= 1
    ({}, ["0"] * 6),                                                        # elsewhere whole
    ({"MKW_TEX_MAX": "2048"}, ["2", "2", "0", "0", "0", "3"]),
    ({"TEST_VENDOR": "0x5143", "MKW_TEX_MAX": "0"}, ["0"] * 6),
])  # fmt: skip
def test_tex_drop(exe: Path, env: dict[str, str], expected: list[str]) -> None:
    assert run(exe, ["drop", *(str(x) for s in SHAPES for x in s)], **env) == expected


# (w, h, levels, astc_bc7)
TEXTURES = [
    (2048, 2048, 12, 1),
    (4096, 4096, 13, 1),
    (2048, 2048, 12, 0),
    (512, 512, 10, 1),
    (1024, 32, 11, 1),
    (2048, 2048, 1, 1),
    (256, 256, 9, 1),
    (64, 64, 7, 1),
]


@pytest.mark.parametrize(("env", "expected"), [
    ({"MKW_TEX_DROP": "1"}, ["1", "0", "0", "0", "0", "0", "0", "0"]),
    ({"MKW_TEX_DROP": "5"}, ["2", "0", "0", "0", "0", "0", "0", "0"]),      # at most 2
    ({"MKW_TEX_DROP": "0", "MKW_TEX_QUALITY": "quarter"}, ["2", "0", "0", "2", "0", "0", "2", "1"]),
    ({"MKW_TEX_DROP": "1", "MKW_TEX_QUALITY": "half"}, ["1", "0", "0", "1", "0", "0", "1", "1"]),
    ({"MKW_TEX_DROP": "0"}, ["0"] * 8),
])  # fmt: skip
def test_tex_quality_drop(exe: Path, env: dict[str, str], expected: list[str]) -> None:
    assert run(exe, ["qdrop", *(str(x) for t in TEXTURES for x in t)], **env)[:-1] == expected


def test_tex_quality_drop_auto_asks_the_gpu(exe: Path) -> None:
    """auto takes vk_default_tex_drop's answer for the GPU's type and its largest device-local heap."""
    out = run(exe, ["qdrop", "2048", "2048", "12", "1"], TEST_DISCRETE="1", TEST_VRAM_MIB="4096")
    assert out == ["1", "auto 1 4096"]
    out = run(exe, ["qdrop", "2048", "2048", "12", "1"], MKW_TEX_DROP="auto", TEST_VRAM_MIB="512")
    assert out == ["1", "auto 0 512"]


def test_usage_ok(exe: Path) -> None:
    assert run(exe, ["usage"]) == ["ok"]


def test_formats(exe: Path) -> None:
    assert run(exe, ["formats"]) == ["ok"]


def test_image_format(exe: Path) -> None:
    assert run(exe, ["imgfmt"]) == ["ok"]


NEVER_FITS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint64_t VkDeviceSize;
typedef struct { VkDeviceSize size; uint32_t flags; } VkMemoryHeap;
typedef struct { uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[16]; } VkPhysicalDeviceMemoryProperties;

#include "never_fits.inc"

int main(int argc, char **argv) {
    // argv: need in MiB, then each heap's size in MiB
    VkPhysicalDeviceMemoryProperties mp = {0};
    for (int i = 2; i < argc; i++) mp.memoryHeaps[mp.memoryHeapCount++].size = strtoull(argv[i], NULL, 0) << 20;
    printf("%d\n", image_never_fits(strtoull(argv[1], NULL, 0) << 20, &mp));
    return 0;
}
"""


@pytest.mark.parametrize(("need", "heaps", "expected"), [
    (21862, [7936, 7946, 256], "1"),   # #1244: the RX 580's 22.9 GB terrain array with sparse images off
    (5700, [7936, 7946, 256], "0"),    # fits once memory is freed: the release, eviction and relief path stays
    (21862, [8192, 32768], "0"),       # a host heap big enough for it
    (0, [7936], "0"),                  # size unknown (the probe image failed): may fit
])  # fmt: skip
def test_image_never_fits(tmp_path: Path, need: int, heaps: list[int], expected: str) -> None:
    """An image larger than every heap skips the out-of-memory relief, which trimmed every texture and waited for the
    GPU each frame for it (#1244, 3 fps in races on an RX 580)."""
    cut = {"never_fits.inc": srccut.function(SOURCE, "static int image_never_fits(")}
    exe = srccut.build(tmp_path, NEVER_FITS, cut, flags=("-std=gnu11", "-Wall", "-Werror"))
    assert srccut.run(exe, str(need), *(str(h) for h in heaps)).stdout.strip() == expected


VMA_IMAGE_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int VkResult;
typedef void *VmaPool, *VkImage, *VmaAllocation;
typedef struct { int dummy; } VkImageCreateInfo;
typedef struct {
    void *pool;
    uint32_t flags;
    uint32_t memoryTypeBits;
    float priority;
} VmaAllocationCreateInfo;
typedef struct { void *vma; } VkCtx;

enum {
    VK_SUCCESS = 0,
    VK_ERROR_OUT_OF_DEVICE_MEMORY = -2,
    VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT = 1 << 0,
    VMA_ALLOCATION_CREATE_NEVER_ALLOCATE_BIT = 1 << 1,
    TEX_PLACE_RT = 1,
    TEX_PLACE_POOL = 2,
    TEX_PLACE_DEFAULT = 3,
};

static VmaPool tex_pool;
static uint32_t tex_pool_type;
static _Thread_local int tl_rt, tl_place;
static VmaPool rt_pool(VkCtx *c, uint32_t t) { (void)c, (void)t; return NULL; }
static uint64_t rt_block;
static uint64_t image_bytes(VkCtx *c, const VkImageCreateInfo *ci) { (void)c, (void)ci; return 0; }
static float rt_priority(void) { return 0.9f; }

static int fail_first;
static int calls;
static VkResult vmaFindMemoryTypeIndexForImageInfo(void *vma, const VkImageCreateInfo *ci,
                                                  const VmaAllocationCreateInfo *ai, uint32_t *out) {
    (void)vma, (void)ci, (void)ai;
    *out = 3;
    return VK_SUCCESS;
}
static VkResult vmaCreateImage(void *vma, const VkImageCreateInfo *ci, const VmaAllocationCreateInfo *ai,
                               VkImage *img, VmaAllocation *alloc, void *info) {
    (void)vma, (void)ci, (void)img, (void)alloc, (void)info;
    calls++;
    printf("call%d flags=%u mask=%u\n", calls, ai->flags, ai->memoryTypeBits);
    if (fail_first && calls == 1) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return VK_SUCCESS;
}

#include "vma_image.inc"

int main(int argc, char **argv) {
    fail_first = argc > 1 ? atoi(argv[1]) : 0;
    VkCtx c = {0};
    VkImageCreateInfo ci = {0};
    VmaAllocationCreateInfo ai = {0};
    VkImage img = NULL;
    VmaAllocation alloc = NULL;
    VkResult r = vma_image(&c, &ci, &ai, &img, &alloc);
    (void)tl_place;
    printf("ret=%d calls=%d\n", r, calls);
    return 0;
}
"""


def test_vma_image_tries_suballoc_before_dedicated(tmp_path: Path) -> None:
    """Without a custom texture pool, vma_image tries NEVER_ALLOCATE_BIT pinned to the preferred type first so VMA
    does not fall back to a slow per-image dedicated vkAllocateMemory when existing blocks have room."""
    cut = {"vma_image.inc": srccut.function(SOURCE, "VkResult vma_image(")}
    exe = srccut.build(tmp_path, VMA_IMAGE_HARNESS, cut, flags=("-std=gnu11", "-Wall", "-Werror"))
    assert srccut.run(exe, "0").stdout.splitlines() == [
        "call1 flags=2 mask=8",  # NEVER_ALLOCATE_BIT (2) pinned to type 3 (1u << 3 == 8)
        "ret=0 calls=1",
    ]
    assert srccut.run(exe, "1").stdout.splitlines() == [
        "call1 flags=2 mask=8",  # existing blocks full: fall back to unrestricted vmaCreateImage
        "call2 flags=0 mask=0",
        "ret=0 calls=2",
    ]


def test_bc1_hint_helpers_and_consumption() -> None:
    src = SOURCE.read_text(encoding="utf-8")
    assert "void vk_tex_set_bc1_hint(" in src and "void vk_tex_clear_bc1_hint(" in src
    assert "bc1_hint.valid && bc1_hint.mem == t->mem && bc1_hint.size == t->L.size" in src
    assert "bc1_hint.valid = 0;" in src
