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
