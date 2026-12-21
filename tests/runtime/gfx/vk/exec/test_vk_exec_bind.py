"""The game's pushed constants in the replay's banks (runtime/gfx/vk/exec/vk_exec_bind.c c0_info and c24_info), cut
from the source with replay scratch as a counted arena and vk_c0_fill filling the bank with a marker:

- a compute program reads its pushed constants in c0 from byte 0x10, as many words as its table says, and they are
  part of the bank's cache key (171c247f, #384: photo mode's last step read zeros and wrote black).
- MKW_PUSH_CONST=0 puts zeros back there.
- the push-constant bank c24 holds what the stage pushed, from scratch only when it changed (8169dffa: the docked
  upscale pass sampled a cropped region with a zero scale).

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_bind.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/exec/vk_exec_bind.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// a fix undone (tools/tests/undo_fix.py) leaves c24_on unused
#pragma GCC diagnostic ignored "-Wunused-function"

typedef uint64_t VkBuffer, VkDeviceSize;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct { int32_t stage, index; uint64_t addr, size; } p_bind_buf;
typedef struct GfxShader GfxShader;
enum { NVN_C24_BYTES = 256 };
#define VK_C0_BYTES 0x800u
#define NVN_STAGE_VS 0
#define NVN_STAGE_FS 1
#define NVN_STAGE_CS 5
typedef struct {
    p_bind_buf ssbo[6][16], ubo[6][18];
    uint64_t tex[6][128], img[6][32];
    uint8_t c24[2][NVN_C24_BYTES];
} VkExec;
static struct {
    uint8_t c0[3][VK_C0_BYTES];
    VkBuffer c0_buf[3];
    VkDeviceSize c0_off[3];
    int c0_valid[3];
    struct { p_bind_buf ssbo[16], ubo[16]; uint32_t dim[3], binst; uint8_t table[5]; uint64_t tex[128], img[32];
             uint8_t pc[NVN_C24_BYTES]; } c0_in[3];
    uint8_t c24[3][NVN_C24_BYTES];
    VkBuffer c24_buf[3];
    VkDeviceSize c24_off[3];
    int c24_valid[3];
} B;
static uint32_t c0_dim[3], c0_binst;
static const GfxShader *c0_cs;
static uint8_t table5[5] = {1, 2, 0, 0, 8}, arena[1 << 16];
static size_t used;
static int fills, knob = 1;
static const uint8_t *gfx_shader_cs_table(const GfxShader *s) { (void)s; return table5; }
static void vk_c0_fill(uint8_t *o, int st, const p_bind_buf *ssbo, const p_bind_buf *ubo, const uint32_t *dim,
                       uint32_t binst, const uint8_t *table, const uint64_t *tex, const uint64_t *img) {
    (void)st, (void)ssbo, (void)ubo, (void)dim, (void)binst, (void)table, (void)tex, (void)img;
    memset(o, 0xee, VK_C0_BYTES), fills++;
}
static uint8_t *scratch(VkExec *ex, uint64_t size, VkBuffer *buf, VkDeviceSize *off) {
    (void)ex;
    *buf = 1, *off = used, used += size;
    return arena + *off;
}
static int rt_knob(const char *name, const char *def) { (void)name, (void)def; return knob; }
static int rt_ab(void) { return 0; }
#define RT_KNOB_ON(mode) ((mode) == 2 ? rt_ab() : (mode) == 3 ? !rt_ab() : (mode))

#include "banks.inc"

static VkExec ex;

static void push(int st, uint8_t first) {
    for (int i = 0; i < NVN_C24_BYTES; i++) ex.c24[st == NVN_STAGE_CS][i] = (uint8_t)(first + i);
}

int main(int argc, char **argv) {
    const char *s = argv[1];
    if (!strcmp(s, "cs")) {   // a dispatch with 8 pushed words, the same again, then other constants
        if (argc > 2) knob = 0;   // MKW_PUSH_CONST=0
        push(NVN_STAGE_CS, 1);
        VkDescriptorBufferInfo a = c0_info(&ex, NVN_STAGE_CS);
        const uint8_t *c0 = arena + a.offset;
        printf("%u %u %u %u %u ", c0[0x0f], c0[0x10], c0[0x2f], c0[0x30], (unsigned)a.range);
        VkDescriptorBufferInfo same = c0_info(&ex, NVN_STAGE_CS);
        push(NVN_STAGE_CS, 100);
        VkDescriptorBufferInfo b = c0_info(&ex, NVN_STAGE_CS);
        printf("%d %u %d\n", same.offset == a.offset, arena[b.offset + 0x10], fills);
    }
    if (!strcmp(s, "c24")) {   // a vertex stage's bank, the same again, then changed
        push(NVN_STAGE_VS, 7);
        VkDescriptorBufferInfo a = c24_info(&ex, NVN_STAGE_VS);
        int ok = !memcmp(arena + a.offset, ex.c24[NVN_STAGE_VS == NVN_STAGE_CS], NVN_C24_BYTES);
        VkDescriptorBufferInfo same = c24_info(&ex, NVN_STAGE_VS);
        push(NVN_STAGE_VS, 9);
        VkDescriptorBufferInfo b = c24_info(&ex, NVN_STAGE_VS);
        printf("%d %u %d %d %u\n", ok, (unsigned)a.range, same.offset == a.offset, b.offset != a.offset,
               arena[b.offset]);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {"banks.inc": srccut.between(SOURCE, "static int c24_on(void);", "// The buffer range limits")}
    return srccut.build(tmp_path_factory.mktemp("bind"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def out(exe: Path, *args: str) -> list[int]:
    r = srccut.run(exe, *args)
    assert r.returncode == 0, r.stderr
    return [int(x) for x in r.stdout.split()]


def test_compute_push_constants_in_c0_at_0x10(exe: Path) -> None:
    before, first, last, after, size, reused, changed, fills = out(exe, "cs")
    assert (before, first, last, after, size) == (0xEE, 1, 32, 0xEE, 0x800)  # 8 words from 0x10 (#384)
    assert reused == 1 and changed == 100 and fills == 2  # part of the bank's key


def test_push_const_off_puts_zeros_back(exe: Path) -> None:
    assert out(exe, "cs", "off")[1:3] == [0, 0]


def test_c24_holds_what_the_stage_pushed(exe: Path) -> None:
    assert out(exe, "c24") == [1, 256, 1, 1, 9]  # 8169dffa


TEX_HOIST_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint64_t VkImage, VkSampler, VkImageView;
typedef struct { VkSampler sampler; VkImageView imageView; int imageLayout; } VkDescriptorImageInfo;
typedef union { VkDescriptorImageInfo image; uint64_t w[3]; } VkDescSlot;
typedef struct { int32_t slot; uint16_t type; int separate; } GfxShaderRes;
typedef struct { uint64_t tex[6][128], img[6][32]; } VkExec;
enum { VK_IMAGE_LAYOUT_GENERAL = 1 };

static int g_slots_gen_calls, g_epoch_calls, g_samp_gen_calls, g_td_mode_calls;
static uint32_t vk_texture_slots_gen(void) { g_slots_gen_calls++; return 1; }
static uint32_t vk_texture_epoch(void) { g_epoch_calls++; return 2; }
static uint32_t vk_sampler_gen(void) { g_samp_gen_calls++; return 3; }
static int td_mode(void) { g_td_mode_calls++; return 1; }
static int ru_cap;
static void ru_note_slot(int a, int b, int c) { (void)a, (void)b, (void)c; }
static void tex_info(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                     uint32_t gen, uint32_t ep, uint32_t sg, int td_on, VkDescriptorImageInfo *out, int *locked) {
    (void)ex, (void)r, (void)storage, (void)separate, (void)locked;
    assert(gen == 1 && ep == 2 && sg == 3 && td_on == 1);
    *out = (VkDescriptorImageInfo){(VkSampler)h, (VkImageView)h, VK_IMAGE_LAYOUT_GENERAL};
}

static void run_loop(VkExec *ex, const GfxShaderRes *r, uint32_t cnt, VkDescSlot *o) {
    int img = 0, st = 0;
#include "loop.inc"
    (void)locked;
}

int main(void) {
    VkExec ex = {0};
    for (int i = 0; i < 8; i++) ex.tex[0][i] = (uint64_t)(i + 1);
    GfxShaderRes r = {.slot = 0, .type = 3, .separate = 0};
    VkDescSlot o[8] = {0};
    run_loop(&ex, &r, 8, o);
    assert(g_slots_gen_calls == 1 && g_epoch_calls == 1 && g_samp_gen_calls == 1 && g_td_mode_calls == 1);
    for (int i = 0; i < 8; i++) assert(o[i].image.imageView == (VkImageView)(i + 1));
    puts("ok");
    return 0;
}
"""


def test_fill_binding_hoists_texture_gen_reads_out_of_loop(tmp_path: Path) -> None:
    cut = srccut.between(
        SOURCE,
        "            int locked = 0;   // tex_info takes the texture lock for the lookups that need it",
        "            if (locked == 1) vk_texture_unlock_shared();",
    )
    exe = srccut.build(
        tmp_path,
        TEX_HOIST_HARNESS,
        {"loop.inc": cut},
        name="tex_hoist",
        flags=("-std=gnu11", "-Wall", "-Werror"),
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
