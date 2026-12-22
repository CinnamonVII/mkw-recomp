"""The vertex buffer binding of runtime/gfx/vk/exec/vk_exec_cb.c (bind_vertex_buffers), cut from the real source over a
scripted guest memory map and uniform snapshot:

- MKW_USNAP_VBUF: a stream up to the snapshot's limit binds the copy the submit took; past the limit, or with MKW_SEG
  recording segments, it binds guest memory (9fbe69fc, #982: with MKW_UDMABUF the replay drew the game's rewritten
  per-frame vertices from the next frame).
- a stream bound from the snapshot is never reused by the next draw: one with the same range and no memory change but
  without the copy binds guest memory again, not the earlier submission's copy (9fbe69fc).
- otherwise a stream with the same range and no memory change is not resolved again, and a draw binding what is
  already bound records nothing.
- once B.vb_valid is set, only the contiguous dirty subrange [first, last] is rebound.

Usage: uv run pytest tests/runtime/gfx/vk/exec/test_vk_exec_cb.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/exec/vk_exec_cb.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t VkBuffer, VkDeviceSize;
typedef struct { uint64_t address, size; } NVNbufferRange;
typedef struct { VkBuffer buffer; VkDeviceSize offset, range; } VkDescriptorBufferInfo;
typedef struct { VkBuffer buffer; VkDeviceSize offset, avail; int cls; void *pool; } VkMemSpan;
typedef struct {
    struct { struct { uint32_t stride; } vstream[16]; } pipe;
    NVNbufferRange vbuf[16];
    int cb, recorded;
} VkExec;
static struct {
    VkBuffer vb[17];
    VkDeviceSize vo[17], vsz[17], vstr[17];
    int vcls[17];
    void *vpool[17];
    NVNbufferRange vin[16];
    uint32_t vin_used, vsnap;
    uint64_t vgen;
    int vb_valid;
} B;
static struct { VkBuffer zbuf; } Z = {0xdead};
#define ZERO_BYTES 65536u
#define VK_PIPE_ZERO_BINDING 16
#define VK_MEM_USE(sp) (void)(sp)
#define VK_MUSE_VB 0
static int seg_cap, vk_dirty_census, resolves;
static uint64_t gen = 1, snap_max = 4096, snap_has;   // snap_has: the copy holds the range at this address
static int vk_pipeline_vertex_input_dynamic(void) { return 1; }
static uint64_t vk_mem_gen(void) { return gen; }
static uint64_t vk_usnap_vbuf_max(void) { return snap_max; }
static int vk_usnap_find(uint64_t a, uint64_t n, int align, VkDescriptorBufferInfo *o) {
    (void)align;
    if (a != snap_has) return 0;
    o->buffer = 0x5a, o->offset = 0x40, o->range = n;
    return 1;
}
static int vk_mem_resolve(uint64_t a, int need, VkMemSpan *sp) {
    (void)need;
    resolves++;
    sp->buffer = 0x6e, sp->offset = a & 0xffff, sp->avail = 1 << 20, sp->cls = 0, sp->pool = NULL;
    return 1;
}
static void seg_cap_span(uint64_t a, VkMemSpan *o, VkBuffer b) { (void)a, (void)o, (void)b; }
static void vkCmdBindVertexBuffers2(int cb, int first, int n, const VkBuffer *b, const VkDeviceSize *o,
                                    const VkDeviceSize *sz, const VkDeviceSize *st) {
    (void)cb, (void)o, (void)sz, (void)st;
    printf("bind %d+%d %#llx\n", first, n, (unsigned long long)b[0]);
}
static void vk_mem_count(int c, int u, uint64_t n) { (void)c, (void)u, (void)n; }
static void vk_mem_bound_note(void *p) { (void)p; }

#include "cb.inc"

static void draw(const char *what, uint64_t addr, uint64_t size) {
    static VkExec ex;
    ex.vbuf[0] = (NVNbufferRange){addr, size};
    int before = resolves;
    bind_vertex_buffers(&ex, 1);
    printf("%s %#llx resolved %d\n", what, (unsigned long long)B.vb[0], resolves - before);
}

int main(void) {
    snap_has = 0x10000;
    draw("snap", 0x10000, 256);
    snap_has = 0;   // the next submission took no copy of it
    draw("after", 0x10000, 256);
    draw("same", 0x10000, 256);
    snap_has = 0x20000;
    draw("large", 0x20000, 8192);
    seg_cap = 1;
    draw("seg", 0x20000, 256);
    static VkExec ex2;
    ex2.vbuf[0] = (NVNbufferRange){0x20000, 256};
    ex2.vbuf[3] = (NVNbufferRange){0x30000, 512};
    ex2.vbuf[5] = (NVNbufferRange){0x50000, 512};
    bind_vertex_buffers(&ex2, (1u << 0) | (1u << 3) | (1u << 5));
    printf("subrange %#llx %#llx\n", (unsigned long long)B.vb[3], (unsigned long long)B.vb[5]);
    return 0;
}
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    cut = srccut.function(SOURCE, "void bind_vertex_buffers(")
    exe = srccut.build(tmp_path_factory.mktemp("cb"), HARNESS, {"cb.inc": cut})
    r = srccut.run(exe)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_a_stream_binds_the_submits_copy_within_its_limit(out: list[str]) -> None:
    assert out[:2] == ["bind 0+17 0x5a", "snap 0x5a resolved 0"]  # 9fbe69fc, #982
    assert "large 0x6e resolved 1" in out and "seg 0x6e resolved 1" in out


def test_a_copy_is_not_reused_by_the_next_draw(out: list[str]) -> None:
    assert out[2:4] == ["bind 0+1 0x6e", "after 0x6e resolved 1"]  # 9fbe69fc


def test_an_unchanged_stream_is_neither_resolved_nor_bound_again(out: list[str]) -> None:
    assert out[4] == "same 0x6e resolved 0"


def test_only_the_dirty_subrange_is_rebound(out: list[str]) -> None:
    assert out[-2:] == ["bind 3+3 0x6e", "subrange 0x6e 0x6e"]


def test_cb_res_splits_written_pre_and_resources_post() -> None:
    src = SOURCE.read_text(encoding="utf-8")
    new_fn = srccut.function(SOURCE, "CbRes *cb_res_new(")
    note_fn = srccut.function(SOURCE, "void note_written(")
    assert "vk_completion_add_post(ex->fence, cb_done_resources, cur);" in new_fn
    assert "if (!r->wb_queued) r->wb_queued = 1, vk_completion_add(ex->fence, cb_done_written, r);" in note_fn
    assert "static void cb_done_written(" in src and "static void cb_done_resources(" in src
