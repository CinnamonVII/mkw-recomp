"""Lockless owned-texture envelope and dirty count in runtime/gfx/vk/tex/vk_tex_wb.c (vk_texture_cpu_stale),
runtime/gfx/vk/tex/vk_tex_evict.c (own_add, own_remove), and runtime/gfx/vk/tex/vk_tex_internal.h (tex_set_gpu_dirty):

- skips owned_lock when owned_dirty_n == 0;
- skips owned_lock when the queried range is disjoint from [owned_env_min, owned_env_max);
- takes owned_lock and reports 1 when a dirty texture overlaps the range;
- clears gpu_dirty and decrements owned_dirty_n when own_remove unlinks a dirty texture;
- handles address wraparound without falsely rejecting.

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_wb.py
"""

from __future__ import annotations

from pathlib import Path

import srccut

ROOT = Path(__file__).resolve().parents[5]
WB = ROOT / "runtime/gfx/vk/tex/vk_tex_wb.c"
EVICT = ROOT / "runtime/gfx/vk/tex/vk_tex_evict.c"
INTERNAL = ROOT / "runtime/gfx/vk/tex/vk_tex_internal.h"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int x; } PlatMutex;
static int shared_locks;
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static void plat_mutex_lock_shared(PlatMutex *m) { (void)m; shared_locks++; }
static void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; }
static void rt_fatal(const char *f, ...) { (void)f; exit(3); }

typedef struct {
    struct { uint64_t addr; } pub;
    struct { struct { uint64_t size; } L; } t;
    uint8_t gpu_dirty, listed;
} Tex;

static PlatMutex owned_lock;
static Tex **owned;
static int nowned, cowned;
static int32_t owned_dirty_n;
static uint32_t owned_env_seq;
static uint64_t owned_env_min = UINT64_MAX, owned_env_max;
static uint64_t max_owned;

#include "wb.inc"

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main(void) {
    Tex a = {.pub = {0x10000}, .t = {{0x2000}}};
    Tex b = {.pub = {0x40000}, .t = {{0x1000}}};

    // Empty / clean: zero shared locks
    shared_locks = 0;
    CHECK(vk_texture_cpu_stale(0x10000, 0x1000) == 0);
    CHECK(shared_locks == 0);

    // Register a clean texture: still zero shared locks
    own_add(&a);
    shared_locks = 0;
    CHECK(vk_texture_cpu_stale(0x10000, 0x1000) == 0);
    CHECK(shared_locks == 0);

    // Mark dirty: overlapping range takes lock and returns 1; disjoint ranges skip lock
    tex_set_gpu_dirty(&a, 1);
    tex_set_gpu_dirty(&a, 1);   // idempotent
    CHECK(owned_dirty_n == 1);
    shared_locks = 0;
    CHECK(vk_texture_cpu_stale(0x5000, 0x1000) == 0);
    CHECK(vk_texture_cpu_stale(0x12000, 0x1000) == 0);
    CHECK(shared_locks == 0);
    CHECK(vk_texture_cpu_stale(0x11000, 0x1000) == 1);
    CHECK(shared_locks == 1);
    // Overflow query falls through to lock safely
    CHECK(vk_texture_cpu_stale(UINT64_MAX - 8, 16) == 0);
    CHECK(shared_locks == 2);

    // Add second dirty texture, remove first: envelope shrinks and count decrements
    tex_set_gpu_dirty(&b, 1);
    own_add(&b);
    CHECK(owned_dirty_n == 2);
    own_remove(&a);
    CHECK(owned_dirty_n == 1 && a.gpu_dirty == 0);
    shared_locks = 0;
    CHECK(vk_texture_cpu_stale(0x10000, 0x2000) == 0);
    CHECK(shared_locks == 0);
    CHECK(vk_texture_cpu_stale(0x40000, 0x1000) == 1);
    CHECK(shared_locks == 1);

    // Remove last dirty texture: count returns to 0 and skips lock
    own_remove(&b);
    CHECK(owned_dirty_n == 0);
    shared_locks = 0;
    CHECK(vk_texture_cpu_stale(0x40000, 0x1000) == 0);
    CHECK(shared_locks == 0);
    free(owned);
    printf("%d failures\n", fails);
    return fails != 0;
}
"""


def test_vk_tex_wb_lockless_envelope(tmp_path: Path) -> None:
    cut = (
        srccut.function(INTERNAL, "static inline void tex_set_gpu_dirty(")
        + "\n"
        + srccut.function(EVICT, "int owned_lower(")
        + "\n"
        + srccut.function(EVICT, "static void owned_env_publish(")
        + "\n"
        + srccut.function(EVICT, "void own_add(")
        + "\n"
        + srccut.function(EVICT, "static void own_remove(")
        + "\n"
        + srccut.function(WB, "static int owned_dirty(")
        + "\n"
        + srccut.function(WB, "static inline int owned_env_disjoint(")
        + "\n"
        + srccut.function(WB, "int vk_texture_cpu_stale(")
    )
    exe = srccut.build(tmp_path, HARNESS, {"wb.inc": cut}, flags=("-std=gnu11", "-Wall", "-Werror"))
    r = srccut.run(exe)
    assert r.returncode == 0, r.stdout + r.stderr
