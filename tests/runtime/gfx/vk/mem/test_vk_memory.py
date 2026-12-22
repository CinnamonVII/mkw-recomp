"""The pool census of the "mem: vram" line (runtime/gfx/vk/mem/vk_memory.c vk_pool_census_log), cut from the source
over a model pool index:

- with pool_lock already held it logs "skipped" instead of waiting: a failed shadow allocation logs it from
  lazy_back, which holds the lock exclusively (73968b7f: the game froze at the first race's start).
- the records by state (shadowed, imported, lazy unbacked, physical, virtual), shadow bytes by age, and imported
  records overlapping an earlier one with their shadows' bytes.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_memory.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_memory.c"

HARNESS = r"""
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// the fix undone (tools/tests/undo_fix.py) waits on the lock instead of trying it
#pragma GCC diagnostic ignored "-Wunused-function"

enum { POOL_IMPORT, POOL_PHYS, POOL_VIRT };
typedef struct {
    int kind;
    uint64_t lo, size, import_lo, import_hi;
    void *smap, *lazy, *buf;
    uint32_t born_ms;
} PoolRec;
static struct { int n; struct { PoolRec *buf; } e[8]; } pool_index;
static int pool_lock_held, waited;
static int pool_lock;
static int plat_mutex_trylock_shared(int *m) { (void)m; return !pool_lock_held; }
static void plat_mutex_lock_shared(int *m) { (void)m; waited = 1; }
static void plat_mutex_unlock_shared(int *m) { (void)m; }
static uint64_t plat_now_ms(void) { return 1000000; }
static void nvn_pool_reinit_stats(int64_t *n, int64_t *b) { *n = 2, *b = 3 << 20; }
static int retiring_count(void) { return 1; }
__attribute__((format(printf, 1, 2))) static void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

#include "census.inc"

int main(int argc, char **argv) {
    static int x;
    static PoolRec r[] = {
        {POOL_IMPORT, 0x10000000, 4 << 20, 0x10000000, 0x10400000, &x, 0, &x, 1000000 - 1000},     // shadowed, new
        {POOL_IMPORT, 0x10200000, 2 << 20, 0x10200000, 0x10400000, &x, 0, &x, 1000000 - 900000},   // overlaps, old
        {POOL_IMPORT, 0x20000000, 1 << 20, 0, 0, 0, 0, &x, 0},                                     // imported
        {POOL_IMPORT, 0x30000000, 8 << 20, 0, 0, 0, &x, 0, 0},                                     // lazy unbacked
        {POOL_PHYS, 0x40000000, 16 << 20, 0, 0, 0, 0, &x, 0},
        {POOL_VIRT, 0x50000000, 32 << 20, 0, 0, 0, 0, 0, 0},
    };
    pool_index.n = 6;
    for (int i = 0; i < 6; i++) pool_index.e[i].buf = &r[i];
    pool_lock_held = argc > 2;
    vk_pool_census_log();
    printf("waited %d\n", waited);
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {"census.inc": srccut.function(SOURCE, "void vk_pool_census_log(")}
    return srccut.build(tmp_path_factory.mktemp("census"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def log(exe: Path, *args: str) -> list[str]:
    r = srccut.run(exe, "run", *args)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def test_a_held_pool_lock_is_not_waited_for(exe: Path) -> None:
    assert log(exe, "held") == ["mem: vram pools: skipped (the pool index is locked)", "waited 0"]  # 73968b7f


def test_the_records_by_state(exe: Path) -> None:
    line, waited = log(exe)
    assert waited == "waited 0"
    assert "shadowed 2 6 MiB (set up < 1 min 4, < 10 min 0, older 2)" in line
    assert "imported 1 1 MiB, lazy unbacked 1 8 MiB, physical 1 16 MiB, virtual 1 32 MiB" in line
    assert "overlapping an earlier pool 1 (shadows 2 MiB); retiring 1; initialized again while live 2 (3 MiB)" in line
