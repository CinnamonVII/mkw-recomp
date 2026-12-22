"""Fill backoff tracking in runtime/core/memory/memory_spill.c (mem_spill_fill_locked, mem_spill_filled_info), cut from
the real source with a scripted clock and stand-in page helpers:

- an unfilled range returns (0, 0).
- filling a page stamps its 2 MiB region and increments its strike counter, saturating at SPILL_MAX_STRIKES (4).
- a fill crossing a 2 MiB boundary updates both regions, and a query over a range returns the newest timestamp and the
  maximum strike count.
- empty or out-of-range queries return (0, 0).

Usage: uv run pytest tests/runtime/core/memory/test_memory_spill.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "runtime/core/memory/memory_spill.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PLAT_PROT_RW = 3 };
#define RT_ADDRESS_LIMIT (1ull << 30)   // 1 GiB stand-in keeps static arrays small in the test

static uint32_t clock_ms;
static uint32_t plat_now_ms(void) { return clock_ms; }
static int64_t plat_file_pread(void *f, void *b, uint32_t n, uint64_t off) { (void)f, (void)b, (void)off; return n; }
static int plat_mem_poke(uint64_t a, const void *b, uint64_t n) { (void)a, (void)b, (void)n; return 1; }
static uint64_t plat_mem_written(uint64_t a, uint64_t n, uint64_t *m, uint64_t k, int r) {
    (void)a, (void)n, (void)m, (void)k, (void)r;
    return 0;
}
static int plat_mem_protect(uint64_t a, uint64_t n, int p) { (void)a, (void)n, (void)p; return 1; }
static void plat_add64(volatile int64_t *p, int64_t v) { *p += v; }
static void rt_fatal(const char *f, ...) { printf("fatal %s\n", f); exit(3); }

static int frz_lock, lock_count;
static void plat_mutex_lock(int *m) { (void)m; lock_count++; }
static void plat_mutex_unlock(int *m) { (void)m; }
static void *file;
static uint8_t trapped[RT_ADDRESS_LIMIT / 0x1000];
static uint32_t slot[RT_ADDRESS_LIMIT / 0x1000];
static int64_t nspilled;
static volatile int64_t counts[4];
static uint8_t buf[64 * 0x1000];

#include "spill_fill.inc"

static void mark_spilled(uint64_t lo, uint64_t pages) {
    for (uint64_t i = 0; i < pages; i++) {
        trapped[lo / PAGE + i] = 4;
        slot[lo / PAGE + i] = 0;
    }
    nspilled += (int64_t)pages;
}

static void show(const char *label, uint64_t lo, uint64_t hi) {
    uint32_t strikes = 99;
    uint32_t ts = mem_spill_filled_info(lo, hi, &strikes);
    printf("%s: ts=%u strikes=%u\n", label, ts, strikes);
}

int main(void) {
    const uint64_t REG = 1ull << SPILL_REG_SHIFT;
    show("empty", 0x1000, 0x1000);
    show("inverted", 0x4000, 0x1000);
    show("oob", RT_ADDRESS_LIMIT, RT_ADDRESS_LIMIT + PAGE);
    show("unfilled", REG, REG + REG);

    clock_ms = 1000;
    mark_spilled(REG, 1);
    mem_spill_fill_locked(REG, 1);
    show("fill1", REG, REG + REG);

    for (int i = 0; i < 6; i++) {
        clock_ms = 2000u + (uint32_t)i * 100u;
        mark_spilled(REG, 1);
        mem_spill_fill_locked(REG, 1);
    }
    show("saturated", REG, REG + REG);

    // Fill spanning 2 MiB boundary [3*REG - 2*PAGE, 3*REG + 2*PAGE)
    uint64_t cross = 3 * REG - 2 * PAGE;
    clock_ms = 5000;
    mark_spilled(cross, 4);
    mem_spill_fill_locked(cross, 1);
    show("cross_left", 2 * REG, 3 * REG);
    show("cross_right", 3 * REG, 4 * REG);
    show("span_max", REG, 4 * REG);

    // mem_spill_thaw: clean range skips lock even with nspilled > 0; 130 contiguous spilled pages thaw in 3 chunks (64+64+2)
    mark_spilled(6 * REG, 130);
    lock_count = 0;
    mem_spill_thaw(5 * REG, 5 * REG + 16 * PAGE);
    printf("clean_locks: %d\n", lock_count);
    clock_ms = 9000;
    int64_t c3_before = counts[3];
    mem_spill_thaw(6 * REG + 5, 6 * REG + 130 * PAGE);
    int left = 0;
    for (uint64_t i = 0; i < 130; i++) left += trapped[(6 * REG) / PAGE + i] != 0;
    printf("thaw_locks: %d left=%d delta_c3=%lld\n", lock_count, left, (long long)(counts[3] - c3_before));
    show("thaw_info", 6 * REG, 6 * REG + 130 * PAGE);
    return 0;
}
"""


def _cut() -> str:
    text = SOURCE.read_text(encoding="utf-8")
    defs = "\n".join(
        m.group(0)
        for m in re.finditer(r"^#define (?:PAGE|FILL_PAGES|SPILL_REG_SHIFT|SPILL_REG_COUNT|SPILL_MAX_STRIKES)\b[^\n]*", text, re.M)
    )
    arrays = "\n".join(
        m.group(0)
        for m in re.finditer(r"^static (?:uint32_t fill_ms|uint8_t fill_strikes)\[[^\n]*", text, re.M)
    )
    return (
        defs
        + "\n"
        + arrays
        + "\n"
        + srccut.function(SOURCE, "void mem_spill_fill_locked(")
        + "\n"
        + srccut.function(SOURCE, "uint32_t mem_spill_filled_info(")
        + "\n"
        + srccut.function(SOURCE, "void mem_spill_thaw(")
    )


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return srccut.build(tmp_path_factory.mktemp("memory_spill"), HARNESS, {"spill_fill.inc": _cut()})


def test_fill_timestamp_and_strikes(exe: Path) -> None:
    r = srccut.run(exe)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "empty: ts=0 strikes=0",
        "inverted: ts=0 strikes=0",
        "oob: ts=0 strikes=0",
        "unfilled: ts=0 strikes=0",
        "fill1: ts=1001 strikes=1",       # | 1 keeps a non-zero timestamp
        "saturated: ts=2501 strikes=4",   # capped at SPILL_MAX_STRIKES
        "cross_left: ts=5001 strikes=1",
        "cross_right: ts=5001 strikes=1",
        "span_max: ts=5001 strikes=4",    # newest timestamp and max strikes across the range
        "clean_locks: 0",
        "thaw_locks: 3 left=0 delta_c3=130",
        "thaw_info: ts=9001 strikes=3",   # 3 chunk fills (64 + 64 + 2) in the same 2 MiB region
    ]
