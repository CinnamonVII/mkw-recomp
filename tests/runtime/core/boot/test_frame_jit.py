"""MKW_LOW_LATENCY (runtime/core/boot/frame_jit.c) yields to driver-level low-latency pacing (AMD Anti-Lag 2 or
NVIDIA Reflex): while either driver governor is active, frame_jit_start returns 0 and frame_jit_slack clears pending
samples without polluting work[] or lates; once both are inactive, normal budget calculation resumes.

Usage: uv run pytest tests/runtime/core/boot/test_frame_jit.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "runtime/core/boot/frame_jit.c"

HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int PlatMutex;
#define PLAT_MUTEX_INIT 0
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }

static int al_on, rfx_on;
static int vk_al_active(void) { return al_on; }
static int vk_rfx_active(void) { return rfx_on; }
static const char *cfg_value(const char *k) { (void)k; return "1"; }
static int cfg_bool(const char *k) { (void)k; return 1; }
static int rt_ab(void) { return 1; }
static uint64_t kern_now_ns(void) { return 1000000000ull; }
static void rt_log(const char *fmt, ...) { (void)fmt; }

#include "frame_jit.inc"

int main(void) {
    // Feed 32 frames while Anti-Lag 2 is active: work_n must stay 0 and frame_jit_start must return 0.
    al_on = 1, rfx_on = 0;
    for (uint64_t i = 1; i <= 40; i++) {
        uint64_t slot = i * 33000000ull;
        frame_jit_present(slot, slot - 10000000ull);
        frame_jit_slack(slot, 1000000ll);
    }
    assert(work_n == 0 && lates == 0 && frames == 0);
    assert(frame_jit_start(2000000000ull) == 0);

    // Same while Reflex is active.
    al_on = 0, rfx_on = 1;
    frame_jit_present(3000000000ull, 2990000000ull);
    frame_jit_slack(3000000000ull, -5000000ll);
    assert(work_n == 0 && lates == 0 && frames == 0);
    assert(frame_jit_start(3000000000ull) == 0);

    // Once both driver governors are off, sampling and budget pacing resume.
    al_on = 0, rfx_on = 0;
    for (uint64_t i = 1; i <= WORKS; i++) {
        uint64_t slot = 4000000000ull + i * 33000000ull;
        frame_jit_present(slot, slot - 10000000ull);
        frame_jit_slack(slot, 2000000ll);   // work = 8 ms
    }
    assert(work_n == WORKS);
    uint64_t start = frame_jit_start(6000000000ull);
    // p90 = 8 ms + MARGIN_NS (4 ms) = 12 ms -> next_slot - 12 ms
    assert(start == 6000000000ull - 12000000ull);

    puts("ok");
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    cut = text[text.index("#define WORKS 32\n") :]
    return srccut.build(
        tmp_path_factory.mktemp("frame_jit"),
        HARNESS,
        {"frame_jit.inc": cut},
        flags=("-std=gnu11", "-Wall", "-Werror"),
    )


def test_yields_to_driver_low_latency_governors(exe: Path) -> None:
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
