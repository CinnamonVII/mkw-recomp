"""When the GPU hang report comes (hang_ns in runtime/gfx/vk/device/vk_sync.c), cut from the real source with the
amdgpu parameter file scripted: on amdgpu after two fifths of its lockup_timeout, at least 1 s, so the report comes
before the kernel resets the GPU (6d34e070, a9c89265: a 5 s report lost that race on the Steam Deck's 5 s timeout);
after 1 s when the parameter is unavailable or 0 (the kernel default, 2 s upstream, 10 s on older kernels: 2fd81d0d);
5 s elsewhere and with no kernel timeout (-1); MKW_GPU_HANG_MS sets it.

Usage: uv run pytest tests/runtime/gfx/vk/device/test_vk_sync.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/device/vk_sync.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { struct { uint32_t vendorID; } props; } VkCtx;
static const char *cfg_get(const char *k) { return getenv(k); }
static void rt_log(const char *fmt, ...) { (void)fmt; }
static FILE *test_fopen(const char *path, const char *mode) {   // the sysfs parameter, from TEST_LOCKUP's file
    (void)path;
    const char *f = getenv("TEST_LOCKUP");
    return f ? fopen(f, mode) : NULL;
}
#define fopen test_fopen
#include "hang.inc"
#undef fopen

int main(int argc, char **argv) {
    VkCtx c = {{(uint32_t)strtoul(argv[1], 0, 0)}};
    printf("%llu\n", (unsigned long long)(hang_ns(&c) / 1000000));
    return 0;
}
"""

LINUX = sys.platform.startswith("linux")


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {"hang.inc": srccut.function(SOURCE, "static uint64_t hang_ns(")}
    return srccut.build(
        tmp_path_factory.mktemp("vk_sync"),
        HARNESS,
        cuts,
        flags=("-std=gnu11", "-Wall", "-Werror", "-Wno-unused-function"),
    )


def hang_ms(exe: Path, vendor: str, lockup: str | None, tmp: Path, **env: str) -> int:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MKW_", "TEST_"))}
    if lockup is not None:
        (tmp / "lockup").write_text(lockup)
        env["TEST_LOCKUP"] = str(tmp / "lockup")
    r = subprocess.run([str(exe), vendor], capture_output=True, text=True, timeout=30, env={**clean, **env})
    assert r.returncode == 0, r.stderr
    return int(r.stdout)


@pytest.mark.parametrize(("lockup", "ms"), [
    ("5000,10000,10000,10000\n", 2000),   # the Steam Deck's SteamOS
    ("10000", 4000),
    ("2000", 1000),                       # two fifths under 1 s: 1 s
    ("20000", 5000),                      # past 5 s: 5 s
    ("0", 1000),                          # the kernel default, unknown
    ("", 1000),                           # unreadable
    (None, 1000),                         # no amdgpu parameter file
    ("-1", 5000),                         # no kernel timeout
])  # fmt: skip
def test_amdgpu(exe: Path, tmp_path: Path, lockup: str | None, ms: int) -> None:
    assert hang_ms(exe, "0x1002", lockup, tmp_path) == (ms if LINUX else 5000)


def test_other_gpus_and_setting(exe: Path, tmp_path: Path) -> None:
    assert hang_ms(exe, "0x10de", "2000", tmp_path) == 5000
    assert hang_ms(exe, "0x1002", "5000", tmp_path, MKW_GPU_HANG_MS="7000") == 7000
    assert hang_ms(exe, "0x10de", None, tmp_path, MKW_GPU_HANG_MS="0") == 0
