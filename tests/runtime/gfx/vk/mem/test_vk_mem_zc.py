"""Zero-copy pool activation rules (runtime/gfx/vk/mem/vk_mem_zc.c zc_on, vk_mem_zc_active), cut from the real source
over a scripted VkCtx:

- auto or unset turns on zero-copy pools only for an integrated GPU with VK_EXT_external_memory_dma_buf;
- discrete GPUs and drivers without dma-buf stay off by default;
- explicit MKW_UDMABUF=0 turns it off even on an integrated GPU;
- explicit MKW_UDMABUF=1 turns it on for any GPU with dma-buf (and stays off with a warning when dma-buf is absent);
- invalid values warn and fall back to 0;
- before device init zc_on does not latch 0, and dead=1 disables vk_mem_zc_active.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_zc.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_zc.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2 };
typedef struct { void *device; int has_dma_buf; struct { int deviceType; } props; } VkCtx;

static VkCtx cur;
static int dead;
static int zc_state = -1;
static int logs;
static const VkCtx *vk_ctx(void) { return &cur; }
static const char *cfg_get(const char *k) { return getenv(k); }
static void rt_log(const char *fmt, ...) { (void)fmt; logs++; }

#include "zc.inc"

int main(int argc, char **argv) {
    int pre = !strcmp(argv[1], "pre");
    cur.device = pre ? NULL : (void *)1;
    cur.has_dma_buf = atoi(argv[2]);
    cur.props.deviceType = atoi(argv[3]);
    int a = vk_mem_zc_active();
    if (pre) {
        cur.device = (void *)1;
        int b = vk_mem_zc_active();
        printf("%d %d %d\n", a, b, logs);
        return 0;
    }
    int d = 0;
    if (argc > 4 && !strcmp(argv[4], "dead")) {
        __atomic_store_n(&dead, 1, __ATOMIC_RELEASE);
        d = vk_mem_zc_active();
        printf("%d %d %d\n", a, d, logs);
        return 0;
    }
    printf("%d %d\n", a, logs);
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = srccut.function(SOURCE, "static int zc_on(") + "\n" + srccut.function(SOURCE, "int vk_mem_zc_active(")
    return srccut.build(tmp_path_factory.mktemp("zc"), HARNESS, {"zc.inc": cut})


@pytest.mark.parametrize(
    ("env", "dma", "dev_type", "expected"),
    [
        (None, 1, 1, "1 1"),      # unset on iGPU with dma-buf -> auto on
        ("", 1, 1, "1 1"),        # empty -> auto on
        ("auto", 1, 1, "1 1"),    # explicit auto on iGPU -> on
        ("auto", 1, 2, "0 0"),    # discrete GPU -> off
        ("auto", 0, 1, "0 0"),    # no dma-buf -> off
        ("0", 1, 1, "0 0"),       # explicit 0 overrides iGPU
        ("1", 1, 2, "1 1"),       # explicit 1 on discrete GPU with dma-buf -> on
        ("1", 0, 1, "0 1"),       # explicit 1 without dma-buf -> off + warning
        ("bogus", 1, 1, "0 1"),   # invalid value -> off + warning
    ],
)
def test_zc_on_modes(
    exe: Path, monkeypatch: pytest.MonkeyPatch, env: str | None, dma: int, dev_type: int, expected: str
) -> None:
    if env is None:
        monkeypatch.delenv("MKW_UDMABUF", raising=False)
    else:
        monkeypatch.setenv("MKW_UDMABUF", env)
    r = srccut.run(exe, "init", str(dma), str(dev_type))
    assert r.returncode == 0 and r.stdout.strip() == expected, r.stdout + r.stderr


def test_pre_init_does_not_latch_and_dead_disables(exe: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MKW_UDMABUF", raising=False)
    r = srccut.run(exe, "pre", "1", "1")
    assert r.returncode == 0 and r.stdout.strip() == "0 1 1", r.stdout + r.stderr
    r = srccut.run(exe, "init", "1", "1", "dead")
    assert r.returncode == 0 and r.stdout.strip() == "1 0 1", r.stdout + r.stderr
