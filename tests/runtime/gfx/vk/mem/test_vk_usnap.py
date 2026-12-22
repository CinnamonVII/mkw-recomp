"""Which storage buffers go into the submit-time snapshot (runtime/gfx/vk/mem/vk_usnap.c usnap_ssbo_wanted,
usnap_dynamic), cut from the source with two NVN pools, the game's per-frame ring (CPU_UNCACHED) and a cached one:

- with MKW_USNAP_SSBO, storage buffers up to 16 KiB always, larger ones up to the limit only in the CPU_UNCACHED ring,
  every pool with MKW_USNAP_SSBO_ANY, and none past 16 KiB with MKW_USNAP_EXT=0 (9fbe69fc, #982: with MKW_UDMABUF the
  replay recorded ~10 ms after the submit and drew the game's rewritten per-frame data from the next frame); the limit
  stops at MAX_RANGE, and nothing goes in without MKW_USNAP_SSBO.
- usnap_dynamic answers from the last pool it found only for a range inside that pool.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_usnap.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_usnap.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// a fix undone (tools/tests/undo_fix.py) leaves its stub unused
#pragma GCC diagnostic ignored "-Wunused-function"

#define MAX_RANGE (256u << 10)
typedef struct { int32_t stage, index; uint64_t addr, size; } p_bind_buf;
typedef struct { void *mem; uint64_t size; uint32_t flags; } pool_t;
static const char *cfg_get(const char *k) { return getenv(k); }
static int vk_mem_zc_active(void) {
    const char *e = getenv("FAKE_ZC");
    return e && atoi(e) != 0;
}
static int rt_knob(const char *name, const char *def) {
    char k[64];
    snprintf(k, sizeof k, "MKW_%s", name);
    return atoi(getenv(k) ? getenv(k) : def);
}
#define RT_KNOB_ON(m) ((m) == 1)
static void rt_log(const char *f, ...) { (void)f; }

// the ring [1 MiB, 2 MiB) is CPU_UNCACHED (flags 2), [3 MiB, 4 MiB) cached
static const pool_t pools[] = {{(void *)(uintptr_t)(1u << 20), 1u << 20, 2}, {(void *)(uintptr_t)(3u << 20), 1u << 20, 0}};
static const pool_t *nvn_pool_find(uint64_t addr, uint64_t size) {
    for (int i = 0; i < 2; i++) {
        uint64_t lo = (uint64_t)(uintptr_t)pools[i].mem;
        if (addr >= lo && addr < lo + pools[i].size) return &pools[i];
    }
    (void)size;
    return NULL;
}

#include "usnap.inc"

int main(int argc, char **argv) {   // ADDR SIZE ...: whether each storage buffer is wanted
    for (int i = 1; i + 1 < argc; i += 2) {
        p_bind_buf b = {0, 0, strtoull(argv[i], NULL, 0), strtoull(argv[i + 1], NULL, 0)};
        int w = usnap_ssbo_wanted(&b);
        printf("%d", w);
    }
    uint64_t m = vk_usnap_ssbo_max();
    printf(" %llu\n", (unsigned long long)(m >> 10));
    return 0;
}
"""

RING, CACHED, NONE = 1 << 20, 3 << 20, 6 << 20
K = 1 << 10


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = "".join(
        srccut.function(SOURCE, head)
        for head in (
            "uint64_t vk_usnap_ssbo_max(void)",
            "int usnap_dynamic(",
            "static int ext_on(void)",
            "int usnap_ssbo_wanted(",
        )
    )
    return srccut.build(tmp_path_factory.mktemp("usnap"), HARNESS, {"usnap.inc": cut})


# each buffer: 8 KiB in the cached pool, 32 KiB in the ring, 32 KiB cached, 48 KiB outside every pool, 80 KiB in the ring
BUFFERS = [(CACHED, 8 * K), (RING + 0x1000, 32 * K), (CACHED + 0x1000, 32 * K), (NONE, 48 * K), (RING, 80 * K)]


@pytest.mark.parametrize(
    ("env", "says"),
    [
        ({}, "00000 0"),  # off by default when zero-copy is inactive
        ({"FAKE_ZC": "1"}, "11001 128"),  # auto 128 KiB when zero-copy pools are active
        ({"FAKE_ZC": "1", "MKW_USNAP_SSBO": "0"}, "00000 0"),  # explicit 0 still disables
        ({"MKW_USNAP_SSBO": "64"}, "11000 64"),  # 9fbe69fc, #982: small always, larger in the ring only
        ({"MKW_USNAP_SSBO": "64", "MKW_USNAP_SSBO_ANY": "1"}, "11110 64"),
        ({"MKW_USNAP_SSBO": "64", "MKW_USNAP_EXT": "0"}, "10000 64"),
        ({"MKW_USNAP_SSBO": "100000"}, "11001 256"),  # the limit stops at MAX_RANGE
    ],
)
def test_the_storage_buffers_in_the_snapshot(
    exe: Path, monkeypatch: pytest.MonkeyPatch, env: dict[str, str], says: str
) -> None:
    for k in ("FAKE_ZC", "MKW_USNAP_SSBO", "MKW_USNAP_SSBO_ANY", "MKW_USNAP_EXT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    r = srccut.run(exe, *(str(v) for b in BUFFERS for v in b))
    assert r.returncode == 0 and r.stdout.strip() == says, r.stdout + r.stderr
