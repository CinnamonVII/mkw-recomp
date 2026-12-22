"""The shadow merge by bytes of runtime/gfx/vk/mem/vk_mem_merge.c (merge_in, merge_back and its two write-backs),
cut from the real source and checked against a byte-by-byte reference over random ranges of host memory:

- a write-back copies to guest memory exactly the bytes the GPU changed (shadow != base), less, with
  MKW_SHADOW_CPU_WINS, those the CPU changed since the base (guest != base); it counts the GPU's bytes and the copied
  ones. merge_back_runs (MKW_MERGE_SIMD, 3d67c711) and merge_back_bytes give the same memory and counts, unaligned and
  across pages; MKW_WB_PAR's slices (f830c8a0, #641) the same as one pass, their stats combined.
- with a lazy base a page still trapped is skipped and a page may take its base from lazy_page_base.
- a sync (merge_in) takes the CPU's byte where the GPU left it at every base, updating the bases; a byte both changed
  goes to the CPU only with MKW_SHADOW_CPU_WINS, and a trapped page is left as it is.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_merge.py
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import subprocess

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_merge.c"

HARNESS = r"""
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

typedef int PlatMutex;
#define PLAT_MUTEX_INIT 0
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
#define MERGE_MAX (4ull << 20)
typedef struct { uint8_t *smap; uint64_t import_lo, import_hi; } PoolRec;
typedef struct LazyBase { int dummy; } LazyBase;
static int rt_knob(const char *name, const char *def) {
    char key[64];
    snprintf(key, sizeof key, "MKW_%s", name);
    const char *v = getenv(key);
    return atoi(v ? v : def);
}
#define RT_KNOB_ON(m) (m)
static void rt_log(const char *fmt, ...) { (void)fmt; }
static int mem_early_waits(void) { return 1; }
static uint64_t qpc(void) { return 0; }
static uint64_t thaws;
static void mem_thaw(uint64_t a, uint64_t n) { (void)a, (void)n; thaws++; }
static uint64_t trapped_page;   // merge_in: this page is trapped
static int mem_trapped(uint64_t x) { return (x & ~0xfffull) == trapped_page; }
static void mem_copy_out(uint8_t *dst, uint64_t addr, uint64_t len) { memcpy(dst, (const void *)(uintptr_t)addr, len); }
static int par_threads, par_items;
static void vk_wb_par(int n, void (*fn)(void *, int), void *ctx) { for (int i = 0; i < n; i++) fn(ctx, i), par_items++; }
static int vk_wb_par_threads(void) { return par_threads; }
static int vk_wb_par_inside(void) { return 0; }
// lazy bases: page % 3 == 0 still trapped (no base), 1 the range's base, 2 its own base from alt()
static uint8_t alt(uint64_t x) { return (uint8_t)(x * 7 + 3); }
static int page_class(uint64_t x) { return (int)((x >> 12) % 3); }
static int lazy_page_base(LazyBase *b, uint64_t x, const uint8_t *s, uint64_t n, uint8_t *tmp) {
    (void)b, (void)s;
    int c = page_class(x);
    if (c == 2) for (uint64_t k = 0; k < n; k++) tmp[k] = alt(x + k);
    return c;
}
static uint64_t lazy_skip_clean(LazyBase *b, uint64_t addr, const uint8_t *s, uint64_t size) {
    (void)b, (void)s;
    if ((addr & 4095) || size < 4096) return 0;
    uint64_t off = 0, lim = size > (32ull << 12) ? (32ull << 12) : (size & ~4095ull);
    while (off < lim && page_class(addr + off) == 0) off += 4096;
    return off;
}

#include "merge.inc"

static uint64_t rng = 88172645463325252ull;
static uint32_t rnd(void) { rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17; return (uint32_t)rng; }

// one write-back of size bytes at page offset off: impl 0 bytes, 1 runs, 2 merge_back; 1 when memory and counts match
static int one(int impl, int cw, int lazy, uint64_t off, uint64_t size) {
    uint8_t *buf = malloc(size + 3 * 4096), *s = malloc(size), *base = malloc(size), *before = malloc(size);
    uint8_t *g = (uint8_t *)(((uintptr_t)buf + 4095) & ~(uintptr_t)4095) + off;
    uint64_t addr = (uintptr_t)g;
    for (uint64_t i = 0; i < size; i++) base[i] = (uint8_t)rnd();
    memcpy(s, base, size), memcpy(g, base, size);
    for (uint64_t i = 0; i < size;) {   // the GPU's runs, the CPU's bytes, some of them over the same bytes
        uint64_t len = 1 + rnd() % 300, skip = rnd() % 900;
        if (rnd() % 4 == 0) skip += 5000;   // whole pages untouched
        for (uint64_t k = i; k < i + len && k < size; k++) s[k] ^= (uint8_t)(1 + rnd() % 255);
        i += len + skip;
    }
    for (uint64_t i = 0; i < size; i += 1 + rnd() % 97) g[i] ^= 0x5a;
    memcpy(before, g, size);
    uint64_t want_copy = 0, want_gpu = 0;
    uint8_t *want = malloc(size);
    memcpy(want, before, size);
    for (uint64_t i = 0; i < size; i++) {
        uint8_t b = base[i];
        if (lazy) {
            int c = page_class(addr + i);
            if (c == 0) continue;
            if (c == 2) b = alt(addr + i);
        }
        if (s[i] == b) continue;
        want_gpu++;
        if (cw && before[i] != b) continue;
        want[i] = s[i], want_copy++;
    }
    LazyBase lb;
    MergeStat st = {0};
    uint64_t copied;
    if (impl == 2) copied = merge_back(addr, size, s, base, lazy ? &lb : NULL), st.gpu = want_gpu;
    else {
        if (impl) merge_back_runs(addr, size, s, base, lazy ? &lb : NULL, cw, &st);
        else merge_back_bytes(addr, size, s, base, lazy ? &lb : NULL, cw, &st);
        copied = st.copied;
    }
    int ok = !memcmp(g, want, size) && copied == want_copy && st.gpu == want_gpu;
    if (!ok)
        printf("impl %d cw %d lazy %d off %llu size %llu: copied %llu want %llu gpu %llu want %llu memory %s\n", impl, cw,
               lazy, (unsigned long long)off, (unsigned long long)size, (unsigned long long)copied,
               (unsigned long long)want_copy, (unsigned long long)st.gpu, (unsigned long long)want_gpu,
               memcmp(g, want, size) ? "differs" : "same");
    free(buf), free(s), free(base), free(before), free(want);
    return ok;
}

// merge_back_sliced against merge_back_runs over the same bytes: the same memory and the same stats
static int sliced(uint64_t off, uint64_t size, int sparse) {
    uint8_t *buf = malloc(2 * (size + 8192)), *s = malloc(size), *base = malloc(size);
    uint8_t *g1 = (uint8_t *)(((uintptr_t)buf + 4095) & ~(uintptr_t)4095) + off, *g2 = g1 + ((size + 8191) & ~4095ull);
    for (uint64_t i = 0; i < size; i++) base[i] = (uint8_t)rnd(), s[i] = rnd() % 50 ? base[i] : (uint8_t)~base[i];
    if (sparse) memcpy(s, base, size - 4096);   // only the last page changed: the other slices have nothing
    memcpy(g1, base, size), memcpy(g2, base, size);
    MergeStat a, b;
    merge_back_runs((uintptr_t)g1, size, s, base, NULL, 0, &a);
    int did = merge_back_sliced((uintptr_t)g2, size, s, base, NULL, 0, &b);
    int ok = did && !memcmp(g1, g2, size) && a.lo == b.lo && a.hi == b.hi && a.gpu == b.gpu && a.copied == b.copied;
    if (!ok)
        printf("sliced off %llu size %llu: did %d lo %llu/%llu hi %llu/%llu gpu %llu/%llu copied %llu/%llu\n",
               (unsigned long long)off, (unsigned long long)size, did, (unsigned long long)a.lo, (unsigned long long)b.lo,
               (unsigned long long)a.hi, (unsigned long long)b.hi, (unsigned long long)a.gpu, (unsigned long long)b.gpu,
               (unsigned long long)a.copied, (unsigned long long)b.copied);
    free(buf), free(s), free(base);
    return ok;
}

int main(int argc, char **argv) {
    const char *w = argv[1];
    if (!strcmp(w, "back")) {
        int impl = atoi(argv[2]), cw = atoi(argv[3]), lazy = atoi(argv[4]), bad = 0, n = 0;
        static const uint64_t sizes[] = {1, 63, 64, 65, 4095, 4096, 4097, 9000, 70000};
        for (int r = 0; r < 4; r++)
            for (unsigned k = 0; k < sizeof sizes / sizeof *sizes; k++)
                for (uint64_t off = 0; off < 4096; off += 1361) bad += !one(impl, cw, lazy, off, sizes[k]), n++;
        printf("%d of %d\n", n - bad, n);
    } else if (!strcmp(w, "sliced")) {
        par_threads = 1;
        int ok = sliced(100, 600 << 10, 0) && sliced(0, 1 << 20, 0) && sliced(4000, (8 << 20) - 4096, 0) &&
                 sliced(0, 1 << 20, 1);
        printf("sliced %d items %d\n", ok, par_items);
        par_items = 0;
        uint8_t s[16] = {1}, base[16] = {0}, g[16] = {0};
        MergeStat st;
        printf("small %d items %d\n", merge_back_sliced((uintptr_t)g, 16, s, base, NULL, 0, &st), par_items);
    } else if (!strcmp(w, "in")) {   // merge_in over 8 bytes with two bases
        static uint8_t guest[8192] __attribute__((aligned(4096))), shadow[8192], b0[8], b1[8];
        PoolRec r = {shadow, (uintptr_t)guest, (uintptr_t)guest + 8192};
        // byte: 0 nobody, 1 CPU only, 2 GPU only, 3 both, 4 both, the GPU's write already in base 1 (a later part's)
        memset(shadow, 0x10, 8), memset(b0, 0x10, 8), memset(b1, 0x10, 8), memset(guest, 0x10, 8);
        guest[1] = 0x21, shadow[2] = 0x32, guest[3] = 0x23, shadow[3] = 0x33, guest[4] = 0x24, b1[4] = 0x44;
        shadow[4] = 0x44, b0[4] = 0x10;
        uint8_t *bases[2] = {b0, b1};
        uint64_t blo[2] = {(uintptr_t)guest, (uintptr_t)guest};
        trapped_page = 0;
        uint64_t n = merge_in(&r, (uintptr_t)guest, (uintptr_t)guest + 8, bases, blo, 2, NULL);
        printf("copied %llu over %llu shadow", (unsigned long long)n, (unsigned long long)merge_over);
        for (int i = 0; i < 5; i++) printf(" %02x", shadow[i]);
        printf(" bases %02x %02x %02x %02x\n", b0[1], b1[1], b0[3], b1[3]);
        guest[4096] = 0x99;   // a trapped page: its shadow is current already
        trapped_page = (uintptr_t)guest + 4096;
        printf("trapped %llu\n", (unsigned long long)merge_in(&r, (uintptr_t)guest + 4096, (uintptr_t)guest + 4100, bases, blo, 0, NULL));
    }
    return 0;
}
"""


@pytest.fixture(scope="module", params=["plain", "avx2"])
def exe(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Built twice: ne_mask's loop, and its AVX2 compare (the x86-64 build is x86-64-v3)."""
    if request.param == "avx2" and platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip("AVX2 is x86-64's")
    text = SOURCE.read_text(encoding="utf-8")
    cut = text[text.index("static int cpu_wins(") :]
    flags = ("-std=gnu11", "-O2") + (("-mavx2",) if request.param == "avx2" else ())
    return srccut.build(tmp_path_factory.mktemp("merge"), HARNESS, {"merge.inc": cut}, flags=flags)


def run(exe: Path, *args: str, **env: str) -> list[str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("MKW_")} | env
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=60, env=e)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


@pytest.mark.parametrize("impl", [0, 1], ids=["bytes", "runs"])
@pytest.mark.parametrize("cw", [0, 1], ids=["gpu-wins", "cpu-wins"])
@pytest.mark.parametrize("lazy", [0, 1], ids=["base", "lazy"])
def test_write_back_matches_the_reference(exe: Path, impl: int, cw: int, lazy: int) -> None:
    assert run(exe, "back", str(impl), str(cw), str(lazy)) == ["144 of 144"]


@pytest.mark.parametrize("simd", ["0", "1"])
@pytest.mark.parametrize("cw", ["0", "1"])
def test_merge_back_under_its_knobs(exe: Path, simd: str, cw: str) -> None:
    assert run(exe, "back", "2", cw, "0", MKW_MERGE_SIMD=simd, MKW_SHADOW_CPU_WINS=cw) == ["144 of 144"]


def test_slices_give_one_pass(exe: Path) -> None:
    # 600 KiB, 1 MiB and 8 MiB less a page, cut at 128 KiB multiples of the address (the buffer's: not fixed here)
    out = run(exe, "sliced")
    assert out[0].startswith("sliced 1 items ") and int(out[0].split()[-1]) >= 5 + 8 + 63 + 8
    assert out[1] == "small 0 items 0"  # under 512 KiB: not sliced


@pytest.mark.parametrize(("cw", "want"), [("1", "copied 3 over 2 shadow 10 21 32 23 24 bases 21 21 23 23"),
                                          ("0", "copied 1 over 0 shadow 10 21 32 33 44 bases 21 21 10 10")])  # fmt: skip
def test_merge_in(exe: Path, cw: str, want: str) -> None:
    # bytes 3 and 4, changed by both: the CPU's with MKW_SHADOW_CPU_WINS (it differs from every base), else the GPU's
    assert run(exe, "in", MKW_SHADOW_CPU_WINS=cw) == [want, "trapped 0"]
