"""Page marks (MKW_PAGE_MARKS, runtime/core/memory/memory_marks.c) without the game: every store the lifter makes
marks each 4 KiB page it changes, and the table's reader gives back exactly the marked pages.

Why: with the marks answering the write tracking, a page written with no mark is never sent to the GPU again (stale
geometry or textures). On 06/12/2026 the check mode (MKW_PAGE_MARKS=check) took thirteen game runs, ~30 s of each only
to reach the race, one retouch at a time. Here, in seconds:
- the lifter (recomp/lifter.py) on random words of the load/store group and DC ZVA, as the x86 build lifts them
  (simd='c'), each run on random registers with the base pointing into a test buffer: every page whose bytes changed
  has its mark (RT_MARK, runtime/cpu/cpu.h, counted by the harness). A control store without a mark must be caught.
- mem_mark and marks_written cut out of runtime/core/memory/memory_marks.c (tests/_lib/srccut.py): ranges across
  pages, the address limit, pages in order, max, a reset that clears only what it reported, the eight-page skip.
Not covered: host code that writes the guest's memory without mem_mark (the writers check mode still finds in the load).

Usage: uv run pytest tests/runtime/core/memory/test_memory_marks.py
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "recomp"), str(ROOT / "tools/cpu"), str(ROOT / "tests/_lib")]
pytest.importorskip("capstone")
import srccut  # noqa: E402
from lifter import Lifter, Unsupported  # noqa: E402
from memop import mem_operand, shape  # noqa: E402

SOURCE = ROOT / "runtime/core/memory/memory_marks.c"
WORDS, PER_SHAPE, RUNS, SEED = 30000, 3, 6, 6122026
# Atomics and exclusives fault on ARM when not naturally aligned (the game never crosses a page with one): their base
# stays aligned in every run, so they mark only their first byte's page (cpu.h)
ALIGNED = re.compile(r"^(ld(add|clr|eor|set|smax|smin|umax|umin)|st(add|clr|eor|set|smax|smin|umax|umin)|swp|casp?|"
                     r"ld[a]?x[rp]|st[l]?x[rp])")  # fmt: skip
DC_ZVA = 0xD50B7420  # | Rt

HARNESS = r"""
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include "cpu.h"
#include "simd.h"
/* The base sits 16 KiB in: scaled offsets reach +64 KiB (a Q register at #4095), pairs and unscaled -8 KiB */
#define MEM (128 * 1024)
#define BASE (16 * 1024)
_Alignas(4096) static uint8_t lift_mem[MEM], before[MEM];
static uint8_t marked[MEM / 4096];
static void mark(uint64_t a) {
    uint64_t o = a - (uint64_t)(uintptr_t)lift_mem;
    if (o < MEM) marked[o >> 12] = 1;
}
/* Every store of the lifted code marks through this macro (cpu.h ST*, atomics, the lifter's own RT_MARK) */
#undef RT_MARK
#define RT_MARK(a) mark((uint64_t)(a))
%(fns)s
typedef struct { void (*fn)(Cpu *); int base, index; long disp; int aligned; } Case;
static const Case cases[] = { %(cases)s };
#ifdef _WIN32
static jmp_buf jb;
#define SETJMP(b) setjmp(b)
#define LONGJMP(b) longjmp(b, 1)
#else
static sigjmp_buf jb;
#define SETJMP(b) sigsetjmp(b, 1)
#define LONGJMP(b) siglongjmp(b, 1)
#endif
static void on_fault(int s) { (void)s; LONGJMP(jb); }
static uint64_t rng = 88172645463325252ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static Cpu c;
int main(int argc, char **argv) {
    int runs = argc > 1 ? atoi(argv[1]) : 4;
    for (int k = 0; k < (int)(sizeof cases / sizeof cases[0]); k++) {
        int wrote = 0, faulted = 0, missed = 0;
        for (int r = 0; r < runs; r++) {
            for (int i = 0; i < MEM; i += 8) { uint64_t v = rnd(); memcpy(lift_mem + i, &v, 8); }
            memcpy(before, lift_mem, MEM);
            memset(&c, 0, sizeof c);
            for (int i = 0; i < 31; i++) c.x[i] = rnd();
            for (int i = 0; i < 32; i++) c.v[i] = (__uint128_t)rnd() << 64 | rnd();
            uint64_t mid = (uint64_t)(uintptr_t)lift_mem + BASE;
            c.sp = mid + 16 * (rnd() %% 64);
            /* Even runs: an aligned base. Odd runs: the access 1-15 bytes before a page's end, so a store that crosses
               into the next page has to mark both (RT_MARK_N) */
            int edge = r & 1 && !cases[k].aligned;
            uint64_t a = edge ? mid + 4096 * (1 + rnd() %% 4) - cases[k].disp - (1 + rnd() %% 15)
                               : mid + 16 * (rnd() %% 64);
            if (cases[k].base == 31) c.sp = a;
            else if (cases[k].base >= 0) c.x[cases[k].base] = a;
            if (cases[k].index >= 0 && cases[k].index != cases[k].base) c.x[cases[k].index] = edge ? 0 : rnd() %% 256;
            memset(marked, 0, sizeof marked);
            signal(SIGSEGV, on_fault);
#ifdef SIGBUS
            signal(SIGBUS, on_fault);
#endif
            if (SETJMP(jb)) { faulted++; continue; }
            cases[k].fn(&c);
            for (int p = 0; p < MEM / 4096; p++)
                if (memcmp(lift_mem + p * 4096, before + p * 4096, 4096)) wrote = 1, missed += !marked[p];
        }
        printf("%%d %%d %%d %%d\n", k, wrote, faulted, missed);
    }
    return 0;
}
"""
# Controls: a raw store must be caught, the marked one (ST32, cpu.h) must pass
CONTROLS = [("control: store without a mark", "*(volatile uint32_t *)(uintptr_t)c->x[0] = 0xdeadbeefu;", 0),
            ("control: ST32", "ST32(c->x[0], 0xdeadbeefu);", 0)]


def store_cases() -> list[tuple[str, str, int, int, int, int]]:
    """(name, C, base, index, displacement, aligned) of random load/store-group words the lifter makes plain C of, and DC ZVA."""
    from capstone import CS_ARCH_ARM64, CS_MODE_ARM, Cs

    cs, lift, rng = Cs(CS_ARCH_ARM64, CS_MODE_ARM), Lifter(0, "c"), random.Random(SEED)
    words = [DC_ZVA | rt for rt in (0, 3, 17)]
    words += [(rng.getrandbits(32) | 1 << 27) & ~(1 << 25) for _ in range(WORDS)]   # op0 x1x0: loads and stores
    out, by_shape = [], {}
    for w in words:
        ins = next(cs.disasm(w.to_bytes(4, "little"), 0x1000), None)
        if ins is None or ins.mnemonic.startswith("prfm"):
            continue
        try:
            li = lift.lift(w, 0x1000)
        except Unsupported:
            continue
        except Exception:  # noqa: BLE001 -- lift_coverage.py lists the lifter's errors
            continue
        if li.kind != "op" or "rt_" in li.code:
            continue
        base, index, disp = (w & 31, None, 0) if (w & ~31) == DC_ZVA else mem_operand(w)
        if base is None:
            continue
        key = shape(f"{ins.mnemonic} {ins.op_str}")
        if by_shape.setdefault(key, 0) >= PER_SHAPE:   # a few words of each form keep the build to seconds
            continue
        by_shape[key] += 1
        out.append((f"{w:08x} {ins.mnemonic} {ins.op_str}", li.code, base, -1 if index is None else index, disp,
                    int(bool(ALIGNED.match(ins.mnemonic)))))
    return out


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, int, int, int]]:
    cases = [(n, code, base, -1, 0, 0) for n, code, base in CONTROLS] + store_cases()
    fns = "\n".join(f"static void t{k}(Cpu *c) {{ {code} }}" for k, (_, code, *_) in enumerate(cases))
    table = ", ".join(f"{{t{k}, {b}, {i}, {d}L, {al}}}" for k, (_, _, b, i, d, al) in enumerate(cases))
    tmp = tmp_path_factory.mktemp("lift_marks")
    flags = ("-std=gnu11", "-O1", "-fno-strict-aliasing", "-march=x86-64-v3", "-w", f"-I{ROOT / 'runtime/cpu'}",
             f"-I{ROOT / 'runtime'}", f"-I{ROOT / 'runtime/core'}")
    exe = srccut.build(tmp, HARNESS % {"fns": fns, "cases": table}, {}, "lift_marks", flags, srccut.project_clang(tmp))
    out = srccut.run(exe, str(RUNS))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    rows = [tuple(int(x) for x in ln.split()) for ln in out.stdout.splitlines()]
    assert len(rows) == len(cases), f"{len(rows)} of {len(cases)} cases ran:\n{out.stderr[-2000:]}"
    return [(cases[k][0], wrote, faulted, missed) for k, wrote, faulted, missed in rows]


def test_controls(results: list[tuple[str, int, int, int]]) -> None:
    (_, w0, f0, m0), (_, w1, f1, m1) = results[:2]
    assert w0 and not f0 and m0 == RUNS, "a store without a mark went unseen: the check checks nothing"
    assert w1 and not f1 and m1 == 0, "ST32 left its page unmarked"


def test_every_lifted_store_marks_its_pages(results: list[tuple[str, int, int, int]]) -> None:
    stores = results[len(CONTROLS):]
    wrote = [r for r in stores if r[1]]
    assert len(wrote) >= 200, f"only {len(wrote)} of {len(stores)} cases wrote memory: the words miss the stores"
    missed = [f"{name}: {m} of {RUNS} runs" for name, _, _, m in stores if m]
    assert not missed, "stores that leave a changed page unmarked:\n" + "\n".join(missed[:30])
    faulted = [r for r in stores if r[2] == RUNS]
    assert len(faulted) <= len(stores) // 10, f"{len(faulted)} cases always faulted: {[r[0] for r in faulted[:5]]}"


MARKS = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define PAGE 0x1000ull
#define RT_ADDRESS_LIMIT (64 * PAGE)
static uint8_t marks[64];
#include "marks.inc"
static uint64_t got[64];
static int bad;
#define CHECK(x) do { if (!(x)) printf("FAIL line %d: %s\n", __LINE__, #x), bad++; } while (0)
int main(void) {
    mem_mark(0x1ffe, 4);                       /* across pages 1 and 2 */
    CHECK(marks[1] && marks[2] && !marks[0] && !marks[3]);
    mem_mark(0x3000, 0);                       /* nothing */
    CHECK(!marks[3]);
    mem_mark(62 * PAGE, 8 * PAGE);             /* clamped at the limit */
    CHECK(marks[62] && marks[63]);
    mem_mark(70 * PAGE, 1);                    /* past the limit: ignored */
    mem_mark(9 * PAGE + 5, 1);                 /* inside an eight-page group not at its start */
    uint64_t n = marks_written(0, 64 * PAGE, got, 64, 0);
    CHECK(n == 5 && got[0] == PAGE && got[1] == 2 * PAGE && got[2] == 9 * PAGE && got[4] == 63 * PAGE);
    CHECK(marks[1]);                           /* no reset: still marked */
    n = marks_written(0, 64 * PAGE, got, 2, 1);   /* max 2, reset: only those two cleared */
    CHECK(n == 2 && !marks[1] && !marks[2] && marks[9]);
    n = marks_written(8 * PAGE, 3 * PAGE, got, 64, 1);   /* a range starting on a group, shorter than eight */
    CHECK(n == 1 && got[0] == 9 * PAGE && !marks[9]);
    n = marks_written(0, 64 * PAGE, got, 64, 0);
    CHECK(n == 2 && got[0] == 62 * PAGE);
    printf(bad ? "bad\n" : "ok\n");
    return bad;
}
"""


def test_marks_table_reader(tmp_path: Path) -> None:
    cut = srccut.function(SOURCE, "void mem_mark(") + srccut.function(SOURCE, "static uint64_t marks_written(")
    exe = srccut.build(tmp_path, MARKS, {"marks.inc": cut}, "marks", ("-std=gnu11", "-Wall", "-Werror"))
    out = srccut.run(exe)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout + out.stderr


def test_host_writers_call_mem_mark() -> None:
    mem = (ROOT / "runtime/core/memory/memory.c").read_text(encoding="utf-8")
    romfs = (ROOT / "runtime/sdk/fs/romfs.c").read_text(encoding="utf-8")
    zstd = (ROOT / "runtime/sdk/ov/ov_zstd.c").read_text(encoding="utf-8")
    classic = (ROOT / "runtime/core/hacks/classic.c").read_text(encoding="utf-8")
    codec = (ROOT / "runtime/sdk/ov/ov_codec.c").read_text(encoding="utf-8")
    assert "mem_mark(a, n);" in mem
    assert "mem_mark((uintptr_t)buffer, n);" in romfs
    assert "mem_mark(dst, r);" in zstd and "mem_mark(a, 4)" in zstd and "mem_mark(a, 8)" in zstd
    assert "mem_mark(hit[h].at, span);" in classic
    assert "mem_mark((uint64_t)(uintptr_t)o, 0x20);" in codec
