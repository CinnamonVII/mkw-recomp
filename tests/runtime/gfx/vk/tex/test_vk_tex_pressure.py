"""Defaults of the VRAM pressure eviction and the purge out of races in runtime/gfx/vk/tex/vk_tex_pressure.c, cut from
the real source with the GPU's heaps, the clock, the race scene and the purge's texture walk scripted:

- tight_budget, the default of both: a discrete GPU whose largest device-local heap is more than 4 and up to 8 GiB
  (#747, #481), or an integrated GPU whose largest device-local heap is over 2 GiB with a memory cap of 8 GiB or less;
  off on tiny APU carve-outs (<= 2 GiB), 32 GB APUs (cap > 8 GiB), 4 GB and 12 GB or more discrete cards.
- MKW_TEX_RACE_PURGE follows it: on such a GPU, with nothing set, every recreatable texture goes RP_FIRST_MS after a
  race ends and the idle ones every RP_EVERY_MS after; MKW_TEX_RACE_PURGE=0 turns it off, =1 turns it on elsewhere.

Usage: uv run pytest tests/runtime/gfx/vk/tex/test_vk_tex_pressure.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/tex/vk_tex_pressure.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    VK_MAX_MEMORY_HEAPS = 16,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1,
};

typedef struct { uint64_t size; uint32_t flags; } VkMemoryHeap;
typedef struct { uint32_t deviceType; } VkPhysicalDeviceProperties;
typedef struct { uint32_t memoryHeapCount; VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS]; } VkPhysicalDeviceMemoryProperties;
typedef struct { VkPhysicalDeviceProperties props; VkPhysicalDeviceMemoryProperties mem_props; uint64_t mem_cap_mib; } VkCtx;
typedef struct { uint64_t blocks, allocs, budget, usage; } Heaps;

// the runtime's knob rule (runtime/core/diag/perf.c rt_knob), the environment standing in for mkw.ini
static const char *cfg_get(const char *k) { return getenv(k); }
static int rt_knob(const char *name, const char *def) {
    char key[64];
    snprintf(key, sizeof key, "MKW_%s", name);
    const char *e = cfg_get(key);
    if (!e || !*e) e = def;
    return !strcmp(e, "ab") ? 2 : !strcmp(e, "ba") ? 3 : strcmp(e, "0") != 0;
}
#define RT_KNOB_ON(mode) ((mode) == 1)
#define rt_log(...) (printf("log: "), printf(__VA_ARGS__), printf("\n"))

static uint64_t now_ms;
static int racing;
static uint64_t plat_now_ms(void) { return now_ms; }
static int race_scene_on(void) { return racing; }
static uint64_t fake_blocks, fake_budget;
static Heaps device_local(VkCtx *c) { (void)c; Heaps h = {.blocks = fake_blocks, .budget = fake_budget}; return h; }
static int drop_textures(VkCtx *c, uint32_t min_age, uint64_t *bytes) {
    (void)c;
    printf("drop at %llu ms: idle >= %u\n", (unsigned long long)now_ms, min_age);
    *bytes += 1 << 20;
    return 1;
}
static void vk_headroom_drop(void) { printf("headroom drop\n"); }

#include "pressure.inc"

int main(int argc, char **argv) {   // null | packed BLOCKS_MIB ALLOCS_MIB BUDGET_MIB | DISCRETE HEAP0_MIB [HEAP2_MIB] [race]
    if (argv[1][0] == 'n') {
        printf("%d\n", tight_budget(NULL));
        return 0;
    }
    if (argv[1][0] == 'p') {
        Heaps s = {
            .blocks = strtoull(argv[2], NULL, 10) << 20,
            .allocs = strtoull(argv[3], NULL, 10) << 20,
            .budget = strtoull(argv[4], NULL, 10) << 20,
        };
        uint64_t low = s.budget / 100 * PRESSURE_LOW;
        printf("%d\n", pressure_packed(s, low));
        return 0;
    }
    VkCtx c = {0};
    c.props.deviceType = atoi(argv[1]) ? VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU : VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    c.mem_props.memoryHeapCount = 2;
    c.mem_props.memoryHeaps[0].size = strtoull(argv[2], NULL, 10) << 20;
    c.mem_props.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    c.mem_props.memoryHeaps[1].size = 16384ull << 20;
    if (argc > 3 && !strncmp(argv[3], "cap=", 4)) {
        c.mem_cap_mib = strtoull(argv[3] + 4, NULL, 10);
        if (argc > 4 && !strncmp(argv[4], "blk=", 4)) {
            fake_blocks = strtoull(argv[4] + 4, NULL, 10) << 20;
            fake_budget = 4608ull << 20;
        }
    } else if (argc > 3 && strcmp(argv[3], "race")) {
        c.mem_props.memoryHeapCount = 3;
        c.mem_props.memoryHeaps[2].size = strtoull(argv[3], NULL, 10) << 20;
        c.mem_props.memoryHeaps[2].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    }
    if (strcmp(argv[argc - 1], "race")) {
        printf("%d\n", tight_budget(&c));
        return 0;
    }
    // a race until 60 s, then the menus: a tick every 500 ms up to 90 s
    for (now_ms = 0; now_ms <= 90000; now_ms += 500) {
        racing = now_ms < 60000;
        tex_race_purge(&c);
    }
    return 0;
}
"""


def _cut() -> str:
    text = SOURCE.read_text(encoding="utf-8")
    defines = "".join(
        m.group(0) + "\n" for m in re.finditer(r"^#define (?:RP_|TIGHT_NOTE|PRESSURE_)[^\n]*", text, re.M)
    )
    return (
        defines
        + srccut.function(SOURCE, "static uint64_t largest_device_local(")
        + srccut.function(SOURCE, "static int tight_discrete(")
        + srccut.function(SOURCE, "static int tight_budget(")
        + srccut.function(SOURCE, "static void tex_race_purge(")
        + srccut.function(SOURCE, "static int pressure_packed(")
    )


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return srccut.build(tmp_path_factory.mktemp("pressure"), HARNESS, {"pressure.inc": _cut()})


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["null"], "0"),
        (["packed", "5818", "5056", "6314"], "0"),  # +5 MiB over PRESSURE_LOW: hysteresis prevents thrashing
        (["packed", "5818", "5328", "6314"], "1"),  # +277 MiB over PRESSURE_LOW: triggers eviction pass
        (["packed", "4200", "3684", "4437"], "0"),  # +134 MiB over 3550 < budget/25 (177 MiB): proportional hysteresis
        (["packed", "4200", "3750", "4437"], "1"),  # +200 MiB over 3550 > budget/25 (177 MiB): triggers eviction pass
        (["0", "512", "cap=6144"], "0"),    # tiny Windows APU carve-out (<= 2 GiB)
        (["0", "5572", "cap=6656"], "1"),   # 16 GB integrated APU (Z1 Extreme, capped <= 8 GiB)
        (["0", "7765", "cap=6144"], "1"),   # 16 GB Iris Xe / UMA (capped <= 8 GiB)
        (["0", "18467", "cap=12544"], "0"), # 32 GB APU (cap > 8 GiB)
        (["1", "4035"], "0"),  # GTX 1050 Ti 4 GB
        (["1", "4096"], "0"),  # 4 GiB boundary
        (["1", "6144"], "1"),  # RTX 2060 6 GB
        (["1", "7168"], "1"),  # RX 580 8 GB
        (["1", "7910", "214"], "1"),  # RTX 5050 8 GB + BAR heap
        (["1", "7989", "256"], "1"),  # RTX 2070 SUPER 8 GB + 256 MiB BAR heap
        (["1", "8192"], "1"),  # 8 GiB boundary
        (["1", "12011"], "0"),  # RTX 4070 SUPER 12 GB
        (["1", "16304"], "0"),  # RX 9070 XT 16 GB
    ],
)
def test_tight_budget_by_gpu(exe: Path, args: list[str], expected: str) -> None:
    r = srccut.run(exe, *args)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expected


def _drops(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(("drop", "headroom"))]


def test_race_purge_on_by_default_on_an_8_gb_card(exe: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MKW_TEX_RACE_PURGE", raising=False)
    r = srccut.run(exe, "1", "7910", "214", "race")
    assert r.returncode == 0, r.stderr
    assert "(default: GPU with 4-8 GiB budget)" in r.stdout
    assert _drops(r.stdout) == [
        "drop at 66000 ms: idle >= 1",  # RP_FIRST_MS after the race: every recreatable texture
        "headroom drop",
        "drop at 86000 ms: idle >= 64",  # then the idle ones every RP_EVERY_MS
    ]


@pytest.mark.parametrize("heap", ["4035", "12011"])
def test_race_purge_off_by_default_elsewhere(exe: Path, monkeypatch: pytest.MonkeyPatch, heap: str) -> None:
    monkeypatch.delenv("MKW_TEX_RACE_PURGE", raising=False)
    r = srccut.run(exe, "1", heap, "race")
    assert r.returncode == 0, r.stderr
    assert _drops(r.stdout) == []


@pytest.mark.parametrize(("blocks_mib", "purges"), [("3000", False), ("3600", True)])
def test_igpu_race_purge_is_pressure_gated(
    exe: Path, monkeypatch: pytest.MonkeyPatch, blocks_mib: str, purges: bool
) -> None:
    monkeypatch.delenv("MKW_TEX_RACE_PURGE", raising=False)
    r = srccut.run(exe, "0", "6144", "cap=6912", f"blk={blocks_mib}", "race")
    assert r.returncode == 0, r.stderr
    assert bool(_drops(r.stdout)) == purges


@pytest.mark.parametrize(("value", "heap", "purges"), [("0", "7910", False), ("1", "12011", True)])
def test_race_purge_set_by_the_player(
    exe: Path, monkeypatch: pytest.MonkeyPatch, value: str, heap: str, purges: bool
) -> None:
    monkeypatch.setenv("MKW_TEX_RACE_PURGE", value)
    r = srccut.run(exe, "1", heap, "race")
    assert r.returncode == 0, r.stderr
    assert bool(_drops(r.stdout)) == purges
    assert "(default" not in r.stdout


DROP_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { void *vma; } VkCtx;
typedef void *VmaAllocation;
typedef struct { uint64_t size; } VmaAllocationInfo;
typedef struct Tex {
    struct { uint8_t mirrored, gpu_owned; } pub;
    VmaAllocation alloc;
    uint32_t seen;
    int released;
    uint8_t gpu_dirty;
    struct Tex *rel_prev, *rel_next;
    int id;
    uint64_t size;
} Tex;

static struct { uint32_t cap, n; Tex **vals; } by_key;
static Tex *slots[16];
static Tex *rel_head, *rel_tail;
static uint32_t submit_epoch = 100;

static void vmaGetAllocationInfo(void *vma, VmaAllocation a, VmaAllocationInfo *vi) {
    (void)vma;
    vi->size = ((Tex *)a)->size;
}
static void destroy_idle(Tex *e) {
    printf("drop %d\n", e->id);
    if (e->released) {
        if (e->rel_prev) e->rel_prev->rel_next = e->rel_next;
        else rel_head = e->rel_next;
        if (e->rel_next) e->rel_next->rel_prev = e->rel_prev;
        else rel_tail = e->rel_prev;
    }
    for (uint32_t i = 0; i < by_key.cap; i++)
        if (slots[i] == e) slots[i] = NULL;
}

#include "age.inc"
#include "recreatable.inc"
#include "drop.inc"

static Tex *mk(int id, int mirrored, int gpu_owned, int gpu_dirty, int released, uint32_t seen) {
    Tex *e = calloc(1, sizeof *e);
    e->id = id, e->alloc = e, e->size = 4ull << 20;
    e->pub.mirrored = (uint8_t)mirrored, e->pub.gpu_owned = (uint8_t)gpu_owned;
    e->gpu_dirty = (uint8_t)gpu_dirty, e->released = released, e->seen = seen;
    slots[id] = e, by_key.n++;
    if (released) {
        e->rel_prev = rel_tail;
        if (rel_tail) rel_tail->rel_next = e;
        else rel_head = e;
        rel_tail = e;
    }
    return e;
}

int main(void) {
    by_key.cap = 16, by_key.vals = slots;
    mk(0, 1, 0, 0, 1, 10);   // released recreatable: goes
    mk(1, 0, 1, 0, 1, 10);   // released GPU-only render target: stays (#996)
    mk(2, 1, 1, 1, 1, 10);   // released mirrored GPU-written: stays (#996)
    mk(3, 1, 0, 0, 1, 10);   // released recreatable: goes
    mk(4, 1, 0, 0, 0, 90);   // live recreatable idle >= 1: goes
    mk(5, 1, 0, 0, 0, 100);  // live recreatable used in this submit: stays
    mk(6, 0, 1, 0, 0, 10);   // live GPU-only: stays
    VkCtx c = {0};
    uint64_t bytes = 0;
    int out = drop_textures(&c, 1, &bytes);
    printf("out %d mib %llu\n", out, (unsigned long long)(bytes >> 20));
    return 0;
}
"""


@pytest.fixture(scope="module")
def drop_exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    evict = ROOT / "runtime/gfx/vk/tex/vk_tex_evict.c"
    cuts = {
        "age.inc": srccut.function(SOURCE, "static uint32_t age_of("),
        "recreatable.inc": srccut.function(evict, "int tex_recreatable("),
        "drop.inc": srccut.function(SOURCE, "static int drop_textures("),
    }
    return srccut.build(
        tmp_path_factory.mktemp("pressure_drop"), DROP_HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror")
    )


def test_race_purge_off_by_default_on_capped_igpu(exe: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tight capped iGPUs enable pressure-gated race purge by default; MKW_TEX_RACE_PURGE=0 still disables it."""
    monkeypatch.delenv("MKW_TEX_RACE_PURGE", raising=False)
    r = srccut.run(exe, "0", "5572", "cap=6656", "race")
    assert r.returncode == 0, r.stderr
    assert bool(_drops(r.stdout))
    monkeypatch.setenv("MKW_TEX_RACE_PURGE", "0")
    r2 = srccut.run(exe, "0", "5572", "cap=6656", "race")
    assert r2.returncode == 0, r2.stderr
    assert _drops(r2.stdout) == []


def test_race_purge_keeps_gpu_written_released_textures(drop_exe: Path) -> None:
    r = srccut.run(drop_exe)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["drop 0", "drop 3", "drop 4", "out 3 mib 12"]


CAND_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    VK_MAX_MEMORY_HEAPS = 16,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1,
};

typedef struct { uint64_t size; uint32_t flags; } VkMemoryHeap;
typedef struct { uint32_t propertyFlags; } VkMemoryType;
typedef struct { uint32_t deviceType; } VkPhysicalDeviceProperties;
typedef struct {
    uint32_t memoryHeapCount, memoryTypeCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
    VkMemoryType memoryTypes[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;
typedef struct { VkPhysicalDeviceProperties props; VkPhysicalDeviceMemoryProperties mem_props; uint64_t mem_cap_mib; void *vma; } VkCtx;
typedef struct { uint64_t blocks, allocs, budget, usage; } Heaps;
typedef void *VmaAllocation;
typedef struct { uint64_t size; uint32_t memoryType; } VmaAllocationInfo;
typedef struct Tex {
    struct { uint8_t mirrored, gpu_owned; } pub;
    VmaAllocation alloc;
    uint32_t seen;
    uint8_t gpu_dirty, released;
    struct Tex *rel_prev, *rel_next;
    int id;
    uint64_t size;
    uint32_t mem_type;
} Tex;

static struct { uint32_t cap, n; Tex **vals; } by_key;
static Tex *slots[16];
static Tex *rel_head, *rel_tail;
static uint32_t submit_epoch = 20000;
static VkCtx g_ctx;
static Heaps g_heaps;

static VkCtx *vk_ctx(void) { return &g_ctx; }
static Heaps device_local(VkCtx *c) { (void)c; return g_heaps; }
static void tex_race_purge(VkCtx *c) { (void)c; }
static uint32_t idle_line(const VkCtx *c, int *mode) { (void)c; *mode = 1; return 1000; }
#define RT_KNOB_ON(mode) ((mode) == 1)
#define rt_log(...) ((void)0)
static void vmaGetAllocationInfo(void *vma, VmaAllocation a, VmaAllocationInfo *vi) {
    (void)vma;
    Tex *e = a;
    vi->size = e->size;
    vi->memoryType = e->mem_type;
}
static int tex_recreatable(const Tex *e) { return e->pub.mirrored && !e->pub.gpu_owned && !e->gpu_dirty; }
static void destroy_idle(Tex *e) {
    printf("evict %d\n", e->id);
    if (e->released) {
        if (e->rel_prev) e->rel_prev->rel_next = e->rel_next;
        else rel_head = e->rel_next;
        if (e->rel_next) e->rel_next->rel_prev = e->rel_prev;
        else rel_tail = e->rel_prev;
    }
    for (uint32_t i = 0; i < by_key.cap; i++)
        if (slots[i] == e) slots[i] = NULL;
}

#include "pressure_cand.inc"

static Tex *mk(int id, uint64_t mib, uint32_t mem_type, uint32_t age) {
    Tex *e = calloc(1, sizeof *e);
    e->id = id, e->alloc = e, e->size = mib << 20, e->mem_type = mem_type;
    e->pub.mirrored = 1, e->seen = submit_epoch - age;
    slots[id] = e, by_key.n++;
    return e;
}

static Tex *mk_rel(int id, uint64_t mib, uint32_t mem_type, uint32_t age, int gpu_written) {
    Tex *e = mk(id, mib, mem_type, age);
    e->released = 1;
    if (gpu_written) e->gpu_dirty = 1;
    e->rel_prev = rel_tail;
    if (rel_tail) rel_tail->rel_next = e;
    else rel_head = e;
    rel_tail = e;
    return e;
}

int main(void) {
    g_ctx.vma = &g_ctx;
    g_ctx.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    g_ctx.mem_props.memoryTypeCount = 2;
    g_ctx.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    g_ctx.mem_props.memoryTypes[1].propertyFlags = 0;   // host-spilled
    // budget 4437 MiB -> iGPU low 84% = 3727 MiB -> hyst 177 MiB; allocs 3950 > low + hyst, usage 4500 > budget
    g_heaps = (Heaps){4200ull << 20, 3950ull << 20, 4437ull << 20, 4500ull << 20};
    by_key.cap = 16, by_key.vals = slots;

    mk(0, 147, 0, 2000);   // large VRAM, age 2000 <= 4 * 1000: PROTECTED (skipped)
    mk(1, 147, 0, 3968);   // large VRAM, age 3968 -> 4000 across 2 paced continuations: boundary, PROTECTED
    mk(2, 147, 0, 5000);   // large VRAM, age 5000 > 4 * 1000: eligible, sorted AFTER normal VRAM
    mk(3, 16, 0, 1500);    // normal VRAM, age 1500: evicted 2nd (after older normal)
    mk(4, 16, 0, 2500);    // normal VRAM, age 2500: evicted 1st among normal VRAM
    mk(5, 8, 1, 1200);     // host-spilled (away): evicted FIRST despite younger age
    mk(6, 147, 1, 1200);   // host-spilled even if large: evicted FIRST (with away)
    mk(7, 16, 0, 500);     // too fresh (age <= 1000): skipped
    mk_rel(8, 16, 0, 300, 0);   // released recreatable idle > line/4 (250): evicted BEFORE live!
    mk_rel(9, 16, 0, 100, 0);   // released recreatable fresh (<= 250): kept
    mk_rel(10, 16, 0, 500, 1);  // released GPU-written: kept

    // Pass 1: evicts idle released(8, 16 MiB) first, then away(5, 8 MiB), then away(6, 147 MiB), pausing at the 32 MiB cap.
    tex_pressure();
    assert(slots[8] == NULL && slots[5] == NULL && slots[6] == NULL && slots[9] != NULL && slots[10] != NULL);
    assert(slots[4] != NULL && slots[3] != NULL && slots[2] != NULL);
    submit_epoch += 8;   // before PRESSURE_MORE: skipped
    tex_pressure();
    assert(slots[4] != NULL);
    submit_epoch += 8;   // Pass 2: evicts normal(4,3) = 32 MiB and pauses.
    tex_pressure();
    assert(slots[4] == NULL && slots[3] == NULL && slots[2] != NULL);
    submit_epoch += 16;  // Pass 3: evicts large(2) = 147 MiB.
    tex_pressure();
    assert(slots[0] != NULL && slots[1] != NULL && slots[7] != NULL && slots[9] != NULL && slots[10] != NULL);
    assert(slots[2] == NULL && slots[3] == NULL && slots[4] == NULL && slots[5] == NULL && slots[6] == NULL && slots[8] == NULL);
    return 0;
}
"""


def test_pressure_protects_large_vram_textures_and_orders_candidates(tmp_path: Path) -> None:
    text = SOURCE.read_text(encoding="utf-8")
    defines = "".join(m.group(0) + "\n" for m in re.finditer(r"^#define PRESSURE_[^\n]*", text, re.M))
    cut = (
        defines
        + srccut.function(SOURCE, "static uint32_t age_of(")
        + srccut.between(SOURCE, "typedef struct { Tex *e;", "static int cand_cmp(")
        + srccut.function(SOURCE, "static int cand_cmp(")
        + srccut.function(SOURCE, "static int outside_vram(")
        + srccut.function(SOURCE, "static int pressure_packed(")
        + srccut.function(SOURCE, "void tex_pressure(")
    )
    exe = srccut.build(
        tmp_path, CAND_HARNESS, {"pressure_cand.inc": cut}, name="cand", flags=("-std=gnu11", "-Wall", "-Werror")
    )
    r = srccut.run(exe)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["evict 8", "evict 5", "evict 6", "evict 4", "evict 3", "evict 2"]


BURST_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    VK_MAX_MEMORY_HEAPS = 16,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1,
};

typedef struct { uint64_t size; uint32_t flags; } VkMemoryHeap;
typedef struct { uint32_t propertyFlags; } VkMemoryType;
typedef struct { uint32_t deviceType; } VkPhysicalDeviceProperties;
typedef struct {
    uint32_t memoryHeapCount, memoryTypeCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
    VkMemoryType memoryTypes[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;
typedef struct { VkPhysicalDeviceProperties props; VkPhysicalDeviceMemoryProperties mem_props; uint64_t mem_cap_mib; void *vma; } VkCtx;
typedef struct { uint64_t blocks, allocs, budget, usage; } Heaps;
typedef void *VmaAllocation;
typedef struct { uint64_t size; uint32_t memoryType; } VmaAllocationInfo;
typedef struct Tex {
    struct { uint8_t mirrored, gpu_owned; } pub;
    VmaAllocation alloc;
    uint32_t seen;
    uint8_t gpu_dirty, released;
    struct Tex *rel_prev, *rel_next;
    int id;
    uint64_t size;
    uint32_t mem_type;
} Tex;

static struct { uint32_t cap, n; Tex **vals; } by_key;
static Tex *rel_head, *rel_tail;
static uint32_t submit_epoch = 20000;
static VkCtx g_ctx;
static Heaps g_heaps;
static int g_passes;

static VkCtx *vk_ctx(void) { return &g_ctx; }
static Heaps device_local(VkCtx *c) { (void)c; return g_heaps; }
static void tex_race_purge(VkCtx *c) { (void)c; }
static uint32_t idle_line(const VkCtx *c, int *mode) { (void)c; *mode = 1; return 1000; }
#define RT_KNOB_ON(mode) ((mode) == 1)
#define rt_log(...) ((void)0)
static void vmaGetAllocationInfo(void *vma, VmaAllocation a, VmaAllocationInfo *vi) {
    (void)vma;
    Tex *e = a;
    vi->size = e->size;
    vi->memoryType = e->mem_type;
}
static int tex_recreatable(const Tex *e) { return e->pub.mirrored && !e->pub.gpu_owned && !e->gpu_dirty; }
static void destroy_idle(Tex *e) {
    if (e->rel_prev) e->rel_prev->rel_next = e->rel_next;
    else rel_head = e->rel_next;
    if (e->rel_next) e->rel_next->rel_prev = e->rel_prev;
    else rel_tail = e->rel_prev;
    g_passes += 0;
}

#include "pressure_burst.inc"

int main(void) {
    g_ctx.vma = &g_ctx;
    g_ctx.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    g_ctx.mem_props.memoryTypeCount = 1;
    g_ctx.mem_props.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    // 4608 MiB budget -> iGPU low 84% (3870 MiB), hyst 184 MiB. allocs 4300 triggers eviction.
    g_heaps = (Heaps){4550ull << 20, 4300ull << 20, 4608ull << 20, 4700ull << 20};
    by_key.cap = 0, by_key.vals = NULL;

    // 10 released recreatable textures of 32 MiB each: every pass hits the 32 MiB cap
    Tex tex[10] = {0};
    for (int i = 0; i < 10; i++) {
        tex[i].id = i, tex[i].alloc = &tex[i], tex[i].size = 32ull << 20;
        tex[i].pub.mirrored = 1, tex[i].released = 1, tex[i].seen = submit_epoch - 500;
        tex[i].rel_prev = rel_tail;
        if (rel_tail) rel_tail->rel_next = &tex[i];
        else rel_head = &tex[i];
        rel_tail = &tex[i];
    }

    int evictions = 0;
    for (int i = 0; i < 4; i++) {
        Tex *before = rel_head;
        tex_pressure();
        assert(rel_head != before);
        evictions++;
        submit_epoch += PRESSURE_MORE;
    }
    // After 4 consecutive capped passes, cooldown jumps to PRESSURE_SETTLE (600 submits): no pass at +16 or +400
    Tex *after_burst = rel_head;
    tex_pressure();
    assert(rel_head == after_burst);
    submit_epoch += 400;
    tex_pressure();
    assert(rel_head == after_burst);
    // Past PRESSURE_SETTLE (16 + 400 + 200 = 616 >= 600): resumes
    submit_epoch += 200;
    tex_pressure();
    assert(rel_head != after_burst && evictions == 4);
    puts("ok");
    return 0;
}
"""


def test_pressure_backs_off_after_capped_burst(tmp_path: Path) -> None:
    text = SOURCE.read_text(encoding="utf-8")
    defines = "".join(m.group(0) + "\n" for m in re.finditer(r"^#define PRESSURE_[^\n]*", text, re.M))
    cut = (
        defines
        + srccut.function(SOURCE, "static uint32_t age_of(")
        + srccut.between(SOURCE, "typedef struct { Tex *e;", "static int cand_cmp(")
        + srccut.function(SOURCE, "static int cand_cmp(")
        + srccut.function(SOURCE, "static int outside_vram(")
        + srccut.function(SOURCE, "static int pressure_packed(")
        + srccut.function(SOURCE, "void tex_pressure(")
    )
    exe = srccut.build(
        tmp_path, BURST_HARNESS, {"pressure_burst.inc": cut}, name="burst", flags=("-std=gnu11", "-Wall", "-Werror")
    )
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stdout + r.stderr
