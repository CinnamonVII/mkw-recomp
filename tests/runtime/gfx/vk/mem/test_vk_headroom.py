"""The VRAM headroom's sizing and top-up of runtime/gfx/vk/mem/vk_headroom.c (block_size, vram_tight, anchor_size, room,
top_up), cut from the real source over a scripted device (heaps, types, budgets) and VMA:

- a block is 256 MiB, or a heap eighth on a heap of 1 GiB or less; the anchor is half a block, a sixteenth for a
  host-visible type on a discrete GPU (the spare blocks held 512 MiB of RAM at the title, #821) unless shadow copies
  are live or VRAM is near its budget.
- a top-up that lands in an existing block frees it at once; one that brings a new block keeps it as the type's
  anchor, freeing the previous one; without room under 85 % of the budget the anchor goes and nothing is allocated.

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_headroom.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_headroom.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t VkDeviceSize;
typedef struct Alloc *VmaAllocation;
typedef void *VmaAllocator;
#define VK_MAX_MEMORY_HEAPS 16
enum { VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
       VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1, VK_SUCCESS = 0, VMA_MEMORY_USAGE_UNKNOWN = 0 };
typedef struct { VkDeviceSize size; uint32_t flags; } Heap;
typedef struct { uint32_t propertyFlags, heapIndex; } Type;
typedef struct {
    struct { Type memoryTypes[8]; Heap memoryHeaps[4]; uint32_t memoryHeapCount; } mem_props;
    struct { int deviceType; } props;
    VmaAllocator vma;
} VkCtx;
typedef struct { VkDeviceSize usage, budget; } VmaBudget;
typedef struct { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemoryRequirements;
typedef struct { int usage; } VmaAllocationCreateInfo;
typedef struct { VkDeviceSize blockSize; int dedicatedMemory; } VmaAllocationInfo2;
typedef int PlatMutex, PlatEvent;
static struct {
    int on, stop; volatile int32_t drop; PlatMutex lock; int started; PlatEvent ev; volatile uint32_t tid;
    volatile int64_t types, made, other; VmaAllocation anchor[64];
} H;
static int shadow_live;
static float fake_used_mb = 4000.0f, fake_total_mb = 16384.0f;
static void plat_mem_info(float *used_mb, float *total_mb, float *proc_mb) {
    *used_mb = fake_used_mb, *total_mb = fake_total_mb, *proc_mb = 2000.0f;
}
static VmaBudget budget[VK_MAX_MEMORY_HEAPS];
static int has_room_in_block;   // the next allocation lands in an existing block
static int freed, allocs;
struct Alloc { int id; VkDeviceSize size; };
static void vmaGetHeapBudgets(VmaAllocator a, VmaBudget *b) { (void)a; memcpy(b, budget, sizeof budget); }
static int vmaAllocateMemory(VmaAllocator v, const VkMemoryRequirements *r, const VmaAllocationCreateInfo *ai,
                             VmaAllocation *out, void *info) {
    (void)v, (void)ai, (void)info;
    *out = malloc(sizeof **out);
    (*out)->id = ++allocs, (*out)->size = r->size;
    if (!has_room_in_block) H.made++;   // on_allocate on this thread: a new block
    return VK_SUCCESS;
}
static void vmaFreeMemory(VmaAllocator v, VmaAllocation a) { (void)v; printf("free %d\n", a->id); freed++; free(a); }
static void vmaGetAllocationInfo2(VmaAllocator v, VmaAllocation a, VmaAllocationInfo2 *i) {
    (void)v, (void)a; i->blockSize = 256ull << 20, i->dedicatedMemory = 0;
}
static int plat_inc32(volatile int32_t *p) { return ++*p; }
static void rt_log(const char *f, ...) { (void)f; }

#include "headroom.inc"

#define MIB (1ull << 20)
int main(void) {
    VkCtx c = {0};
    c.mem_props.memoryHeapCount = 3;
    c.mem_props.memoryHeaps[0] = (Heap){8192 * MIB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};   // VRAM
    c.mem_props.memoryHeaps[1] = (Heap){256 * MIB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};    // the BAR
    c.mem_props.memoryHeaps[2] = (Heap){16384 * MIB, 0};                                // system memory
    c.mem_props.memoryTypes[0] = (Type){0, 0};
    c.mem_props.memoryTypes[1] = (Type){VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 1};
    c.mem_props.memoryTypes[2] = (Type){VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 2};
    c.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    budget[0] = (VmaBudget){1000 * MIB, 8000 * MIB};
    budget[1] = (VmaBudget){0, 256 * MIB};
    budget[2] = (VmaBudget){2000 * MIB, 16000 * MIB};
    printf("block %llu %llu %llu\n", block_size(&c, 0) / MIB, block_size(&c, 1) / MIB, block_size(&c, 2) / MIB);
    printf("anchor %llu %llu\n", anchor_size(&c, 0, 256 * MIB) / MIB, anchor_size(&c, 2, 256 * MIB) / MIB);
    shadow_live = 1;
    printf("shadow %llu\n", anchor_size(&c, 2, 256 * MIB) / MIB);
    shadow_live = 0;
    budget[0].usage = 6500 * MIB;   // within two blocks of 85 % of the budget
    printf("tight %d %llu\n", vram_tight(&c), anchor_size(&c, 2, 256 * MIB) / MIB);
    budget[0].usage = 1000 * MIB;
    c.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    printf("integrated %llu\n", anchor_size(&c, 2, 256 * MIB) / MIB);
    c.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;

    has_room_in_block = 1;
    top_up(&c, 0);
    printf("room anchor %d\n", H.anchor[0] ? H.anchor[0]->id : 0);
    has_room_in_block = 0;
    top_up(&c, 0);
    printf("new anchor %d size %llu\n", H.anchor[0]->id, H.anchor[0]->size / MIB);
    top_up(&c, 0);
    printf("next anchor %d\n", H.anchor[0]->id);
    budget[0].usage = 6500 * MIB;
    top_up(&c, 0);
    printf("full anchor %d allocs %d\n", H.anchor[0] ? H.anchor[0]->id : 0, allocs);

    // Integrated GPU: when device-local heap 0 is tight, drop spare host-visible anchor even though heap 2 has room
    c.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    budget[0].usage = 1000 * MIB;
    budget[2].usage = 2000 * MIB;
    has_room_in_block = 0;
    top_up(&c, 2);
    printf("uma_ok anchor %d allocs %d\n", H.anchor[2] ? H.anchor[2]->id : 0, allocs);
    budget[0].usage = 6500 * MIB;
    top_up(&c, 2);
    printf("uma_tight anchor %d allocs %d\n", H.anchor[2] ? H.anchor[2]->id : 0, allocs);
    // Device-local type 0 on iGPU follows its own heap budget even when tight check is evaluated
    budget[0].usage = 6000 * MIB;   // 6000 + 512 <= 8000*85/100 (6800): room() allows device-local
    budget[0].budget = 8000 * MIB;
    printf("uma_dl_room %d\n", room(&c, 0, 256 * MIB));
    budget[0].usage = 6500 * MIB;   // 6500 + 512 > 6800: own heap budget refuses it
    printf("uma_dl_full %d\n", room(&c, 0, 256 * MIB));
    // Low system RAM (< 2048 MiB available) on iGPU refuses both device-local and host-visible spare blocks
    budget[0].usage = 1000 * MIB;
    fake_used_mb = 14800.0f;   // 1584 MiB available
    printf("uma_ram_low %d %d\n", room(&c, 0, 256 * MIB), room(&c, 2, 256 * MIB));
    // Discrete GPU ignores system RAM headroom
    c.props.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    printf("dgpu_ram_low %d\n", room(&c, 0, 256 * MIB));
    return 0;
}
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    cut = srccut.between(SOURCE, "#define HR_SMALL_HEAP", "static struct {")
    cut += srccut.between(SOURCE, "static VkDeviceSize block_size(", "static void headroom_main(")
    exe = srccut.build(tmp_path_factory.mktemp("hr"), HARNESS, {"headroom.inc": cut})
    r = srccut.run(exe)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.splitlines()


def test_block_and_anchor_sizes(out: list[str]) -> None:
    assert out[0] == "block 256 32 256"
    assert out[1] == "anchor 128 16"  # #821: a sixteenth for host-visible memory on a discrete GPU
    assert out[2:5] == ["shadow 128", "tight 1 128", "integrated 128"]


def test_top_up_keeps_one_anchor_per_type(out: list[str]) -> None:
    assert out[5:7] == ["free 1", "room anchor 0"]
    assert out[7] == "new anchor 2 size 128"
    assert out[8:10] == ["free 2", "next anchor 3"]
    assert out[10:12] == ["free 3", "full anchor 0 allocs 3"]
    assert out[12] == "uma_ok anchor 4 allocs 4"
    assert out[13:15] == ["free 4", "uma_tight anchor 0 allocs 4"]
    assert out[15:17] == ["uma_dl_room 1", "uma_dl_full 0"]
    assert out[17:19] == ["uma_ram_low 0 0", "dgpu_ram_low 1"]
