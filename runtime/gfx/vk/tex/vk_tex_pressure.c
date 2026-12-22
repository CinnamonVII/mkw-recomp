#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "vk_tex_internal.h"
#include "platform/platform.h"

// ---------------------------------------------------------------- eviction under VRAM pressure (discrete GPUs)
// evict_idle and vk_texture_trim free textures only when an allocation fails. On Windows one rarely does: past the
// budget WDDM moves memory out of the GPU instead, and the game slows down. Issue #747 (RTX 3060 Ti 8 GB, 70 800
// frames of Grand Prix): VMA's blocks grew 4 456 -> 6 760 MiB (never given back) while the budget the system gave fell
// from 7 256 to ~6 650 MiB (other programs), and the mean frame rate fell 60 -> 35-42 fps once the driver's usage
// reached ~7 090 MiB; most of the growth was decoded ASTC textures (491 -> 1 798 MiB), mirrors of CPU-written
// storage that come back from it on demand. Same report in #481 #478 #723 #757 #783 #730.
// Here, every PRESSURE_EVERY submits: with VMA's device-local blocks past PRESSURE_HIGH % of the live budget, the
// recreatable textures (evict_idle's rule) idle the longest go, oldest use first, until VMA's allocations are back at
// PRESSURE_LOW %. New images then fill the holes instead of making blocks, and a block left empty is given back.
// Blocks past the line with allocations already under it are fragmentation, which freeing more does not fix.
// The other way past the budget: at MKW_GPU_MEM_LIMIT's cap on heap 0, AUTO_PREFER_DEVICE puts new images in the host
// heap, and NVIDIA's driver keeps them in VRAM all the same. On 4 GB cards (#56, #126) the driver's heap 0 usage passed
// VMA's heap 0 blocks by what VMA held in heap 1 (957/960, 1 497/1 474, 2 198/2 190 MiB) up to 5.2 GB, and the game
// fell to a few fps after minutes. With the driver's usage over the budget, the idle textures outside device-local
// memory go first, all of them: a heap 1 block left empty is given back, and the driver's count with it.
// The idle line is long on purpose: dropping the released textures at the budget (windows win5, 06/11/2026) took
// GPU frames from 17-19 to 47-50 ms on a GTX 1050 Ti, as the game asked for them again within frames and each one
// was made and uploaded anew. MKW_TEX_PRESSURE=<submits> sets that line (default 1800, ~10 s at ~3 submits a frame),
// 0 turns it off, "ab" switches it with the A/B blocks.
// On by default on discrete GPUs of more than 4 and up to 8 GiB, and on integrated GPUs with a device-local heap over
// 2 GiB and a memory cap of 8 GiB or less (tight_budget): on discrete 8 GB cards it costs nothing measured and makes a
// little room (it frees few bytes and empties no block, as the free space in VMA's blocks is scattered: #481, an RTX
// 5070 Laptop 8 GB with it on: 4 passes and 167 MiB in ~40 min, 6208 MiB of blocks for 5028 MiB of allocations, and
// the game still slowed down; #1162, an RTX 5050 8 GB: 6 passes, 345 MiB, no new blocks). On a capped 14-16 GiB
// integrated GPU (Z1 Extreme, 4437 MiB heap 1 limit), idle textures otherwise grew past the cap (1120 MiB idle, GTT
// 5620 MiB) and forced ~4 GiB of the working set into swap. Tiny Windows APU carve-outs (<= 2 GiB) and large APUs
// (cap > 8 GiB) stay off. What empties blocks is MKW_TEX_RACE_PURGE below. On a GTX 1050 Ti (windows prsC,
// 23/11/2026, 25 min of races) the textures outside VRAM were never idle enough to go (all 7.9 GB it evicted were in
// VRAM; they came and went with the game, 31-476 MiB), and the frame rate held at 23-26 fps from start to end with or
// without it.
#define PRESSURE_EVERY 8
#define PRESSURE_HIGH 90
#define PRESSURE_LOW 80
#define PRESSURE_LOW_IGPU 84   // Steam Deck/Z1E live working set sits ~84% of 4.5 GiB; targeting 80% caused 256+ thrash passes
#define PRESSURE_MIN_NEED (64ull << 20)   // floor for proportional hysteresis (budget / 25)
#define PRESSURE_RETRY 1800   // submits before scanning again after a pass that could not reach PRESSURE_LOW
#define PRESSURE_SETTLE 600   // cooldown after a pass that did: avoids thrashing when fragmented blocks stay > 90%
#define PRESSURE_MORE 16      // submits before continuing after a capped eviction pass (~4 frames)
#define PRESSURE_CAPPED_BURST 4   // consecutive capped passes (~128 MiB) before backing off to PRESSURE_SETTLE
#define PRESSURE_PASS_MAX_TEX 48              // max textures destroyed per single replay pass (no 600-tex stall waves)
#define PRESSURE_PASS_MAX_BYTES (32ull << 20) // max MiB destroyed per single replay pass
#define PRESSURE_LARGE_BYTES (32ull << 20)   // huge textures (e.g. 72-147 MiB arrays) whose re-upload causes 150-300 ms hitches
#define PRESSURE_LARGE_MULT 4u               // huge textures stay unless idle 4x longer than normal and smaller ones aren't enough

// The default of MKW_TEX_PRESSURE and MKW_TEX_RACE_PURGE: a discrete GPU whose largest device-local heap is more than
// 4 and up to 8 GiB (#747, #481: RTX 3060 Ti, 5060, 5070 Laptop 8 GB), or for MKW_TEX_PRESSURE an integrated GPU whose
// largest device-local heap is over 2 GiB with a memory cap of 8 GiB or less (capped 14-16 GiB APUs where idle
// textures push GTT and RAM into swap; tiny Windows APU carve-outs <= 2 GiB and 32 GB APUs with cap > 8 GiB stay off).
// 12 GB discrete cards hold a long session without them (#481, RTX 4070 SUPER: 59.9 fps over 1.5 h), and on 4 GB the
// purge was followed by 5-10 s at 0.67-0.87x (#481, GTX 1650 SUPER, 0.1.22).
#define TIGHT_NOTE " (default: GPU with 4-8 GiB budget)"
static uint64_t largest_device_local(const VkCtx *c) {
    uint64_t largest = 0;
    for (uint32_t h = 0; h < c->mem_props.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; h++)
        if ((c->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            c->mem_props.memoryHeaps[h].size > largest)
            largest = c->mem_props.memoryHeaps[h].size;
    return largest;
}

// Discrete 4-8 GiB GPUs (256 MiB-block tex_pool) and tight 4-8 GiB integrated GPUs (on-demand 128 MiB tex_pool)
// enable MKW_TEX_RACE_PURGE by default; tight iGPUs gate it on blocks > RP_IGPU_BLOCKS_PCT % of the budget so light
// races skip purging while heavy ones free dead course blocks between races before spilling into type 2.
static int tight_discrete(const VkCtx *c) {
    if (!c || c->props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 0;
    uint64_t largest = largest_device_local(c);
    return largest > (4ull << 30) && largest <= (8ull << 30);
}

static int tight_budget(const VkCtx *c) {
    if (!c) return 0;
    if (tight_discrete(c)) return 1;
    if (c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        uint64_t largest = largest_device_local(c);
        uint64_t cap_mib = c->mem_cap_mib ? c->mem_cap_mib : (largest >> 20);
        return largest > (2ull << 30) && cap_mib > 0 && cap_mib <= 8192;
    }
    return 0;
}

static uint32_t idle_line(const VkCtx *c, int *mode) {
    static int m = -1;
    static uint32_t line;
    if (m < 0) {
        const char *e = cfg_get("MKW_TEX_PRESSURE");
        int def = tight_budget(c);
        m = rt_knob("TEX_PRESSURE", def ? "1" : "0");
        long v = e && *e && m == 1 ? strtol(e, NULL, 10) : 0;
        uint32_t def_line = c && c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3600u : 1800u;
        line = v > 1 ? (uint32_t)v : def_line;
        rt_log("vk: VRAM pressure eviction %s%s (MKW_TEX_PRESSURE: idle %u submits, past %d%% of the budget down to %d%%)",
               !m ? "off" : m == 2 ? "in the B blocks" : "on", e && *e ? "" : def ? TIGHT_NOTE : " (default)", line,
               PRESSURE_HIGH, PRESSURE_LOW);
    }
    *mode = m;
    return line;
}

static uint32_t age_of(const Tex *e) { return submit_epoch - e->seen; }

typedef struct { Tex *e; uint64_t size; uint32_t age; uint8_t away, large; } Cand;

static int cand_cmp(const void *a, const void *b) {
    const Cand *x = a, *y = b;
    if (x->away != y->away) return y->away - x->away;
    if (x->large != y->large) return x->large - y->large;
    return (x->age < y->age) - (x->age > y->age);
}

typedef struct { uint64_t blocks, allocs, budget, usage; } Heaps;

static Heaps device_local(VkCtx *c) {
    VmaBudget vb[VK_MAX_MEMORY_HEAPS];
    vmaGetHeapBudgets(c->vma, vb);   // the live budget (VK_EXT_memory_budget), under MKW_GPU_MEM_LIMIT's heap cap
    Heaps s = {0};
    for (uint32_t h = 0; h < c->mem_props.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; h++)
        if (c->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            s.blocks += vb[h].statistics.blockBytes, s.allocs += vb[h].statistics.allocationBytes,
                s.budget += vb[h].budget, s.usage += vb[h].usage;   // usage: the driver's count, all of the process
    return s;
}

static int outside_vram(VkCtx *c, uint32_t type) {
    return type < c->mem_props.memoryTypeCount &&
           !(c->mem_props.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

// ---------------------------------------------------------------------------------------- MKW_TEX_RACE_PURGE
// Out of a race, the textures go so the texture pool's blocks can empty and go back to the driver. The pressure pass
// above frees what is idle, but between races the title and menu textures are looked up every frame and sit in most
// of the pool's 256 MiB blocks: VMA gives back only an empty block, so its blocks never shrink. On an 8 GB RTX 5060
// (1440p, Windows; a contributor's logs, 26/11/2026) a trim of the idle ones freed 870 MiB of allocations and no block:
// the driver still counted 6 791 MiB against a 6 480 MiB live budget, Windows moved memory out of the GPU, and the
// menus ran at 28 fps after a 3-player session. The same passes driven by hand through the ctl pipe (every
// recreatable texture once after each race, the ones on screen coming back on their next lookup into the first blocks,
// then the idle ones every RP_EVERY_MS) kept that player's frame rate up race after race; an MKW_AB measurement of
// this switch is still to be made.
// RP_FIRST_MS after the race ends (the standings still show the course: the purge waits for the menus' textures to be
// what is on screen), the first pass takes every recreatable texture not looked up in this submission and every
// recreatable released entry; the headroom thread lets go of its spare blocks. Then every RP_EVERY_MS while out of the race, the
// ones idle for RP_IDLE submits. On by default where tight_budget holds, off elsewhere; 0 off, 1 on, ab for MKW_AB.
// The cost is one frame of freed images and the uploads of the textures still in use over the next frames, out of a
// race only (the mass release that once cost 333-422 ms a frame on a GTX 1050 Ti happened in races, see
// vk_tex_evict.c): on an RTX 5060 Laptop 8 GB (#481, 0.1.21, a Shell Cup) the 5 s after each purge ran at 0.93-0.96x
// on the standings, and the blocks went down 500-1 500 MiB, so race 4 held 55.7-59.3 fps instead of 51.1-55.1.
#define RP_FIRST_MS 6000
#define RP_EVERY_MS 20000
#define RP_IDLE 64
#define RP_IGPU_BLOCKS_PCT 75

static int drop_textures(VkCtx *c, uint32_t min_age, uint64_t *bytes) {
    int out = 0;
    // Only recreatable released entries go: GPU-written ones hold renders the game may reuse at the same address
    // (#996 precaution).
    if (min_age <= 1) {
        for (Tex *e = rel_head, *next; e; e = next) {
            next = e->rel_next;
            if (!tex_recreatable(e)) continue;
            VmaAllocationInfo vi = {0};
            if (e->alloc) vmaGetAllocationInfo(c->vma, e->alloc, &vi);
            *bytes += vi.size, out++;
            destroy_idle(e);
        }
    }
    Tex **cand = malloc(sizeof *cand * (size_t)(by_key.n + 1));
    if (!cand) return out;
    int n = 0;
    for (uint32_t i = 0; i < by_key.cap; i++) {   // collected first: destroy_idle changes the table
        Tex *e = by_key.vals[i];
        if (e && e->alloc && e->pub.mirrored && !e->pub.gpu_owned && !e->gpu_dirty && !e->released &&
            age_of(e) >= min_age)
            cand[n++] = e;
    }
    for (int i = 0; i < n; i++) {
        VmaAllocationInfo vi = {0};
        vmaGetAllocationInfo(c->vma, cand[i]->alloc, &vi);
        *bytes += vi.size, out++;
        destroy_idle(cand[i]);
    }
    free(cand);
    return out;
}

static void tex_race_purge(VkCtx *c) {
    static int mode = -1, was_race, first;
    static uint64_t due_ms, passes, n_all, bytes_all;
    if (mode < 0) {
        const char *e = cfg_get("MKW_TEX_RACE_PURGE");
        int def = tight_budget(c);
        mode = rt_knob("TEX_RACE_PURGE", def ? "1" : "0");
        if (mode) rt_log("vk: texture purge out of races %s%s (MKW_TEX_RACE_PURGE: all %d ms after a race, the idle ones "
                         "every %d ms after)", mode == 2 ? "in the B blocks" : "on",
                         e && *e ? "" : TIGHT_NOTE, RP_FIRST_MS, RP_EVERY_MS);
    }
    if (!mode) return;
    uint64_t now = plat_now_ms();
    if (race_scene_on()) {
        was_race = 1, due_ms = 0;
        return;
    }
    if (was_race) was_race = 0, first = 1, due_ms = now + RP_FIRST_MS;
    if (!due_ms || now < due_ms) return;
    due_ms = now + RP_EVERY_MS;
    if (!RT_KNOB_ON(mode)) return;
    Heaps before = device_local(c);
    if (!tight_discrete(c) && before.budget && before.blocks <= before.budget / 100 * RP_IGPU_BLOCKS_PCT) {
        first = 0;
        return;
    }
    uint64_t bytes = 0;
    int all = first, out = drop_textures(c, all ? 1 : RP_IDLE, &bytes);
    first = 0;
    if (all) vk_headroom_drop();
    if (!out) return;
    passes++, n_all += (uint64_t)out, bytes_all += bytes;
    rt_log("vk: texture purge %llu (%s): %d textures (%llu MiB) out; before it blocks %llu, allocations %llu, driver "
           "usage %llu of %llu MiB budget; %llu textures, %llu MiB in all",
           (unsigned long long)passes, all ? "all" : "idle", out, (unsigned long long)(bytes >> 20),
           (unsigned long long)(before.blocks >> 20), (unsigned long long)(before.allocs >> 20),
           (unsigned long long)(before.usage >> 20), (unsigned long long)(before.budget >> 20),
           (unsigned long long)n_all, (unsigned long long)(bytes_all >> 20));
}

static int pressure_packed(Heaps s, uint64_t low) {
    uint64_t hyst = s.budget / 25;
    if (hyst < PRESSURE_MIN_NEED) hyst = PRESSURE_MIN_NEED;
    return s.blocks > s.budget / 100 * PRESSURE_HIGH && s.allocs > low + hyst;
}

// The texture lock held (vk_texture_new_submit), on the replay thread: a check of VMA's counters every
// PRESSURE_EVERY submits; the walk over the textures only past the line.
void tex_pressure(void) {
    static uint32_t next_at;
    static int capped_streak;
    static uint64_t passes, n_out, bytes_out;
    int mode;
    VkCtx *c = vk_ctx();
    if (!c || !c->vma) return;
    tex_race_purge(c);
    uint32_t line = idle_line(c, &mode);
    if (!RT_KNOB_ON(mode) || submit_epoch % PRESSURE_EVERY || (int32_t)(submit_epoch - next_at) < 0) return;
    Heaps s = device_local(c);
    int discrete = c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    uint64_t low = s.budget / 100 * (discrete ? PRESSURE_LOW : PRESSURE_LOW_IGPU);
    // On integrated GPUs the driver's heap usage includes OS/desktop overhead (~305 MiB above VMA's blocks), so
    // usage > budget is permanently true; only trigger a scan without packed pressure when blocks > budget there,
    // while still prioritizing any host-spilled (away) texture first once a scan runs.
    int packed = pressure_packed(s, low), spilled = s.usage > s.budget;
    if (!s.budget || (!packed && (discrete ? !spilled : s.blocks <= s.budget))) return;
    // Drain idle recreatable released textures first so the ~300-400 MiB dead backlog goes before live textures
    // (and before VMA shatters into small blocks near the heap limit). Keep entries idle <= line/4 so recently
    // released transient textures stay reusable without thrashing.
    uint32_t rel_idle = line / 4;
    uint64_t need = packed ? s.allocs - low : 0, freed = 0, host = 0;
    int out = 0, capped = 0;
    for (Tex *e = rel_head, *next; e && (spilled || freed < need); e = next) {
        next = e->rel_next;
        if (!e->alloc || !tex_recreatable(e) || age_of(e) <= rel_idle) continue;
        VmaAllocationInfo vi = {0};
        vmaGetAllocationInfo(c->vma, e->alloc, &vi);
        int away = outside_vram(c, vi.memoryType);
        if (away ? !spilled : freed >= need) continue;
        if (out >= PRESSURE_PASS_MAX_TEX || (out > 0 && freed + host >= PRESSURE_PASS_MAX_BYTES)) {
            capped = 1;
            break;
        }
        if (away) host += vi.size;
        else freed += vi.size;
        destroy_idle(e), out++;
    }
    int n = 0;
    if (!capped && (spilled || freed < need)) {
        Cand *cand = malloc(sizeof *cand * (size_t)(by_key.n + 1));
        if (cand) {
            for (uint32_t i = 0; i < by_key.cap; i++) {
                Tex *e = by_key.vals[i];
                if (!e || !e->alloc || !e->pub.mirrored || e->pub.gpu_owned || e->gpu_dirty || e->released) continue;
                uint32_t age = age_of(e);
                if (age <= line) continue;
                VmaAllocationInfo vi = {0};
                vmaGetAllocationInfo(c->vma, e->alloc, &vi);
                uint8_t away = (uint8_t)outside_vram(c, vi.memoryType);
                uint8_t large = !away && vi.size >= PRESSURE_LARGE_BYTES;
                if (large && (uint64_t)age <= (uint64_t)line * PRESSURE_LARGE_MULT) continue;
                cand[n++] = (Cand){e, vi.size, age, away, large};
            }
            qsort(cand, (size_t)n, sizeof *cand, cand_cmp);
            for (int i = 0; i < n && (spilled || freed < need); i++) {   // past the budget: every idle one outside VRAM too
                if (cand[i].away ? !spilled : freed >= need) continue;
                if (out >= PRESSURE_PASS_MAX_TEX || (out > 0 && freed + host >= PRESSURE_PASS_MAX_BYTES)) {
                    capped = 1;
                    break;
                }
                if (cand[i].away) host += cand[i].size;
                else freed += cand[i].size;
                destroy_idle(cand[i].e), out++;
            }
            free(cand);
        }
    }
    uint32_t delay;
    if (capped) {
        if (++capped_streak >= PRESSURE_CAPPED_BURST) {
            capped_streak = 0;
            delay = PRESSURE_SETTLE;
        } else {
            delay = PRESSURE_MORE;
        }
    } else {
        capped_streak = 0;
        delay = freed < need || (spilled && !host) ? PRESSURE_RETRY : PRESSURE_SETTLE;
    }
    next_at = submit_epoch + delay;
    if (!out) return;   // the driver's usage over the budget with nothing outside VRAM: its own memory, not ours
    passes++, n_out += (uint64_t)out, bytes_out += freed + host;
    if (passes <= 8 || !(passes & (passes - 1)))
        rt_log("vk: VRAM pressure: blocks %llu of %llu MiB budget, allocations %llu MiB, driver usage %llu MiB: %d idle "
               "textures out (%llu MiB in VRAM, %llu MiB outside it; %d were idle enough); %llu passes, %llu textures, "
               "%llu MiB in all",
               (unsigned long long)(s.blocks >> 20), (unsigned long long)(s.budget >> 20),
               (unsigned long long)(s.allocs >> 20), (unsigned long long)(s.usage >> 20), out,
               (unsigned long long)(freed >> 20), (unsigned long long)(host >> 20), n, (unsigned long long)passes,
               (unsigned long long)n_out, (unsigned long long)(bytes_out >> 20));
}
