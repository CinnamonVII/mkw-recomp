#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_pool_index.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_mem_internal.h"
#include "platform/platform.h"

// ---------------------------------------------------------------- GPU writes into shadow pools (vk_mem_shadow.c)
// The replay notes each GPU write into CPU-visible memory at record time (vk_mem_gpu_pending) and reports it at the
// fence (vk_gpu_written), which copies those bytes back into guest memory. Until then the shadow syncs skip them: a
// page the CPU and the GPU both write keeps the GPU's bytes. Merged by bytes instead where the range has a base
// (vk_mem_merge.c).
SRange *spend;
int nspend;
uint64_t spend_gen;
static uint64_t spend_bloom[4];
static int spend_bloom_dirty;
static int cspend;
static SRange *snew;                              // touch_lock: GPU writes noted while recording, not in spend yet
static int nsnew, csnew;
uint64_t s_part = 1;                              // syncs so far, +1: the part being recorded
uint64_t s_wb_bytes;
int32_t n_mbase;
int n_want;
volatile int32_t want_new;
int merge_mode = -1;                              // MKW_SHADOW_MERGE (default 1; "ab")
int read_traps;                                   // MKW_READ_TRAPS (default 1): GPU writes reach guest memory on access
int wb_defer;                                     // MKW_SHADOW_WB_DEFER (default 1; "ab"): vk_gpu_written below

// Fences whose write-back found shadow_lock taken (MKW_SHADOW_WB_DEFER): their ranges leave spend at the next taker
// that reads it. The completion thread waited there for a shadow sync's write-watch queries, ~25 waits of ~1 ms per s
// of race (aq-on2, 06/11/2026), so the fence was done that much later. Until a range leaves, syncs skip it: the same
// as when the fence waited for the sync to end.
typedef struct { uint64_t lo, hi, wb; } SDone;
static SDone *sdone;
static int nsdone, csdone;
static volatile int32_t sdone_n;                  // nsdone, read without the lock
static PlatMutex sdone_lock = PLAT_MUTEX_INIT;    // after shadow_lock

// The oldest pending write of [lo, hi): fences complete in order, so it is the one a write-back reports. -1: none.
static int spend_oldest(uint64_t lo, uint64_t hi) {   // shadow_lock held
    int k = -1;
    for (int i = 0; i < nspend; i++)
        if (spend[i].lo == lo && spend[i].hi == hi && (k < 0 || spend[i].fence < spend[k].fence)) k = i;
    return k;
}

static void spend_remove(uint64_t lo, uint64_t hi) {   // shadow_lock held
    int i = spend_oldest(lo, hi);
    if (i < 0) return;
    if (spend[i].mbase) n_mbase--;
    free(spend[i].base);
    if (spend[i].lazy) lazy_free(spend[i].lazy);
    else merge_base_free(spend[i].mbase, spend[i].hi - spend[i].lo);
    spend[i] = spend[--nspend];
    spend_gen++;
    spend_bloom_dirty = 1;
}

int spend_may_overlap(uint64_t lo, uint64_t hi) {
    if (!nspend || lo >= hi) return 0;
    if (spend_bloom_dirty) {
        memset(spend_bloom, 0, sizeof spend_bloom);
        for (int i = 0; i < nspend; i++) spend_bloom_add(spend_bloom, spend[i].lo, spend[i].hi);
        spend_bloom_dirty = 0;
    }
    return spend_bloom_any(spend_bloom, lo, hi);
}

// The recording threads note their writes under touch_lock only: under shadow_lock they waited for the early thread's
// copies.
void spend_take_locked(void) {
    if (nsnew > 0) spend_gen++;
    for (int i = 0; i < nsnew; i++) {
        if (nspend == cspend) vk_mem_grow((void **)&spend, &cspend, sizeof *spend);
        spend[nspend++] = snew[i];
        if (!spend_bloom_dirty) spend_bloom_add(spend_bloom, snew[i].lo, snew[i].hi);
        if (snew[i].merge) n_want++;
    }
    __atomic_store_n(&nsnew, 0, __ATOMIC_RELEASE);
}

void spend_take(void) {
    if (!__atomic_load_n(&nsnew, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&touch_lock);
    spend_take_locked();
    plat_mutex_unlock(&touch_lock);
}

void sdone_drain(void) {
    spend_take();   // a fence's ranges are in spend before they leave it
    if (!__atomic_load_n(&sdone_n, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&sdone_lock);
    for (int i = 0; i < nsdone; i++) spend_remove(sdone[i].lo, sdone[i].hi), s_wb_bytes += sdone[i].wb;
    nsdone = 0;
    __atomic_store_n(&sdone_n, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&sdone_lock);
}

void wback_reset(void) {
    plat_mutex_lock(&sdone_lock);
    plat_mutex_lock(&touch_lock);
    nsnew = 0;
    plat_mutex_unlock(&touch_lock);
    nspend = nsdone = 0;
    spend_gen++;
    memset(spend_bloom, 0, sizeof spend_bloom);
    spend_bloom_dirty = 0;
    __atomic_store_n(&sdone_n, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&sdone_lock);
    merge_base_slab_clear();
}

int vk_mem_gpu_may_write(uint64_t addr, uint64_t size) {
    if (!shadow_live) return 1;   // imported pools: nothing tells
    plat_mutex_lock(&shadow_lock);
    sdone_drain();
    int hit = 0;
    for (int i = 0; i < nspend && !hit; i++) hit = spend[i].lo < addr + size && spend[i].hi > addr;
    plat_mutex_unlock(&shadow_lock);
    return hit;
}

// MKW_WB_ORDER (default 1; "ab"): a write-back copies the GPU's bytes from the live shadow once its fence is reached,
// on the completion thread, and the GPU is by then running the next submission. One that writes the same bytes hands
// guest memory its half-done state: a dispatch clears counters another one adds to (34331 and 34334, the clouds), and
// guest memory gets the zeros (tdry1: ~9.5 write-backs a frame with the next writer of their pages queued, over a dozen
// pages; tnone1, the clouds gone for a frame). On the console the bytes are read where the GPU left them. Here a part
// writing a page whose earlier writer's write-back is still to come is handed to the queue once that write-back ran:
// the replay thread waits for it (vk_sync.c wb_wait; a GPU wait made RADV defer the queue's work, tdiff1).
// Per guest page, the newest submission writing it into a shadow: a directory of 4 KiB leaves of 512 pages (2 MiB of
// guest addresses each), each made on the first write into its range. The flat table was RT_ADDRESS_LIMIT / 4 KiB
// pages x 8 bytes = 1 GiB, which Linux maps lazily but Windows commits whole (plat_mem_alloc) as soon as one pool falls
// back to a shadow (an import the driver refuses, #438, #677; MKW_SHADOW=1): at the title with MKW_SHADOW=1 it was a
// fifth private 1 GiB reservation committed whole beside the driver's four, gone with the leaves (RTX 3080 Ti,
// 23/11/2026). Recording threads reach the first note together: the directory is made once under wb_init_lock and
// published before wb_order, and a leaf is installed once.
#define WB_LEAF 512u
static uint64_t **wb_dir;    // RT_ADDRESS_LIMIT / 2 MiB leaves, NULL until written; set before wb_order
static uint64_t wb_need;     // the newest earlier writer the part being recorded must wait for (atomic max)
static int wb_order = -1;    // MKW_WB_ORDER once wb_init ran
static PlatMutex wb_init_lock = PLAT_MUTEX_INIT;

static int wb_init(void) {
    plat_mutex_lock(&wb_init_lock);
    int o = __atomic_load_n(&wb_order, __ATOMIC_ACQUIRE);
    if (o < 0) {
        o = rt_knob("WB_ORDER", "1");
        uint64_t **d = o ? calloc(RT_ADDRESS_LIMIT / 0x1000 / WB_LEAF, sizeof *d) : NULL;
        int lost = o && !d;
        if (lost) o = 0;
        __atomic_store_n(&wb_dir, d, __ATOMIC_RELEASE);
        __atomic_store_n(&wb_order, o, __ATOMIC_RELEASE);
        rt_log("mem: a submission writing bytes of an earlier one waits for its write-back %s (MKW_WB_ORDER)",
               lost ? "off: no memory for its page table" : o == 2 ? "in the B blocks" : o ? "on" : "off");
    }
    plat_mutex_unlock(&wb_init_lock);
    return o;
}

static uint64_t *wb_leaf(uint64_t page) {
    uint64_t **slot = &wb_dir[page / WB_LEAF], *l = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (l) return l;
    uint64_t *n = calloc(WB_LEAF, sizeof *n);
    if (!n) return NULL;
    if (__atomic_compare_exchange_n(slot, &l, n, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return n;
    free(n);   // another thread installed one first: l holds it
    return l;
}

uint64_t vk_mem_wb_need_take(uint64_t fence) {
    uint64_t n = __atomic_exchange_n(&wb_need, 0, __ATOMIC_ACQ_REL);
    return n < fence ? n : 0;
}

static void wb_order_note(uint64_t addr, uint64_t size, uint64_t fence) {
    int o = __atomic_load_n(&wb_order, __ATOMIC_ACQUIRE);
    if (o < 0) o = wb_init();
    if (!o || !fence || addr + size > RT_ADDRESS_LIMIT) return;
    uint64_t need = 0;
    for (uint64_t p = addr >> 12; p <= (addr + size - 1) >> 12; p++) {
        uint64_t *leaf = wb_leaf(p);
        if (!leaf) {   // out of memory: this page waits for no earlier writer, as with MKW_WB_ORDER=0
            static volatile int32_t told;
            if (!plat_xchg32(&told, 1))
                rt_log("mem: MKW_WB_ORDER: out of memory for a page table; some pages go unordered");
            continue;
        }
        uint64_t old = __atomic_exchange_n(&leaf[p % WB_LEAF], fence, __ATOMIC_RELAXED);
        if (old && old < fence && old > need) need = old;
    }
    if (!need || !RT_KNOB_ON(wb_order)) return;
    for (uint64_t cur = __atomic_load_n(&wb_need, __ATOMIC_RELAXED); cur < need;)
        if (__atomic_compare_exchange_n(&wb_need, &cur, need, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) break;
}

void vk_mem_gpu_pending(uint64_t addr, uint64_t size) {
    mem_early_gpu_wrote(addr, size, vk_exec_recording_fence());   // MKW_EARLY_READ
    if (!shadow_live || !size) return;
    uint8_t *base = lost_base(addr, size);
    if (merge_mode < 0) {
        merge_mode = rt_knob("SHADOW_MERGE", "1");
        rt_log("mem: shadow merged by bytes %s (MKW_SHADOW_MERGE)", merge_mode == 2 ? "in the B blocks" : merge_mode ? "on" : "off");
    }
    PoolRec *r = NULL;
    if (RT_KNOB_ON(merge_mode)) {   // the record lives while its shadow does; shadow_forget drops it from spend
        plat_mutex_lock_shared(&pool_lock);
        const pidx_ent *e = pidx_find(&pool_index, addr, size);
        r = e ? e->buf : NULL;
        plat_mutex_unlock_shared(&pool_lock);
    }
    if (r && r->smap) wb_order_note(addr, size, vk_exec_recording_fence());
    plat_mutex_lock(&touch_lock);
    if (nsnew == csnew) vk_mem_grow((void **)&snew, &csnew, sizeof *snew);
    snew[nsnew] = (SRange){.lo = addr, .hi = addr + size, .fence = vk_exec_recording_fence(), .part = s_part, .pool = r,
                           .base = base, .merge = r && r->smap, .tnote = qpc()};
    __atomic_store_n(&nsnew, nsnew + 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&touch_lock);
    if (r && r->smap && early_mode > 0 && !__atomic_load_n(&want_new, __ATOMIC_RELAXED)) {
        __atomic_store_n(&want_new, 1, __ATOMIC_RELAXED);
        plat_mutex_lock(&touch_lock);
        plat_cond_signal(&touch_cv);
        plat_mutex_unlock(&touch_lock);
    }
}

void vk_gpu_written(uint64_t addr, uint64_t size) {
    if (shadow_live && size) {
        plat_mutex_lock_shared(&pool_lock);
        const pidx_ent *e = pidx_find(&pool_index, addr, size);
        PoolRec *r = e ? e->buf : NULL;
        // The copy runs without shadow_lock: the range stays in spend (GPU writes not copied back) until it is done, so
        // shadow syncs skip it meanwhile. Under the lock, a 17 MB write-back held the replay's address resolution
        // (shadow_touch) and this fence's waiters for its whole length (stacks of live35, 01/11/2026).
        // With read traps the pages take the bytes when the game touches them (memory.c), not all of them here.
        uint64_t wb = 0;   // trapped ranges count when filled (read traps below)
        if (r && r->smap && addr >= r->import_lo && addr + size <= r->import_hi) {
            shadow_inval(r, addr, addr + size);   // the GPU's bytes, read below or by a read trap later
            // The bases leave their entry here, before the copy changes guest memory. Without any, no lock: the
            // completion thread waited for syncs on it (MKW_SHADOW_WB_DEFER).
            uint8_t *base = NULL, *mbase = NULL;
            LazyBase *lazy = NULL;
            uint64_t wf = 0;   // the fence written back
            if (lost_on > 1 || __atomic_load_n(&n_mbase, __ATOMIC_ACQUIRE)) {
                plat_mutex_lock(&shadow_lock);
                spend_take();
                int i = spend_oldest(addr, addr + size);
                if (i >= 0) base = spend[i].base, mbase = spend[i].mbase, lazy = spend[i].lazy, wf = spend[i].fence,
                            spend[i].base = spend[i].mbase = NULL, spend[i].lazy = NULL;
                if (mbase) n_mbase--;
                plat_mutex_unlock(&shadow_lock);
            }
            if (base && mbase) free(base);   // merged: the write-back reverts nothing
            else if (base) lost_writeback(addr, size, r->smap + (addr - r->import_lo), base);
            int copied = 0;
            if (mbase) {   // merged: the GPU's bytes now, the CPU's stay
                mem_early_wb_check(addr, size, wf);   // MKW_EARLY_READ_DRY: a later writer running meanwhile
                wb = merge_back(addr, size, r->smap + (addr - r->import_lo), mbase, lazy);
                if (lazy) lazy_free(lazy);
                else merge_base_free(mbase, size);
                if (watch_hi) watch_event("write-back merged", addr, addr + size, 0, wb);
            } else if ((copied = !read_traps || !mem_trap(addr, size, r->smap + (addr - r->import_lo)))) {
                mem_thaw(addr, size);
                memcpy((void *)(uintptr_t)addr, r->smap + (addr - r->import_lo), size);
                wb = size;
                if (watch_hi) watch_event("write-back copied", addr, addr + size, 0, wb);
            } else if (watch_hi) watch_event("write-back trapped", addr, addr + size, 0, size);
        }
        if (r) vk_pool_diag_note(r->flags, 2, wb);
        int defer = RT_KNOB_ON(wb_defer);
        if (defer && !plat_mutex_trylock(&shadow_lock)) {
            plat_mutex_lock(&sdone_lock);
            if (nsdone == csdone) vk_mem_grow((void **)&sdone, &csdone, sizeof *sdone);
            sdone[nsdone++] = (SDone){addr, addr + size, wb};
            __atomic_store_n(&sdone_n, nsdone, __ATOMIC_RELEASE);
            plat_mutex_unlock(&sdone_lock);
        } else {
            if (!defer) plat_mutex_lock(&shadow_lock);
            sdone_drain();
            spend_remove(addr, addr + size);
            s_wb_bytes += wb;
            plat_mutex_unlock(&shadow_lock);
        }
        plat_mutex_unlock_shared(&pool_lock);
    }
    vk_gpu_written_stamp(addr, size);
}

typedef struct {
    uint64_t addr, size, wb, wf;
    PoolRec *r;
    uint8_t *base, *mbase;
    LazyBase *lazy;
    int valid;
} WbItem;

static inline uint32_t wb_hash(uint64_t lo, uint64_t hi, uint32_t mask) {
    return (uint32_t)(((lo ^ hi * 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull) >> 32) & mask;
}

static void wb_item_run(void *ctx, int i) {
    WbItem *it = (WbItem *)ctx + i;
    PoolRec *r = it->r;
    uint64_t addr = it->addr, size = it->size, wb = 0;
    if (it->valid) {
        if (it->base && it->mbase) free(it->base);   // merged: the write-back reverts nothing
        else if (it->base) lost_writeback(addr, size, r->smap + (addr - r->import_lo), it->base);
        int copied = 0;
        if (it->mbase) {   // merged: the GPU's bytes now, the CPU's stay
            mem_early_wb_check(addr, size, it->wf);   // MKW_EARLY_READ_DRY: a later writer running meanwhile
            wb = merge_back(addr, size, r->smap + (addr - r->import_lo), it->mbase, it->lazy);
            if (it->lazy) lazy_free(it->lazy);
            else merge_base_free(it->mbase, size);
            if (watch_hi) watch_event("write-back merged", addr, addr + size, 0, wb);
        } else if ((copied = !read_traps || !mem_trap(addr, size, r->smap + (addr - r->import_lo)))) {
            mem_thaw(addr, size);
            memcpy((void *)(uintptr_t)addr, r->smap + (addr - r->import_lo), size);
            wb = size;
            if (watch_hi) watch_event("write-back copied", addr, addr + size, 0, wb);
        } else if (watch_hi) watch_event("write-back trapped", addr, addr + size, 0, size);
    }
    it->wb = wb;
    if (r) vk_pool_diag_note(r->flags, 2, wb);
}

static int wb_match_spend(const WbItem *items, int n, const int *htab, uint32_t hmask, int *best_j) {
    for (int i = 0; i < n; i++) best_j[i] = -1;
    for (int j = 0; j < nspend; j++) {
        uint64_t lo = spend[j].lo, hi = spend[j].hi;
        for (uint32_t k = wb_hash(lo, hi, hmask); htab[k] >= 0; k = (k + 1) & hmask) {
            int i = htab[k];
            if (items[i].addr == lo && items[i].addr + items[i].size == hi) {
                if (best_j[i] < 0 || spend[j].fence < spend[best_j[i]].fence) best_j[i] = j;
                break;
            }
        }
    }
    int found = 0;
    for (int i = 0; i < n; i++) if (best_j[i] >= 0) found++;
    return found;
}

static int cmp_int_desc(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x < y) - (x > y);
}

void vk_gpu_written_batch(const VkGpuRange *ranges, int n) {
    if (n <= 0) return;
    if (n == 1) { vk_gpu_written(ranges[0].addr, ranges[0].size); return; }
    if (!shadow_live) { vk_gpu_written_stamp_batch(ranges, n); return; }

    WbItem item_buf[256];
    int htab_buf[512], best_buf[256];
    uint32_t hcap = 16;
    while (hcap < (uint32_t)(2 * n)) hcap *= 2;
    uint32_t hmask = hcap - 1;
    WbItem *items = n <= 256 ? item_buf : malloc((size_t)n * sizeof *items);
    int *htab = hcap <= 512 ? htab_buf : malloc((size_t)hcap * sizeof *htab);
    int *best_j = n <= 256 ? best_buf : malloc((size_t)n * sizeof *best_j);
    if (!items || !htab || !best_j) {
        if (items != item_buf) free(items);
        if (htab != htab_buf) free(htab);
        if (best_j != best_buf) free(best_j);
        for (int i = 0; i < n; i++) vk_gpu_written(ranges[i].addr, ranges[i].size);
        return;
    }

    // Deduplicate check: duplicate (addr, size) pairs fall back to sequential calls for exact spend ordering.
    memset(htab, 0xff, (size_t)hcap * sizeof *htab);
    int valid_n = 0, dup = 0;
    for (int i = 0; i < n; i++) {
        uint64_t addr = ranges[i].addr, size = ranges[i].size;
        if (!size) continue;
        uint32_t k = wb_hash(addr, addr + size, hmask);
        while (htab[k] >= 0) {
            int p = htab[k];
            if (items[p].addr == addr && items[p].size == size) { dup = 1; break; }
            k = (k + 1) & hmask;
        }
        if (dup) break;
        items[valid_n] = (WbItem){.addr = addr, .size = size};
        htab[k] = valid_n++;
    }
    if (dup) {
        if (items != item_buf) free(items);
        if (htab != htab_buf) free(htab);
        if (best_j != best_buf) free(best_j);
        for (int i = 0; i < n; i++) vk_gpu_written(ranges[i].addr, ranges[i].size);
        return;
    }

    if (valid_n) {
        // Phase 1: ONE shared pool_lock + ONE exclusive shadow_lock to resolve pools and pop merge/lost bases.
        plat_mutex_lock_shared(&pool_lock);
        uint64_t wbytes = 0;
        int any_valid = 0;
        for (int i = 0; i < valid_n; i++) {
            uint64_t addr = items[i].addr, size = items[i].size;
            const pidx_ent *e = pidx_find(&pool_index, addr, size);
            PoolRec *r = e ? e->buf : NULL;
            items[i].r = r;
            if (r && r->smap && addr >= r->import_lo && addr + size <= r->import_hi) {
                items[i].valid = 1;
                any_valid = 1;
                wbytes += size;
                shadow_inval(r, addr, addr + size);
            }
        }
        if (any_valid && (lost_on > 1 || __atomic_load_n(&n_mbase, __ATOMIC_ACQUIRE))) {
            plat_mutex_lock(&shadow_lock);
            spend_take();
            if (wb_match_spend(items, valid_n, htab, hmask, best_j)) {
                for (int i = 0; i < valid_n; i++) {
                    int j = best_j[i];
                    if (j < 0 || !items[i].valid) continue;
                    items[i].base = spend[j].base;
                    items[i].mbase = spend[j].mbase;
                    items[i].lazy = spend[j].lazy;
                    items[i].wf = spend[j].fence;
                    spend[j].base = spend[j].mbase = NULL;
                    spend[j].lazy = NULL;
                    if (items[i].mbase) n_mbase--;
                }
            }
            plat_mutex_unlock(&shadow_lock);
        }

        // Phase 2: Run write-backs / merges with NO shadow_lock, in parallel when large enough.
        if (valid_n >= 2 && wbytes >= (128u << 10)) vk_wb_par(valid_n, wb_item_run, items);
        else
            for (int i = 0; i < valid_n; i++) wb_item_run(items, i);

        // Phase 3: ONE shadow_lock trylock (or ONE sdone_lock batch) to retire all pending entries.
        int defer = RT_KNOB_ON(wb_defer);
        if (defer && !plat_mutex_trylock(&shadow_lock)) {
            plat_mutex_lock(&sdone_lock);
            for (int i = 0; i < valid_n; i++) {
                if (nsdone == csdone) vk_mem_grow((void **)&sdone, &csdone, sizeof *sdone);
                sdone[nsdone++] = (SDone){items[i].addr, items[i].addr + items[i].size, items[i].wb};
            }
            __atomic_store_n(&sdone_n, nsdone, __ATOMIC_RELEASE);
            plat_mutex_unlock(&sdone_lock);
        } else {
            if (!defer) plat_mutex_lock(&shadow_lock);
            sdone_drain();
            int removed = 0;
            if (wb_match_spend(items, valid_n, htab, hmask, best_j)) {
                int ridx_buf[256];
                int *ridx = valid_n <= 256 ? ridx_buf : malloc((size_t)valid_n * sizeof *ridx);
                if (ridx) {
                    int nr = 0;
                    for (int i = 0; i < valid_n; i++)
                        if (best_j[i] >= 0) ridx[nr++] = best_j[i];
                    if (nr > 1) qsort(ridx, (size_t)nr, sizeof *ridx, cmp_int_desc);
                    for (int k = 0; k < nr; k++) {
                        int j = ridx[k];
                        if (spend[j].mbase) n_mbase--;
                        free(spend[j].base);
                        if (spend[j].lazy) lazy_free(spend[j].lazy);
                        else merge_base_free(spend[j].mbase, spend[j].hi - spend[j].lo);
                        spend[j] = spend[--nspend];
                    }
                    if (nr) { spend_gen++; spend_bloom_dirty = 1; }
                    if (ridx != ridx_buf) free(ridx);
                    removed = 1;
                }
            }
            if (!removed)
                for (int i = 0; i < valid_n; i++) spend_remove(items[i].addr, items[i].addr + items[i].size);
            for (int i = 0; i < valid_n; i++) s_wb_bytes += items[i].wb;
            plat_mutex_unlock(&shadow_lock);
        }
        plat_mutex_unlock_shared(&pool_lock);
    }

    // Phase 4: ONE batched page-generation stamp update.
    vk_gpu_written_stamp_batch(ranges, n);

    if (items != item_buf) free(items);
    if (htab != htab_buf) free(htab);
    if (best_j != best_buf) free(best_j);
}
