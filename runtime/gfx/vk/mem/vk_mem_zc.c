// Zero-copy pools (MKW_UDMABUF, Linux): the pages of a CPU-visible pool are the GPU buffer's memory, as on the console.
// The pool's guest pages are swapped at its first GPU use for pages of an arena, a memfd the driver imported through
// udmabuf (platform/linux_share.c), and its buffer is bound to the arena's memory there. No shadow copy of the pool
// (which doubles it in RAM, is synced before each submit and written back at each fence), and no userptr import, which
// amdgpu invalidates at every change of page protection (vk_mem_shadow.c) and refuses over an inaccessible page.
// What the rest of the layer sees is an imported pool without a shadow: smap is NULL, and mem too, since the memory is
// the arena's and nothing has to wait for the GPU when the pool goes.
// The guest range keeps the arena's pages after its pool is finalized: the next pool made there finds them and binds to
// them without a copy. A page of an arena is free again when no pool record holds it and the guest range it stood for
// was given back or got other pages.
// Pages the spill takes (vk_mem_spill.c, only where no pool record holds them) leave the arena the same way.
// Pools this does not take (too large, sharing pages with another live pool, a file read in flight over them, a kernel
// without udmabuf, a driver that refuses it) get a shadow copy as before.
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_pool_index.h"
#include "vk.h"
#include "vk_mem_internal.h"
#include "platform/platform.h"

#define PG 0x1000ull
#define ARENA_BYTES (64ull << 20)
#define ZC_MAX (256ull << 20)   // a larger pool keeps a shadow: its arena would be pinned whole
#define ARENAS 128

typedef struct {
    PlatShared s;
    VkDeviceMemory mem;
    uint64_t *guest;     // per page: the guest page it was last put at, 0 never
    uint16_t *refs;      // per page: the pool records bound to it
    uint32_t npages, next, pinned_pages;   // next: where the last allocation ended; pinned_pages: pages with refs > 0
} Arena;

static PlatMutex z_lock = PLAT_MUTEX_INIT;   // after pool_lock; a leaf besides gen_lock's stamp
static PlatMutex warm_lock = PLAT_MUTEX_INIT; // leaf lock guarding spare arena pre-warmer state (after z_lock)
static PlatEvent warm_ev;
static PlatThread *warm_thread;
static int warm_started, warm_stop, spare_ready;
static Arena spare;
static Arena arenas[ARENAS];
static int narenas;
static int dead;                        // an arena could not be made: no further tries (atomic)
static int zc_state = -1;               // -1 unresolved, 0 off, 1 on (atomic)
static int64_t live_n, live_bytes, swapped_n, reused_n, refused_n;
static PFN_vkGetMemoryFdPropertiesKHR p_fd_props;

static int free_page(const Arena *a, uint32_t i) {
    if (a->refs[i]) return 0;
    return !a->guest[i] || plat_mem_shared_at(a->guest[i]) != a->s.map + i * PG;
}

static VkBuffer zc_buffer(VkCtx *c, uint64_t n) {
    VkExternalMemoryBufferCreateInfo eb = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                                           .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &eb, .size = n, .usage = pool_usage(c),
                             .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer b = VK_NULL_HANDLE;
    return vkCreateBuffer(c->device, &bi, NULL, &b) == VK_SUCCESS ? b : VK_NULL_HANDLE;
}

// Builds a complete arena with NO locks held (plat_shared_open + vkAllocateMemory can stall 10-300 ms).
static int arena_build(VkCtx *c, uint64_t size, Arena *out, const char **why_out, int *type_out) {
    const char *why = "too many arenas";
    *out = (Arena){0};
    VkBuffer probe = VK_NULL_HANDLE;
    if (!plat_shared_open(size, &out->s, &why)) goto fail;
    out->npages = (uint32_t)(size / PG);
    out->guest = calloc(out->npages, sizeof *out->guest);
    out->refs = calloc(out->npages, sizeof *out->refs);
    if (!out->guest || !out->refs) rt_fatal("vk: out of memory for a shared arena");
    PFN_vkGetMemoryFdPropertiesKHR fd_props = __atomic_load_n(&p_fd_props, __ATOMIC_ACQUIRE);
    if (!fd_props) {
        fd_props = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(c->device, "vkGetMemoryFdPropertiesKHR");
        __atomic_store_n(&p_fd_props, fd_props, __ATOMIC_RELEASE);
    }
    VkMemoryFdPropertiesKHR fp = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
    VkMemoryRequirements req;
    why = "the driver does not know the dma-buf";
    if (!fd_props || fd_props(c->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, out->s.dmabuf, &fp) != VK_SUCCESS)
        goto fail;
    why = "no buffer over it";
    if (!(probe = zc_buffer(c, size))) goto fail;
    vkGetBufferMemoryRequirements(c->device, probe, &req);
    vkDestroyBuffer(c->device, probe, NULL);
    probe = VK_NULL_HANDLE;
    // Cached on the CPU (the game reads what the GPU writes) and in the GPU's caches: RADV also offers its
    // device-coherent type, uncached on the GPU.
    int type = -1;
    uint32_t bits = fp.memoryTypeBits & req.memoryTypeBits;
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount && type < 0; i++) {
        VkMemoryPropertyFlags f = c->mem_props.memoryTypes[i].propertyFlags;
        if ((bits >> i & 1) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) && (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
            !(f & (VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD)))
            type = (int)i;
    }
    why = "no cached coherent memory type for it";
    if (type < 0 || req.alignment > PG || req.size > size) goto fail;
    VkImportMemoryFdInfoKHR im = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                                  .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, .fd = out->s.dmabuf};
    VkMemoryAllocateFlagsInfo fl;
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = vk_bda_chain(&im, &fl), .allocationSize = size,
                               .memoryTypeIndex = (uint32_t)type};
    why = "the driver refused the import";
    if (vkAllocateMemory(c->device, &ai, NULL, &out->mem) != VK_SUCCESS) goto fail;
    out->s.dmabuf = -1;   // the driver's now
    if (type_out) *type_out = type;
    return 1;
fail:
    if (probe) vkDestroyBuffer(c->device, probe, NULL);
    plat_shared_close(&out->s);
    free(out->guest), free(out->refs);
    *out = (Arena){0};
    if (why_out) *why_out = why;
    return 0;
}

static void arena_destroy(VkCtx *c, Arena *a) {
    if (a->mem && c && c->device) vkFreeMemory(c->device, a->mem, NULL);
    plat_shared_close(&a->s);
    free(a->guest), free(a->refs);
    *a = (Arena){0};
}

// z_lock held. Installs a pre-built arena into arenas[].
static Arena *arena_install(VkCtx *c, Arena *built, int type) {
    int idx = __atomic_load_n(&narenas, __ATOMIC_RELAXED);
    if (idx >= ARENAS) {
        arena_destroy(c, built);
        return NULL;
    }
    arenas[idx] = *built;
    *built = (Arena){0};
    int n = idx + 1;
    __atomic_store_n(&narenas, n, __ATOMIC_RELEASE);
    if (n <= 2 || !(n & (n - 1)))
        rt_log("mem: zero-copy pools: %d arenas (newest %.0f MiB, memory type %d)", n, arenas[idx].s.size / 1048576.0,
               type);
    return &arenas[idx];
}

static void warm_main(void *arg) {
    (void)arg;
    plat_thread_background();
    plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
    for (;;) {
        plat_mutex_lock(&warm_lock);
        int stop = warm_stop, have = spare_ready;
        plat_mutex_unlock(&warm_lock);
        if (stop) return;
        if (have || __atomic_load_n(&dead, __ATOMIC_ACQUIRE) || __atomic_load_n(&narenas, __ATOMIC_ACQUIRE) >= ARENAS) {
            plat_event_wait(&warm_ev);
            continue;
        }
        VkCtx *c = vk_ctx();
        if (!c || !c->device) return;
        Arena built;
        const char *why = NULL;
        int type = -1;
        if (!arena_build(c, ARENA_BYTES, &built, &why, &type)) {
            rt_log("mem: zero-copy pools stop here (%s): shadow copies from now on (%d arenas)", why,
                   __atomic_load_n(&narenas, __ATOMIC_ACQUIRE));
            __atomic_store_n(&dead, 1, __ATOMIC_RELEASE);
            continue;
        }
        plat_mutex_lock(&warm_lock);
        if (warm_stop || spare_ready) {
            plat_mutex_unlock(&warm_lock);
            arena_destroy(c, &built);
        } else {
            spare = built;
            spare_ready = 1;
            plat_mutex_unlock(&warm_lock);
        }
    }
}

static void warm_ensure(void) {
    plat_mutex_lock(&warm_lock);
    if (!warm_started && !warm_stop && !__atomic_load_n(&dead, __ATOMIC_ACQUIRE)) {
        plat_event_init(&warm_ev, 0, 0);
        warm_thread = plat_thread_new(warm_main, NULL, "vk zc warm");
        warm_started = warm_thread != NULL;
        if (warm_started) plat_event_set(&warm_ev);
    } else if (warm_started && !spare_ready) {
        plat_event_set(&warm_ev);
    }
    plat_mutex_unlock(&warm_lock);
}

// z_lock held. Takes the pre-warmed spare if available, else builds synchronously.
static Arena *arena_new(VkCtx *c, uint64_t n) {
    if (__atomic_load_n(&dead, __ATOMIC_ACQUIRE) || __atomic_load_n(&narenas, __ATOMIC_RELAXED) == ARENAS) return NULL;
    if (n <= ARENA_BYTES) {
        plat_mutex_lock(&warm_lock);
        if (spare_ready) {
            Arena taken = spare;
            spare = (Arena){0};
            spare_ready = 0;
            plat_event_set(&warm_ev);
            plat_mutex_unlock(&warm_lock);
            return arena_install(c, &taken, 5);
        }
        plat_mutex_unlock(&warm_lock);
    }
    uint64_t size = n > ARENA_BYTES ? n : ARENA_BYTES;
    Arena built;
    const char *why = NULL;
    int type = -1;
    if (!arena_build(c, size, &built, &why, &type)) {
        if (n > ARENA_BYTES) {   // udmabuf's size limit (64 MiB by default) or a refusal of this one: the rest go on
            static int said;
            if (said++ < 4)
                rt_log("mem: zero-copy: no arena of %.0f MiB (%s): a shadow copy of that pool", size / 1048576.0, why);
            return NULL;
        }
        rt_log("mem: zero-copy pools stop here (%s): shadow copies from now on (%d arenas)", why,
               __atomic_load_n(&narenas, __ATOMIC_RELAXED));
        __atomic_store_n(&dead, 1, __ATOMIC_RELEASE);
        return NULL;
    }
    Arena *a = arena_install(c, &built, type);
    if (a) warm_ensure();
    return a;
}

// z_lock held: n contiguous free pages of an arena, from where its last allocation ended.
static int fit(Arena *a, uint32_t n, uint32_t *at) {
    for (int lap = 0; lap < 2; lap++) {
        uint32_t i = lap ? 0 : a->next, end = lap && a->next + n < a->npages ? a->next + n : a->npages;
        for (uint32_t run = 0; i < end; i++) {
            run = free_page(a, i) ? run + 1 : 0;
            if (run < n) continue;
            *at = i + 1 - n;
            a->next = i + 1 == a->npages ? 0 : i + 1;
            return 1;
        }
    }
    return 0;
}

static Arena *arena_alloc(VkCtx *c, uint64_t bytes, uint32_t *at) {
    uint32_t n = (uint32_t)(bytes / PG);
    for (int i = 0; i < narenas; i++)
        if (arenas[i].npages - arenas[i].pinned_pages >= n && fit(&arenas[i], n, at)) return &arenas[i];
    Arena *a = arena_new(c, bytes);
    return a && fit(a, n, at) ? a : NULL;
}

// The pages [lo, hi) are one run of an arena already, from an earlier pool there.
static Arena *already(uint64_t lo, uint64_t hi, uint32_t *at) {
    const uint8_t *v = plat_mem_shared_at(lo);
    if (!v) return NULL;
    for (uint64_t p = lo; p < hi; p += PG)
        if (plat_mem_shared_at(p) != v + (p - lo)) return NULL;
    for (int i = 0; i < narenas; i++)
        if (v >= arenas[i].s.map && v + (hi - lo) <= arenas[i].s.map + arenas[i].s.size) {
            *at = (uint32_t)((uint64_t)(v - arenas[i].s.map) / PG);
            return &arenas[i];
        }
    return NULL;
}

static int zc_on(const VkCtx *c) {
    int st = __atomic_load_n(&zc_state, __ATOMIC_ACQUIRE);
    if (st >= 0) return st;
    if (!c || !c->device) return 0;   // do not latch 0 before device initialization
    const char *e = cfg_get("MKW_UDMABUF");
    int is_auto = !e || !*e || !strcmp(e, "auto");
    int want = 0;
    if (is_auto) want = c->has_dma_buf && c->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    else if (!strcmp(e, "1")) want = 1;
    else if (strcmp(e, "0")) rt_log("mem: MKW_UDMABUF=%s is not 0, 1 or auto: 0", e);
    int on = want && c->has_dma_buf;
    if (__atomic_compare_exchange_n(&zc_state, &st, on, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        if (want && !on) rt_log("mem: MKW_UDMABUF: the driver has no VK_EXT_external_memory_dma_buf");
        if (on)
            rt_log("mem: zero-copy pools on (MKW_UDMABUF%s): the GPU uses the game's own pages",
                   is_auto ? "=auto on integrated GPU" : "");
        return on;
    }
    return st;
}

int vk_mem_zc_active(void) { return !__atomic_load_n(&dead, __ATOMIC_ACQUIRE) && zc_on(vk_ctx()); }

// pool_lock held exclusively (lazy_back).
int zc_pool(VkCtx *c, PoolRec *r, uint64_t addr, uint64_t size) {
    if (!zc_on(c) || !r->lazy) return 0;
    uint64_t lo = addr & ~(PG - 1), hi = (addr + size + PG - 1) & ~(PG - 1), n = hi - lo;
    if (n > ZC_MAX) goto refuse;
    for (int i = 0; i < pool_index.n; i++) {   // a page has one place: no other pool with storage may hold it
        const PoolRec *o = pool_index.e[i].buf;
        if (o->lo >= hi) break;   // pool_index is sorted by lo
        if (o->key != r->key && o->kind == POOL_IMPORT && o->buf && o->import_lo < hi && o->import_hi > lo) goto refuse;
    }
    VkBuffer buf = zc_buffer(c, n);
    if (!buf) goto refuse;
    VkMemoryRequirements req;   // not asked for its memory type again: every pool's buffer has the arena probe's usage
    vkGetBufferMemoryRequirements(c->device, buf, &req);
    plat_mutex_lock(&z_lock);
    uint32_t at = 0;
    Arena *a = already(lo, hi, &at);
    int reuse = a != NULL;
    if (!a) a = req.size <= n ? arena_alloc(c, n, &at) : NULL;
    int ok = a && vkBindBufferMemory(c->device, buf, a->mem, at * PG) == VK_SUCCESS &&
             (reuse || mem_share(lo, hi, &a->s, at * PG));
    if (ok) {
        for (uint32_t k = 0; k < n / PG; k++) {
            if (!a->refs[at + k]++) a->pinned_pages++;
            a->guest[at + k] = lo + k * PG;
        }
        live_n++, live_bytes += (int64_t)n;
        if (reuse) reused_n++;
        else swapped_n++;
    }
    plat_mutex_unlock(&z_lock);
    if (!ok) {
        vkDestroyBuffer(c->device, buf, NULL);
        goto refuse;
    }
    if (!reuse) vk_guest_written(lo, n);   // the marks of writes not yet collected went with the old pages
    r->buf = buf, r->import_lo = lo, r->import_hi = hi;
    r->zc = (int)(a - arenas) + 1, r->zc_at = at;
    plat_inc32(&n_imports);
    return 1;
refuse:
    refused_n++;
    return 0;
}

void zc_release(PoolRec *r) {   // its buffer is gone
    plat_mutex_lock(&z_lock);
    Arena *a = &arenas[r->zc - 1];
    for (uint64_t k = 0; k < (r->import_hi - r->import_lo) / PG; k++)
        if (!--a->refs[r->zc_at + k]) a->pinned_pages--;
    live_n--, live_bytes -= (int64_t)(r->import_hi - r->import_lo);
    plat_mutex_unlock(&z_lock);
    r->zc = 0;
}

int zc_in_use(uint64_t lo, uint64_t hi) {
    int hit = 0;
    plat_mutex_lock(&z_lock);
    for (uint64_t p = lo & ~(PG - 1); narenas && p < hi && !hit; p += PG) {
        const uint8_t *v = plat_mem_shared_at(p);
        for (int i = 0; v && i < narenas && !hit; i++)
            if (v >= arenas[i].s.map && v < arenas[i].s.map + arenas[i].s.size)
                hit = arenas[i].refs[(uint64_t)(v - arenas[i].s.map) / PG] != 0;
    }
    plat_mutex_unlock(&z_lock);
    return hit;
}

void zc_log(uint64_t frame) {
    if (!narenas) return;
    plat_mutex_lock(&z_lock);
    uint64_t bytes = 0;
    for (int i = 0; i < narenas; i++) bytes += arenas[i].s.size;
    rt_log("mem: zero-copy at frame %llu: %lld pools %.1f MiB in %d arenas of %.0f MiB; pools swapped in %lld, on pages of an "
           "earlier one %lld, refused %lld", (unsigned long long)frame, (long long)live_n, live_bytes / 1048576.0, narenas,
           bytes / 1048576.0, (long long)swapped_n, (long long)reused_n, (long long)refused_n);
    plat_mutex_unlock(&z_lock);
}

void zc_shutdown(VkCtx *c) {   // the device goes: every pool's buffer is gone
    PlatThread *t = NULL;
    plat_mutex_lock(&warm_lock);
    warm_stop = 1;
    if (warm_started) {
        t = warm_thread;
        warm_thread = NULL;
        warm_started = 0;
        plat_event_set(&warm_ev);
    }
    plat_mutex_unlock(&warm_lock);
    if (t) plat_thread_join(t);
    plat_mutex_lock(&warm_lock);
    if (spare_ready) {
        Arena s = spare;
        spare = (Arena){0};
        spare_ready = 0;
        plat_mutex_unlock(&warm_lock);
        arena_destroy(c, &s);
    } else {
        plat_mutex_unlock(&warm_lock);
    }
    for (int i = 0; i < narenas; i++)
        if (arenas[i].mem) vkFreeMemory(c->device, arenas[i].mem, NULL), arenas[i].mem = VK_NULL_HANDLE;
    __atomic_store_n(&narenas, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&dead, 1, __ATOMIC_RELEASE);   // the guest keeps the pages; a device made again gets shadow copies
}
