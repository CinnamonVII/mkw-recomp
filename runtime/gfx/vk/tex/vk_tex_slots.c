#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "nvn_tex.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_tex_internal.h"
#include "platform/platform.h"

// ---------------------------------------------------------------- descriptor slots
// Slot tables under slots_lock alone: the game registers while the replay may hold tex_lock for uploads/evicts.
// Per-slot updates (vk_texture_register) and shared reads (vk_texture_by_id_shared) hold slots_lock shared and
// synchronize on a 64-way cache-line-padded stripe lock (tex_lock -> slots_lock -> slot_stripes[i], leaf lock).
// Exclusive slots_lock is taken only for table growth, shutdown, sampler writes, and vk_texture_lock (which therefore
// excludes all stripe holders without touching slot_stripes).
#define SLOT_STRIPES 64
static struct {
    _Alignas(64) PlatMutex m;   // one stripe per cache line: the array itself starts on one
    char pad[64 - sizeof(PlatMutex)];
} slot_stripes[SLOT_STRIPES];
static inline PlatMutex *slot_stripe(int id) { return &slot_stripes[id & (SLOT_STRIPES - 1)].m; }

// Fast path: table already covers id. Hold slots_lock shared so parallel chunk threads in vk_texture_lock_shared
// never block behind registrations; idempotent re-registrations take only the stripe shared and skip invalidation.
// Skipping ce = NULL, schk = 0, slots_gen and reg_serial on an identical descriptor+view is safe:
// - ce / schk: backing address and layout are unchanged, so entry creation/eviction/release still invalidates via
//   agen[agen_idx(mem)] (s->cgen != g) and CPU writes to the backing memory are still caught by the write-watch on
//   the next submit_epoch.
// - slots_gen: descriptor-set / texture-bind caches still map slot id to the exact same image and view.
// - reg_serial / sinfo: vk_texture_slot_token and reg_late only need to detect a slot changing to a different texture.
static inline int slot_same(const TexSlot *s, const tex_t *t, const view_t *v) {
    return s->used && !memcmp(&s->t, t, sizeof *t) && s->has_view == (v != NULL) && (!v || !memcmp(&s->v, v, sizeof *v));
}

static void slot_write(int id, const tex_t *t, const view_t *v) {
    __atomic_store_n(&schk[id], 0, __ATOMIC_RELEASE);
    TexSlot *s = &tslots[id];
    s->t = *t;
    s->used = 1;
    s->ce = NULL;
    s->has_view = v != NULL;
    if (v) s->v = *v;
    else memset(&s->v, 0, sizeof s->v);
    __atomic_fetch_add(&slots_gen, 1, __ATOMIC_RELEASE);
    uint32_t rs = __atomic_add_fetch(&reg_serial, 1, __ATOMIC_ACQ_REL);
    if (!rs) rs = __atomic_add_fetch(&reg_serial, 1, __ATOMIC_ACQ_REL);
    __atomic_store_n(&sinfo[id], (uint64_t)rs << 16 | agen_idx((uintptr_t)t->mem), __ATOMIC_RELEASE);
}

uint64_t vk_tex_reg_all, vk_tex_reg_same;   // atomic; read unlocked by a diagnosis

void vk_texture_register(int id, const tex_t *t, const view_t *v) {
    if (id < 0 || id >= (1 << 20)) rt_fatal("vk: texture slot %d out of range", id);
    // Fast path: table already covers id. Hold slots_lock shared so parallel chunk threads in vk_texture_lock_shared
    // never block behind registrations; idempotent re-registrations take only the stripe shared and skip invalidation.
    lock_slots_shared();
    if (id < ntslots && sinfo) {
        PlatMutex *st = slot_stripe(id);
        plat_mutex_lock_shared(st);
        if (slot_same(&tslots[id], t, v)) {
            __atomic_fetch_add(&vk_tex_reg_all, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&vk_tex_reg_same, 1, __ATOMIC_RELAXED);
            plat_mutex_unlock_shared(st);
            unlock_slots_shared();
            return;
        }
        plat_mutex_unlock_shared(st);
        plat_mutex_lock(st);
        __atomic_fetch_add(&vk_tex_reg_all, 1, __ATOMIC_RELAXED);
        if (slot_same(&tslots[id], t, v)) {
            __atomic_fetch_add(&vk_tex_reg_same, 1, __ATOMIC_RELAXED);
            plat_mutex_unlock(st);
            unlock_slots_shared();
            return;
        }
        slot_write(id, t, v);
        plat_mutex_unlock(st);
        unlock_slots_shared();
        return;
    }
    unlock_slots_shared();
    lock_slots();
    if (id >= ntslots) {
        int n = ntslots ? ntslots : 1024;
        while (n <= id) n *= 2;
        TexSlot *s = realloc(tslots, sizeof *s * (size_t)n);
        if (!s) rt_fatal("vk: out of memory for texture slots");
        memset(s + ntslots, 0, sizeof *s * (size_t)(n - ntslots));
        tslots = s, ntslots = n;
    }
    if (!sinfo) {
        uint64_t *p = calloc(1 << 20, sizeof *p);
        if (!p) rt_fatal("vk: out of memory for texture slot tokens");
        __atomic_store_n(&sinfo, p, __ATOMIC_RELEASE);
        uint64_t *c = calloc(1 << 20, sizeof *c);
        if (!c) rt_fatal("vk: out of memory for texture slot checks");
        __atomic_store_n(&schk, c, __ATOMIC_RELEASE);
    }
    // MKW_REC_CENSUS=seq (nvn_rec_seq.c): registrations that repeat what the slot already holds
    __atomic_fetch_add(&vk_tex_reg_all, 1, __ATOMIC_RELAXED);
    if (slot_same(&tslots[id], t, v)) {
        __atomic_fetch_add(&vk_tex_reg_same, 1, __ATOMIC_RELAXED);
        unlock_slots();
        return;
    }
    slot_write(id, t, v);
    unlock_slots();
}

// The entry slot s resolves to, and the view and has_view a caller gets with it (the slot's, with the descriptor's
// swizzle when the entry is another descriptor at the same storage). NULL when the slot names no texture.
static Tex *slot_resolve(TexSlot *s, view_t *view, int *has_view) {
    *view = s->v;
    *has_view = s->has_view;
    TexKey k;
    make_key(&s->t, &k);
    Tex *e = nvn_hm_get(&by_key, &k);
    if (!e || e->released) {   // MNG hle_nvn.c: a finalized slot follows the live texture at its storage
        // Prefer the live entry that differs from the slot descriptor only in its swizzle: transient render targets
        // share storage, and the newest one at the address is usually another size. The map screen samples its
        // 2250x1080 map target through an (R,G,B,1) descriptor and followed a 960x60 target at the same address.
        Tex *own = e, *any = NULL;
        e = NULL;
        for (Tex *p = nvn_hm_get(&by_addr, &k.addr); p; p = p->next_at) {
            if (p->released) continue;
            if (!any) any = p;
            if (same_but_swizzle(&p->key, &k)) { e = p; break; }
        }
        if (!e) e = any ? any : own;
    }
    if (!e) e = s->t.mem ? entry_of(&s->t) : NULL;
    // A followed texture is another descriptor at the same storage: its image holds the content, but sampling takes the
    // slot descriptor's swizzle. The UI renders text into RGBA8 and samples it through a (A,A,A,A) descriptor; with the
    // render target's RGBA swizzle the text blur saw R = 1 everywhere and drew solid boxes behind tips and labels.
    if (e && !(s->has_view && s->v.set_swizzle)) {
        const nvn_texdesc *d = &s->t.d;
        uint8_t sw[4] = {(uint8_t)d->swizzle_r, (uint8_t)d->swizzle_g, (uint8_t)d->swizzle_b, (uint8_t)d->swizzle_a};
        if (!(sw[0] | sw[1] | sw[2] | sw[3]))   // descriptors built without nvnTextureBuilderSetDefaults
            sw[0] = NVN_TEXTURE_SWIZZLE_R, sw[1] = NVN_TEXTURE_SWIZZLE_G, sw[2] = NVN_TEXTURE_SWIZZLE_B,
            sw[3] = NVN_TEXTURE_SWIZZLE_A;
        if (memcmp(sw, e->pub.swz, 4)) {
            if (!s->has_view) memset(view, 0, sizeof *view);
            memcpy(view->swz, sw, 4);
            view->set_swizzle = 1;
            *has_view = 1;
        }
    }
    // ...and the slot descriptor's sRGB-ness: the cup movies are converted into an RGBA8 target and composited through
    // an RGBA8_SRGB descriptor of that storage, whose sampling decodes to linear; through the target's UNORM format the
    // movie came out with the sRGB curve applied twice (grey, live23 01/11/2026). Only the twin, which the image lists.
    if (e && !(*has_view && view->set_format)) {
        TexVkFormat f;
        if (tex_vk_format(s->t.d.format, &f) && f.vk != e->pub.format && f.vk == vk_srgb_twin(e->pub.format)) {
            if (!*has_view) memset(view, 0, sizeof *view);
            view->format = (uint16_t)s->t.d.format;
            view->set_format = 1;
            *has_view = 1;
        }
    }
    return e;
}

// Public "many locked lookups" hold: tex then slots (by_id_locked / sampler_by_id_locked need both tables).
void vk_texture_lock(void) { lock(); lock_slots(); }
void vk_texture_unlock(void) { unlock_slots(); unlock(); }
void vk_texture_lock_shared(void) { lock_shared(); lock_slots_shared(); }
void vk_texture_unlock_shared(void) { unlock_slots_shared(); unlock_shared(); }
uint32_t vk_texture_slots_gen(void) { return __atomic_load_n(&slots_gen, __ATOMIC_ACQUIRE); }

uint64_t vk_texture_slot_token(int id) {
    const uint64_t *si = __atomic_load_n(&sinfo, __ATOMIC_ACQUIRE);
    if (!si || id < 0 || id >= (1 << 20)) return 0;
    uint64_t v = __atomic_load_n(&si[id], __ATOMIC_ACQUIRE);
    return v ? (v >> 16) << 32 | __atomic_load_n(&agen[v & 0xffff], __ATOMIC_ACQUIRE) : 0;
}
uint32_t vk_sampler_gen(void) { return __atomic_load_n(&samp_gen, __ATOMIC_ACQUIRE); }

// Caller holds tex_lock shared and slots_lock shared (vk_texture_lock_shared). Returns 1 on a read-only hit
// (slot already resolved for the current agen and checked in submit_epoch); 0 when an exclusive lookup is needed.
int vk_texture_by_id_shared(int id, view_t *view, int *has_view, const VkTexImage **out) {
    if (id < 0 || id >= ntslots || vk_tex_reg_limit || vk_guard_on()) return 0;
    PlatMutex *st = slot_stripe(id);
    plat_mutex_lock_shared(st);
    const TexSlot *s = &tslots[id];
    if (!s->used) {
        plat_mutex_unlock_shared(st);
        return 0;
    }
    uint32_t g = __atomic_load_n(&agen[__atomic_load_n(&sinfo[id], __ATOMIC_ACQUIRE) & 0xffff], __ATOMIC_ACQUIRE);
    uint32_t ep = __atomic_load_n(&submit_epoch, __ATOMIC_RELAXED);
    if (!s->ce || s->cgen != g || s->cepoch != ep) {
        plat_mutex_unlock_shared(st);
        return 0;
    }
    Tex *e = s->ce;
    if (view) *view = has_view ? s->cview : s->v;
    if (has_view) *has_view = view ? s->chas_view : s->has_view;
    plat_mutex_unlock_shared(st);
    if (__atomic_load_n(&e->seen, __ATOMIC_RELAXED) != ep)
        __atomic_store_n(&e->seen, ep, __ATOMIC_RELAXED);
    if (out) *out = &e->pub;
    return 1;
}

const VkTexImage *vk_texture_by_id(int id, view_t *view, int *has_view) {
    const VkTexImage *r = NULL;
    vk_texture_lock_shared();
    int hit = vk_texture_by_id_shared(id, view, has_view, &r);
    vk_texture_unlock_shared();
    if (hit) return r;
    vk_texture_lock();
    r = vk_texture_by_id_locked(id, view, has_view);
    vk_texture_unlock();
    return r;
}

typedef struct { const void *mem; uint64_t size; int bw, bh; uint8_t bc1; } AstcScan;

static void astc_prescan_cb(void *ctx, uint32_t i) {
    AstcScan *a = ctx;
    AstcScan *s = &a[i];
    s->bc1 = (uint8_t)vk_tex_astc_is_bc1(s->mem, s->size, s->bw, s->bh);
}

// Batched precheck for parallel replay (vk_exec_par.c precheck): takes tex_lock + slots_lock once, resolves already-
// uploaded clean mirrored slots via a single vk_mem_changed_snap_batch() call (1-2 gen_lock acquisitions instead of
// ~1,800), and delegates only unresolved, dirty, or pending-upload slots to vk_texture_by_id_locked().
// Single-thread caller invariant: called only from the replay thread, so static scratch buffers need no locking.
uint32_t vk_texture_precheck_batch(const uint32_t *tids, int n) {
    if (n <= 0) return 0;
    uint32_t ep = vk_texture_epoch();
    int any = 0;
    for (int i = 0; i < n; i++)
        if (!vk_texture_checked((int)tids[i], ep)) { any = 1; break; }
    if (!any) return 0;
    // Replay-thread-only scratch buffers (grown on demand, never freed)
    static int *b_ids, *slow_ids, b_cap, slow_cap;
    static Tex **b_tex;
    static uint64_t *b_addrs, *b_sizes;
    static uint32_t *b_sinces, *b_cgen;
    static int8_t *b_ch;
    uint32_t checked = 0;
    int nb = 0, nslow = 0;
    vk_texture_lock();
    ep = submit_epoch;
    if (n > b_cap) {
        int cap = n + 256;
        b_ids = realloc(b_ids, sizeof *b_ids * (size_t)cap);
        b_tex = realloc(b_tex, sizeof *b_tex * (size_t)cap);
        b_addrs = realloc(b_addrs, sizeof *b_addrs * (size_t)cap);
        b_sizes = realloc(b_sizes, sizeof *b_sizes * (size_t)cap);
        b_sinces = realloc(b_sinces, sizeof *b_sinces * (size_t)cap);
        b_cgen = realloc(b_cgen, sizeof *b_cgen * (size_t)cap);
        b_ch = realloc(b_ch, sizeof *b_ch * (size_t)cap);
        if (!b_ids || !b_tex || !b_addrs || !b_sizes || !b_sinces || !b_cgen || !b_ch)
            rt_fatal("vk: out of memory (precheck batch)");
        b_cap = cap;
    }
    if (n > slow_cap) {
        int cap = n + 256;
        if (!(slow_ids = realloc(slow_ids, sizeof *slow_ids * (size_t)cap))) rt_fatal("vk: out of memory (precheck batch)");
        slow_cap = cap;
    }
    for (int i = 0; i < n; i++) {
        int id = (int)tids[i];
        if (vk_texture_checked(id, ep)) continue;
        if (id < 0 || id >= ntslots || !tslots[id].used) { slow_ids[nslow++] = id; continue; }
        TexSlot *s = &tslots[id];
        if (vk_tex_reg_limit && (int32_t)((uint32_t)(sinfo[id] >> 16) - vk_tex_reg_limit) > 0) {
            slow_ids[nslow++] = id;
            continue;
        }
        uint32_t g = agen[sinfo[id] & 0xffff];
        if (!s->ce || s->cgen != g) { slow_ids[nslow++] = id; continue; }
        Tex *e = s->ce;
        if (s->cepoch == ep) {
            __atomic_store_n(&schk[id], (uint64_t)ep << 32 | s->cgen, __ATOMIC_RELEASE);
            continue;
        }
        if (e->uploaded && e->checked == ep) {
            s->cepoch = ep;
            e->seen = ep;
            __atomic_store_n(&schk[id], (uint64_t)ep << 32 | s->cgen, __ATOMIC_RELEASE);
            checked++;
            continue;
        }
        if (e->uploaded && !e->texpre_ticket && !e->pf) {
            if (!e->pub.mirrored || e->pub.gpu_owned) {
                e->checked = ep;
                s->cepoch = ep;
                e->seen = ep;
                __atomic_store_n(&schk[id], (uint64_t)ep << 32 | s->cgen, __ATOMIC_RELEASE);
                checked++;
                continue;
            }
            b_ids[nb] = id;
            b_tex[nb] = e;
            b_addrs[nb] = e->pub.addr;
            b_sizes[nb] = e->t.L.size;
            b_sinces[nb] = e->wgen;
            b_cgen[nb] = s->cgen;
            nb++;
            continue;
        }
        slow_ids[nslow++] = id;
    }
    if (nb > 0) {
        uint32_t now = 0;
        n_checks += (uint64_t)nb;
        // Release tex_lock + slots_lock while querying write-watch so vk_texture_register on the game thread and
        // OP_SET_RT vk_texture_get() in parallel plan() never block on GetWriteWatch.
        vk_texture_unlock();
        vk_mem_changed_snap_batch(b_addrs, b_sizes, b_sinces, ep, nb, &now, b_ch);
        vk_texture_lock();
        for (int j = 0; j < nb; j++) {
            int id = b_ids[j];
            Tex *e = b_tex[j];
            if (id < ntslots && tslots[id].used && tslots[id].ce == e && tslots[id].cgen == b_cgen[j] &&
                agen[sinfo[id] & 0xffff] == b_cgen[j] && !b_ch[j] && submit_epoch == ep) {
                // `now` is the shared watermark read before re-acquiring the locks; if another thread stamped a newer
                // e->wgen during the unlocked window, writing `now` can only cause a harmless spurious re-upload later.
                e->wgen = now;
                e->last_ch = 0;
                e->checked = ep;
                tslots[id].cepoch = ep;
                e->seen = ep;
                __atomic_store_n(&schk[id], (uint64_t)ep << 32 | tslots[id].cgen, __ATOMIC_RELEASE);
                checked++;
            } else {
                slow_ids[nslow++] = id;
            }
        }
    }
    if (nslow >= 4) {
        // Parallel ASTC BC1/BC7 opacity pre-scan for unresolved slots that will create new images.
        static AstcScan *ascan;
        static int ascan_cap;
        int nas = 0;
        if (vk_tex_astc_bc1_on()) {
            if (nslow > ascan_cap) {
                ascan_cap = nslow + 64;
                if (!(ascan = realloc(ascan, sizeof *ascan * (size_t)ascan_cap)))
                    rt_fatal("vk: out of memory (astc prescan)");
            }
            for (int j = 0; j < nslow; j++) {
                int id = slow_ids[j];
                if (id < 0 || id >= ntslots || !tslots[id].used) continue;
                TexSlot *s = &tslots[id];
                if (s->ce && s->cgen == agen[sinfo[id] & 0xffff]) continue;
                const tex_t *t = &s->t;
                const nvn_texdesc *d = &t->d;
                TexVkFormat f;
                int bw = 0, bh = 0;
                if (!t->mem || !t->L.size || d->target == NVN_TEXTURE_TARGET_BUFFER ||
                    d->width >= 4096 || d->height >= 4096 || (uint64_t)d->width * d->height < 256u * 256u ||
                    (d->flags & NVN_TEXTURE_FLAGS_SPARSE) || nvn_gpu_only((uint64_t)(uintptr_t)t->mem) ||
                    !tex_vk_format(d->format, &f) || !f.astc_bc7 || !nvn_fmt_bpb(d->format, &bw, &bh))
                    continue;
                TexKey k;
                make_key(t, &k);
                if (nvn_hm_get(&by_key, &k) || nvn_hm_get(&by_addr, &k.addr)) continue;
                int dup = 0;
                for (int q = 0; q < nas; q++)
                    if (ascan[q].mem == t->mem && ascan[q].size == t->L.size) { dup = 1; break; }
                if (!dup) ascan[nas++] = (AstcScan){t->mem, t->L.size, bw, bh, 0};
            }
            if (nas >= 2) {
                vk_texture_unlock();
                for (int q = 0; q < nas; q++)
                    mem_spill_thaw((uint64_t)(uintptr_t)ascan[q].mem, (uint64_t)(uintptr_t)ascan[q].mem + ascan[q].size);
                tex_par_for((uint32_t)nas, astc_prescan_cb, ascan);
                vk_texture_lock();
            } else {
                nas = 0;
            }
        }
        // Resolve slow_ids and batch small (< UP_PAR_MIN) first-time uploads together.
        static Tex **up_batch;
        static uint64_t *up_addrs, *up_sizes;
        static uint32_t *up_sinces;
        static int8_t *up_ch;
        static int up_cap;
        if (nslow > up_cap) {
            int cap = nslow + 64;
            up_batch = realloc(up_batch, sizeof *up_batch * (size_t)cap);
            up_addrs = realloc(up_addrs, sizeof *up_addrs * (size_t)cap);
            up_sizes = realloc(up_sizes, sizeof *up_sizes * (size_t)cap);
            up_sinces = realloc(up_sinces, sizeof *up_sinces * (size_t)cap);
            up_ch = realloc(up_ch, sizeof *up_ch * (size_t)cap);
            if (!up_batch || !up_addrs || !up_sizes || !up_sinces || !up_ch)
                rt_fatal("vk: out of memory (upload batch)");
            up_cap = cap;
        }
        int nup = 0;
        for (int j = 0; j < nslow; j++) {
            int id = slow_ids[j];
            if (vk_texture_checked(id, ep) || id < 0 || id >= ntslots || !tslots[id].used) continue;
            TexSlot *s = &tslots[id];
            if (vk_tex_reg_limit && (int32_t)((uint32_t)(sinfo[id] >> 16) - vk_tex_reg_limit) > 0) continue;
            uint32_t g = agen[sinfo[id] & 0xffff];
            if (!s->ce || s->cgen != g) {
                int hinted = 0;
                for (int q = 0; q < nas; q++) {
                    if (ascan[q].mem == s->t.mem && ascan[q].size == s->t.L.size) {
                        vk_tex_set_bc1_hint(ascan[q].mem, ascan[q].size, ascan[q].bc1);
                        hinted = 1;
                        break;
                    }
                }
                view_t v;
                int hv;
                s->ce = slot_resolve(s, &v, &hv);
                if (hinted) vk_tex_clear_bc1_hint();
                s->cview = v, s->chas_view = (uint8_t)hv;
                s->cgen = g;
                s->cepoch = 0;
            }
            Tex *e = s->ce;
            if (!e || !vk_tex_batch_eligible(e)) continue;
            int dup = 0;
            for (int q = 0; q < nup; q++)
                if (up_batch[q] == e) { dup = 1; break; }
            if (dup) continue;
            up_batch[nup] = e;
            up_addrs[nup] = e->pub.addr;
            up_sizes[nup] = e->t.L.size;
            up_sinces[nup] = e->uploaded ? e->wgen : 0;
            nup++;
        }
        if (nup >= 2) {
            unlock_slots();
            uint32_t now = 0;
            vk_mem_changed_snap_batch(up_addrs, up_sizes, up_sinces, ep, nup, &now, up_ch);
            int send = 0;
            for (int q = 0; q < nup; q++) {
                Tex *e = up_batch[q];
                if (e->uploaded && up_ch[q] == 0) {
                    e->wgen = now;
                    e->last_ch = 0;
                    e->checked = ep;
                    e->seen = ep;
                } else if (!e->uploaded || up_ch[q] == 1) {
                    e->wgen = now;
                    if (e->uploaded) e->last_ch = 1;
                    up_batch[send++] = e;
                }
            }
            if (send >= 2) vk_tex_upload_batch(up_batch, send);
            lock_slots();
        }
    }
    for (int j = 0; j < nslow; j++) {
        if (!vk_texture_checked(slow_ids[j], ep)) {
            vk_texture_by_id_locked(slow_ids[j], NULL, NULL);
            checked++;
        }
    }
    vk_texture_unlock();
    return checked;
}

// The NVN format and address the game registered in slot id (the dump compares them with the image the slot resolves
// to: a slot may resolve to an image another texture at that address made, in its own format). 0 if not registered.
uint32_t vk_texture_slot_format(int id, uint64_t *addr) {
    lock_slots_shared();
    uint32_t f = 0;
    uint64_t a = 0;
    if (id >= 0 && id < ntslots) {
        PlatMutex *st = slot_stripe(id);
        plat_mutex_lock_shared(st);
        if (tslots[id].used) f = tslots[id].t.d.format, a = (uint64_t)(uintptr_t)tslots[id].t.mem;
        plat_mutex_unlock_shared(st);
    }
    unlock_slots_shared();
    if (addr) *addr = a;
    return f;
}

// A sampled slot that resolves to no image (the draw binds a zero stand-in): the first 32 slot ids, with why. run106's
// final composite read four such slots and came out black.
static void unresolved_note(int id, const TexSlot *s) {
    static int seen[32], n;
    for (int i = 0; i < n; i++) if (seen[i] == id) return;
    if (n == 32) return;
    seen[n++] = id;
    if (!s) { rt_log("vk: texture slot %d sampled but never registered: zero stand-in", id); return; }
    const nvn_texdesc *d = &s->t.d;
    rt_log("vk: texture slot %d (addr %#llx fmt %#x target %d %ux%ux%u levels %d flags %#x) has no image: zero stand-in",
           id, (unsigned long long)(uintptr_t)s->t.mem, d->format, d->target, d->width, d->height, d->depth, d->levels, d->flags);
}

// MKW_REG_LATE=1 (a measurement, with MKW_REG_QUEUED off): the replay resolving a slot that the game registered again
// after the submission being recorded was made. Registrations apply at once on the game's thread while the replay
// records a few submits behind: such a lookup gets what the game put there for a later frame (vk_backend.c reg_queued;
// Hookshot's "MKW shadows in bands for a frame"; candados-lectura, the kart's shadow). One line a frame with the count
// and the first slots.
uint32_t vk_tex_reg_limit;   // replay thread: the last registration made before the submission being recorded; 0 none

uint32_t vk_texture_reg_serial(void) { return __atomic_load_n(&reg_serial, __ATOMIC_ACQUIRE); }

static void late_note(int id, const TexSlot *s) {
    static struct { uint64_t frame; uint32_t n; int k; char first[160]; } L;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f != L.frame) {
        if (L.n) rt_log("tex: f%llu %u slot lookups saw a registration made after their submission:%s",
                        (unsigned long long)L.frame, L.n, L.first);
        L.frame = f, L.n = 0, L.k = 0, L.first[0] = 0;
    }
    if (++L.n <= 4 && L.k < (int)sizeof L.first - 40)
        L.k += snprintf(L.first + L.k, sizeof L.first - (size_t)L.k, " %d=%ux%ux%u/%#x", id, s->t.d.width, s->t.d.height,
                        s->t.d.depth, s->t.d.format);
}

// Caller holds tex_lock then slots_lock (vk_texture_lock): slot tables and by_key / by_addr / make_fresh.
const VkTexImage *vk_texture_by_id_locked(int id, view_t *view, int *has_view) {
    if (id < 0 || id >= ntslots || !tslots[id].used) { unresolved_note(id, NULL); return NULL; }
    TexSlot *s = &tslots[id];
    if (vk_tex_reg_limit && (int32_t)((uint32_t)(sinfo[id] >> 16) - vk_tex_reg_limit) > 0) late_note(id, s);
    uint32_t g = agen[sinfo[id] & 0xffff];
    if (!s->ce || s->cgen != g) {   // resolved again: an entry at its address was created, dropped or released, or the
        view_t v;                   // slot registered (s->ce cleared); an empty result is not kept: image creation may
        int hv;                     // succeed later
        s->ce = slot_resolve(s, &v, &hv);   // entry_of may create an entry and bump g: g read before it
        s->cview = v, s->chas_view = (uint8_t)hv;
        s->cgen = g;
        s->cepoch = 0;
    }
    Tex *e = s->ce;
    // Bindings of one submit share one check, answered from the submit's write-watch snapshot (guest writes during a
    // replay race the GPU read on hardware too). After one check an entry is either uploaded or never uploads (not
    // mirrored, GPU-owned or no CPU layout), so a slot that checked its entry in this submit has nothing left to do.
    if (e && s->cepoch != submit_epoch) {
        if (!e->uploaded || e->checked != submit_epoch) {
            if (tex_tt_on && !e->uploaded && e->pub.mirrored && !e->pub.gpu_owned && tex_reg_ns && tex_reg_ns[id]) {
                uint64_t ms = (plat_now_ns() - tex_reg_ns[id]) / 1000000;
                int b = ms < 5 ? 0 : ms < 17 ? 1 : ms < 50 ? 2 : ms < 200 ? 3 : ms < 1000 ? 4 : 5;
                __atomic_add_fetch(&tex_lead_n[b], 1, __ATOMIC_RELAXED);
                __atomic_add_fetch(&tex_lead_bytes[b], (int64_t)e->t.L.size, __ATOMIC_RELAXED);
            }
            uint32_t cgen = s->cgen;
            view_t sv = s->v, scv = s->cview;
            uint8_t shv = s->has_view, schv = s->chas_view;
            int drop_slots = e->pub.mirrored && !e->pub.gpu_owned;
            if (drop_slots) unlock_slots();   // tex_lock keeps e alive; let vk_texture_register proceed during uploads
            uint32_t n_up = e->n_up;
            make_fresh_snap(e);
            if (e->pf) tex_pf_first_use(e, n_up);
            e->checked = submit_epoch;
            if (drop_slots) {
                lock_slots();
                s = id < ntslots ? &tslots[id] : NULL;
                if (!s || !s->used || s->ce != e || s->cgen != cgen) {
                    if (view) *view = has_view ? scv : sv;
                    if (has_view) *has_view = view ? schv : shv;
                    e->seen = submit_epoch;
                    if (vk_guard_on()) {
                        vk_guard_note(&e->use);
                        if (vk_guard_test() == GUARD_TEST_FREE) vk_guard_test_free(e->use);
                    }
                    return &e->pub;
                }
            }
        }
        s->cepoch = submit_epoch;
        __atomic_store_n(&schk[id], (uint64_t)submit_epoch << 32 | s->cgen, __ATOMIC_RELEASE);
    }
    if (view) *view = has_view ? s->cview : s->v;
    if (has_view) *has_view = view ? s->chas_view : s->has_view;
    if (e) e->seen = submit_epoch;
    if (!e) unresolved_note(id, s);
    else if (vk_guard_on()) {
        vk_guard_note(&e->use);
        if (vk_guard_test() == GUARD_TEST_FREE) vk_guard_test_free(e->use);
    }
    return e ? &e->pub : NULL;
}

// Whether slot id had its freshness check in submit epoch ep (vk_texture_epoch) on an entry still current, so that
// vk_texture_by_id_locked would only repeat it: the chunks of MKW_REPLAY_PAR skip the texture lock for the first binding
// of a slot another chunk already checked (each thread's descriptor memo is its own). Unlocked; a registration since
// clears it, and an entry created, dropped or released at the slot's address moves its agen.
int vk_texture_checked(int id, uint32_t ep) {
    uint64_t *c = __atomic_load_n(&schk, __ATOMIC_ACQUIRE);
    if (!c || id < 0 || id >= (1 << 20)) return 0;
    uint64_t v = __atomic_load_n(&c[id], __ATOMIC_ACQUIRE);
    if (!v || (uint32_t)(v >> 32) != ep) return 0;
    uint64_t si = __atomic_load_n(&sinfo[id], __ATOMIC_ACQUIRE);
    return (uint32_t)v == __atomic_load_n(&agen[si & 0xffff], __ATOMIC_ACQUIRE);
}

// vk_dump: the swizzle selectors of the descriptor registered in slot id; 0 when the slot is empty.
int vk_texture_slot_swz(int id, uint8_t swz[4]) {
    lock_slots_shared();
    int ok = 0;
    if (id >= 0 && id < ntslots) {
        PlatMutex *st = slot_stripe(id);
        plat_mutex_lock_shared(st);
        ok = tslots[id].used;
        if (ok) {
            const nvn_texdesc *d = &tslots[id].t.d;
            swz[0] = (uint8_t)d->swizzle_r, swz[1] = (uint8_t)d->swizzle_g, swz[2] = (uint8_t)d->swizzle_b;
            swz[3] = (uint8_t)d->swizzle_a;
        }
        plat_mutex_unlock_shared(st);
    }
    unlock_slots_shared();
    return ok;
}

uint32_t vk_texture_epoch(void) { return __atomic_load_n(&submit_epoch, __ATOMIC_RELAXED); }

void vk_texture_new_submit(void) {
    lock();
    if (!++submit_epoch) submit_epoch = 1;
    tex_pressure();
    static uint64_t log_at;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) / 60;
    if ((rt_trace & RT_TRACE_PERF) && f != log_at && tex_alias > 0) {
        log_at = f;
        rt_log("perf: frame %llu: texture aliases: content copied %llu, filled from storage %llu, left uninitialised %llu",
               (unsigned long long)f * 60, (unsigned long long)n_alias_copied, (unsigned long long)n_alias_upload,
               (unsigned long long)n_alias_uninit);
        n_alias_copied = n_alias_upload = n_alias_uninit = 0;
        rt_log("perf: frame %llu: texture re-uploads %llu (%.1f MiB, %.2f ms), after WriteTexels %llu (%.1f MiB, %.2f ms)",
               (unsigned long long)f * 60, (unsigned long long)ru_n, ru_bytes / 1048576.0, ru_ns / 1e6,
               (unsigned long long)ru_wt_n, ru_wt_bytes / 1048576.0, ru_wt_ns / 1e6);
        ru_n = ru_bytes = ru_ns = ru_wt_n = ru_wt_bytes = ru_wt_ns = 0;
        uint64_t ck, calls, untr;
        vk_mem_snap_stats(&ck, &calls, &untr);
        rt_log("perf: frame %llu: binding storage checks %llu (texture %llu), write-watch snapshot queries %llu, untracked %llu",
               (unsigned long long)f * 60, (unsigned long long)ck, (unsigned long long)n_checks, (unsigned long long)calls,
               (unsigned long long)untr);
        n_checks = 0;
    }
    unlock();
}

// ---------------------------------------------------------------- samplers (LAS textures.c)
static VkCompareOp compare_op(uint32_t f) {
    switch (f) {
    case NVN_COMPARE_FUNC_NEVER: return VK_COMPARE_OP_NEVER;
    case NVN_COMPARE_FUNC_LESS: return VK_COMPARE_OP_LESS;
    case NVN_COMPARE_FUNC_EQUAL: return VK_COMPARE_OP_EQUAL;
    case NVN_COMPARE_FUNC_LEQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case NVN_COMPARE_FUNC_GREATER: return VK_COMPARE_OP_GREATER;
    case NVN_COMPARE_FUNC_NOTEQUAL: return VK_COMPARE_OP_NOT_EQUAL;
    case NVN_COMPARE_FUNC_GEQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    default: return VK_COMPARE_OP_ALWAYS;
    }
}

static struct { int init, mirror_clamp_edge, minmax, border_no_format; } sf;

static void sampler_features(VkCtx *c) {
    if (sf.init) return;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT cbf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                            .pNext = c->has_custom_border_color ? &cbf : NULL};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12};
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    sf.mirror_clamp_edge = f12.samplerMirrorClampToEdge;
    sf.minmax = f12.samplerFilterMinmax;
    sf.border_no_format = c->has_custom_border_color && cbf.customBorderColors && cbf.customBorderColorWithoutFormat;
    sf.init = 1;
}

static VkSampler make_sampler(VkCtx *c, const samp_par *d) {
    sampler_features(c);
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = d->magf == NVN_MAG_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    uint32_t mf = d->minf;
    si.minFilter = mf == 1 || mf == 3 || mf == 5 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    si.mipmapMode = mf == 4 || mf == 5 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkSamplerAddressMode modes[3];
    const uint8_t wrap[3] = {d->ws, d->wt, d->wr};
    int border = 0;
    for (int i = 0; i < 3; i++) {
        switch (wrap[i]) {
        case NVN_WRAP_MODE_CLAMP: case NVN_WRAP_MODE_CLAMP_TO_EDGE: modes[i] = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; break;
        case NVN_WRAP_MODE_MIRROR_CLAMP: case NVN_WRAP_MODE_MIRROR_CLAMP_TO_EDGE:
            modes[i] = sf.mirror_clamp_edge ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            break;
        case NVN_WRAP_MODE_MIRROR_CLAMP_TO_BORDER: case NVN_WRAP_MODE_CLAMP_TO_BORDER:
            modes[i] = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            border = 1;
            break;
        case NVN_WRAP_MODE_MIRRORED_REPEAT: modes[i] = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT; break;
        default: modes[i] = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        }
    }
    si.addressModeU = modes[0], si.addressModeV = modes[1], si.addressModeW = modes[2];
    si.minLod = d->lod_min;
    si.maxLod = d->lod_max > 1000 ? VK_LOD_CLAMP_NONE : d->lod_max;
    if (mf <= NVN_MIN_FILTER_LINEAR) si.maxLod = si.minLod + 0.25f;   // not mipmapped: stay on the base level
    if (si.maxLod < si.minLod) si.maxLod = si.minLod;
    float lim = c->props.limits.maxSamplerLodBias;
    si.mipLodBias = fmaxf(-lim, fminf(lim, d->lod_bias));
    // MKW_ANISO=N (Graphics tab; "game" by default): at least N-times anisotropic
    // filtering on mipmapped samplers with linear filtering, on top of what the game asks.
    float aniso = d->aniso;
    static float aniso_min = -1;
    if (aniso_min < 0) aniso_min = (float)atof(cfg_value("MKW_ANISO"));   // "game": 0
    if (mf >= NVN_MIN_FILTER_NEAREST_MIPMAP_NEAREST && si.minFilter == VK_FILTER_LINEAR && aniso < aniso_min) aniso = aniso_min;
    if (aniso > 1) {
        si.anisotropyEnable = VK_TRUE;
        si.maxAnisotropy = fminf(aniso, c->props.limits.maxSamplerAnisotropy);
    }
    if (d->cmp_mode) {
        si.compareEnable = VK_TRUE;
        si.compareOp = compare_op(d->cmp_func);
    }
    VkSamplerCustomBorderColorCreateInfoEXT cb = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    VkSamplerReductionModeCreateInfo rm = {.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    const void **tail = &si.pNext;
    if (border) {
        const float *b = d->border;
        if (b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 0) si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        else if (b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 1) si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        else if (b[0] == 1 && b[1] == 1 && b[2] == 1 && b[3] == 1) si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        else if (sf.border_no_format) {
            memcpy(cb.customBorderColor.float32, b, 16);
            si.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
            *tail = &cb;
            tail = &cb.pNext;
        } else si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (d->reduction && sf.minmax && !si.compareEnable) {
        rm.reductionMode = d->reduction == NVN_SAMPLER_REDUCTION_MIN ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
        *tail = &rm;
    }
    VkSampler s;
    VkResult r = vkCreateSampler(c->device, &si, NULL, &s);
    if (r != VK_SUCCESS) rt_fatal("vk: vkCreateSampler failed (%d)", (int)r);
    return s;
}

void vk_sampler_register(int id, const samp_par *s) {
    if (id < 0 || id >= (1 << 12)) rt_fatal("vk: sampler slot %d out of range", id);
    lock_slots_shared();
    if (id < nsslots && sslots[id].used && !memcmp(&sslots[id].p, s, sizeof *s)) {
        unlock_slots_shared();
        return;
    }
    unlock_slots_shared();
    lock_slots();
    if (id >= nsslots) {
        int n = nsslots ? nsslots : 256;
        while (n <= id) n *= 2;
        SampSlot *p = realloc(sslots, sizeof *p * (size_t)n);
        if (!p) rt_fatal("vk: out of memory for sampler slots");
        memset(p + nsslots, 0, sizeof *p * (size_t)(n - nsslots));
        sslots = p, nsslots = n;
    }
    if (sslots[id].used && !memcmp(&sslots[id].p, s, sizeof *s)) {
        unlock_slots();
        return;
    }
    sslots[id].p = *s;
    sslots[id].s = sslots[id].sp = VK_NULL_HANDLE;
    sslots[id].used = 1;
    __atomic_fetch_add(&samp_gen, 1, __ATOMIC_RELEASE);
    unlock_slots();
}

// Caller holds slots_lock (samplers hashmap and sslots cache).
static VkSampler sampler_for(VkCtx *c, const samp_par *s) {
    samp_par k;
    memset(&k, 0, sizeof k);
    k = *s;
    VkSampler v = (VkSampler)nvn_hm_get(&samplers, &k);
    if (!v) {
        v = make_sampler(c, &k);
        nvn_hm_put(&samplers, &k, (void *)v);
    }
    return v;
}

VkSampler vk_sampler_for(const samp_par *s) {
    VkCtx *c = vk_ctx();
    if (!c || !s) return VK_NULL_HANDLE;
    lock_slots();
    VkSampler v = sampler_for(c, s);
    unlock_slots();
    return v;
}

// Samplers live until shutdown, so a slot keeps the one its parameters map to until it is registered again.
// Caller holds slots_lock (vk_texture_lock holds tex then slots).
VkSampler vk_sampler_by_id_locked(int id) {
    VkCtx *c = vk_ctx();
    if (!c) return VK_NULL_HANDLE;
    VkSampler v = VK_NULL_HANDLE;
    if (id >= 0 && id < nsslots && sslots[id].used) {
        SampSlot *s = &sslots[id];
        if (!s->s) s->s = sampler_for(c, &s->p);
        v = s->s;
    }
    return v;
}

VkSampler vk_sampler_point_by_id_locked(int id) {
    VkCtx *c = vk_ctx();
    if (!c || id < 0 || id >= nsslots || !sslots[id].used) return VK_NULL_HANDLE;
    SampSlot *s = &sslots[id];
    if (!s->sp) {
        samp_par k = s->p;
        k.magf = NVN_MAG_FILTER_NEAREST;
        k.minf = k.minf == NVN_MIN_FILTER_LINEAR ? NVN_MIN_FILTER_NEAREST :
                 k.minf > NVN_MIN_FILTER_LINEAR ? NVN_MIN_FILTER_NEAREST_MIPMAP_NEAREST : k.minf;
        k.aniso = 1;
        s->sp = sampler_for(c, &k);
    }
    return s->sp;
}

int vk_sampler_by_id_shared(int id, VkSampler *out) {
    if (id < 0 || id >= nsslots || !sslots[id].used) { *out = VK_NULL_HANDLE; return 1; }
    if (!sslots[id].s) return 0;
    *out = sslots[id].s;
    return 1;
}

int vk_sampler_point_by_id_shared(int id, VkSampler *out) {
    if (id < 0 || id >= nsslots || !sslots[id].used) { *out = VK_NULL_HANDLE; return 1; }
    if (!sslots[id].sp) return 0;
    *out = sslots[id].sp;
    return 1;
}

VkSampler vk_sampler_by_id(int id) {
    VkSampler v = VK_NULL_HANDLE;
    lock_slots_shared();
    int hit = vk_sampler_by_id_shared(id, &v);
    unlock_slots_shared();
    if (hit) return v;
    lock_slots();
    v = vk_sampler_by_id_locked(id);
    unlock_slots();
    return v;
}

int vk_sampler_params(int id, samp_par *out) {
    lock_slots_shared();
    int ok = id >= 0 && id < nsslots && sslots[id].used;
    if (ok) *out = sslots[id].p;
    unlock_slots_shared();
    return ok;
}

