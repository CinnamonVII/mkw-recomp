"""The recording copies of runtime/gfx/nvn/api/nvn_cmd_copies.c, cut from the real source (with its real nvn_hmap.h) and
driven through their entry points with a fake replay counter:

- the block cache (MKW_COPY_CACHE): blocks of 256 KiB or more come back to the next request that fits in up to half as
  much again, the smallest such first; at most 24 blocks and 64 MiB are kept, the oldest going first; smaller blocks and
  MKW_COPY_CACHE=0 go to the allocator.
- adding control memory again releases the copies recorded in it, by 64 KiB block and by overlap; a copy recorded with
  no control memory goes in its own index by command memory, which releasing control memory leaves alone (#961: the
  1.8.0 buffer recorded each frame with no control memory left its copy live forever).
- a released copy a queued submission still reads is kept until the replay passes that submission; a submission of a
  copy that an earlier queued one reads gets a clone, unless the copy holds no deferred binds or it is the same submit.
- a copy's records are checked when MKW_CHECK_RECORDS=1 (opt-in diagnostic, default off): OP_BEGIN first, OP_END last
  and at the end, no jump or call, sizes 8-byte multiples.
- a large recording's buffer becomes its copy (MKW_REC_HANDOVER) only with the cache on; a queue order stream is framed
  by OP_BEGIN and OP_END and freed once replayed.
- fast-path skip and shared-lock probe in cmd_copies_release, deferred free/block_put outside copy_lock (including
  DEFER_INLINE spill, def_offs free, and MKW_COPY_CHECK=1), MKW_COPY_KEEP, def_offs clone/empty/non-empty lifecycle,
  nvn_hmap64 open-addressing operations, and real RWLock concurrent stress.

Usage: uv run pytest tests/runtime/gfx/nvn/api/test_nvn_cmd_copies.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/nvn/api/nvn_cmd_copies.c"
HMAP = ROOT / "runtime/gfx/nvn/api/nvn_hmap.h"

HARNESS = r"""
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvn_hmap.h"

typedef struct { int excl_held, shared_held; uint64_t excl_n, shared_n; } PlatMutex;
#define PLAT_MUTEX_INIT {0, 0, 0, 0}
static void plat_mutex_lock(PlatMutex *m);
static void plat_mutex_unlock(PlatMutex *m);
static void plat_mutex_lock_shared(PlatMutex *m);
static void plat_mutex_unlock_shared(PlatMutex *m);
static int knob_cache = 1, knob_handover = 1;
static int rt_knob(const char *name, const char *def) {
    (void)def;
    return !strcmp(name, "COPY_CACHE") ? knob_cache : knob_handover;
}
#define RT_KNOB_ON(mode) ((mode) == 2 ? 0 : (mode) == 3 ? 1 : (mode))
static int log_on = 0;
static void rt_log(const char *fmt, ...) {
    if (!log_on) return;
    va_list ap;
    va_start(ap, fmt);
    printf("log: ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
#define NVN_LOG(...) ((void)0)
static void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("fatal: ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    exit(3);
}
static const char *cfg_get(const char *name) { return getenv(name); }
static uint64_t replayed_now;
static uint64_t replayed_calls;
static uint64_t gfx_replayed_submits(void) {
    replayed_calls++;
    return replayed_now;
}
static uint64_t cmd_pin_count(void) { return 0; }
typedef struct { int x; } tex_t;
typedef struct { uint32_t op, size; } op_hdr;
enum { OP_END, OP_JUMP, OP_BEGIN, OP_CALL, OP_DRAW, OP_COUNT_ };

static int check_no_block_lock_under_copy_lock = 0;
static uint64_t block_lock_under_copy = 0;
static uint64_t free_under_copy = 0;
static void track_free(void *p);
#define free(p) track_free(p)

#include "copies.inc"

#undef free

static void track_free(void *p) {
    if (p && copy_lock.excl_held) free_under_copy++;
    free(p);
}

static void plat_mutex_lock(PlatMutex *m) {
    if (m->excl_held || m->shared_held) {
        fprintf(stderr, "harness: recursive or upgraded exclusive lock\n");
        exit(4);
    }
    if (check_no_block_lock_under_copy_lock && m == &block_lock && copy_lock.excl_held) block_lock_under_copy++;
    m->excl_held = 1;
    m->excl_n++;
}

static void plat_mutex_unlock(PlatMutex *m) {
    if (m->excl_held != 1 || m->shared_held) {
        fprintf(stderr, "harness: unmatched exclusive unlock\n");
        exit(4);
    }
    m->excl_held = 0;
}

static void plat_mutex_lock_shared(PlatMutex *m) {
    if (m->excl_held) {
        fprintf(stderr, "harness: shared lock while exclusive held\n");
        exit(4);
    }
    m->shared_held++;
    m->shared_n++;
}

static void plat_mutex_unlock_shared(PlatMutex *m) {
    if (m->shared_held <= 0 || m->excl_held) {
        fprintf(stderr, "harness: unmatched shared unlock\n");
        exit(4);
    }
    m->shared_held--;
}

#define KIB 1024u
#define MIB (1024u * 1024u)

// a recording of k draw records of 16 bytes between OP_BEGIN and OP_END; *n its size
static uint8_t *recording(int k, size_t *n) {
    *n = 8 + 16 * (size_t)k + 8;
    uint8_t *p = calloc(1, *n);
    op_hdr b = {OP_BEGIN, 8}, d = {OP_DRAW, 16}, e = {OP_END, 8};
    memcpy(p, &b, 8);
    for (int i = 0; i < k; i++) memcpy(p + 8 + 16 * i, &d, 8);
    memcpy(p + *n - 8, &e, 8);
    return p;
}

static uint8_t *copy_at(int by_command, uintptr_t lo, uintptr_t hi) {
    size_t n;
    uint8_t *r = recording(2, &n), *c = cmd_copy_flatten(r, n);
    free(r);
    cmd_copy_add(by_command, lo, hi, c);
    return c;
}

static void cache(void) {
    copy_prefix *a = block_get(300 * KIB);
    printf("cap %llu made %llu\n", (unsigned long long)a->cap, (unsigned long long)block_made);
    block_put(a);
    copy_prefix *b = block_get(256 * KIB);   // 384 KiB kept fits a request of 256 KiB (up to 1.5x)
    printf("reused %d hits %llu kept %d\n", b == a, (unsigned long long)block_hits, nblocks);
    block_put(b);
    copy_prefix *c = block_get(800 * KIB);   // 384 KiB is too small
    printf("too small reused %d made %llu\n", c == a, (unsigned long long)block_made);
    copy_prefix *d = block_get(256 * KIB);
    block_put(c);
    block_put(d);
    copy_prefix *e = block_get(260 * KIB);   // both kept fit only... 384 KiB yes, ~960 KiB no (over 1.5x)
    printf("fit %llu\n", (unsigned long long)e->cap);
    block_put(e);
    copy_prefix *f = block_get(700 * KIB);   // the 960 KiB one; the 384 KiB one is too small
    printf("fit %llu\n", (unsigned long long)f->cap);
    copy_prefix *s = block_get(100 * KIB);
    printf("small cap %llu\n", (unsigned long long)s->cap);
    block_put(s);
    printf("kept %d\n", nblocks);
}

static void pick(void) {   // kept 448 KiB (older) and 384 KiB: a 300 KiB request takes the smaller
    copy_prefix *x = block_get(350 * KIB), *y = block_get(300 * KIB);
    block_put(x);
    block_put(y);
    copy_prefix *z = block_get(300 * KIB);
    printf("smaller %d\n", z == y);
    copy_prefix *w = block_get(256 * KIB);   // 448 KiB is more than half again 256 KiB: a new block
    printf("new %d made %llu\n", w != x, (unsigned long long)block_made);
}

static void bounds(void) {
    copy_prefix *v[30];
    for (int i = 0; i < 30; i++) v[i] = block_get(256 * KIB + (size_t)i * 64 * KIB);   // 30 distinct sizes
    for (int i = 0; i < 30; i++) block_put(v[i]);
    printf("kept %d bytes %llu oldest %llu\n", nblocks, (unsigned long long)block_bytes,
           (unsigned long long)blocks[0]->cap);
}

static void bytes(void) {   // 3 blocks of ~34 MiB: two would pass 64 MiB, so each one kept sends the older away
    copy_prefix *big[3];
    for (int i = 0; i < 3; i++) big[i] = block_get(30 * MIB);
    for (int i = 0; i < 3; i++) block_put(big[i]);
    printf("kept %d newest %d bytes %llu\n", nblocks, blocks[0] == big[2], (unsigned long long)block_bytes);
}

static void release(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100), *b = copy_at(0, 0x30000, 0x50000), *c = copy_at(1, 0x10000, 0x10100);
    printf("live %d %d %d n %llu\n", nvn_handle_live((uintptr_t)a), nvn_handle_live((uintptr_t)b),
           nvn_handle_live((uintptr_t)c), (unsigned long long)ncopies);
    cmd_copies_release(0, 0x10100, 0x30000);   // touches neither a (ends at 0x10100) nor b (starts at 0x30000)
    printf("live %d %d %d\n", nvn_handle_live((uintptr_t)a), nvn_handle_live((uintptr_t)b), nvn_handle_live((uintptr_t)c));
    cmd_copies_release(0, 0x100ff, 0x10101);   // a, one byte in; not c, keyed by command memory
    printf("live %d %d %d\n", nvn_handle_live((uintptr_t)a), nvn_handle_live((uintptr_t)b), nvn_handle_live((uintptr_t)c));
    cmd_copies_release(0, 0x2ff00, 0x30001);   // b, from a range that starts a page before it
    printf("live %d %d %d\n", nvn_handle_live((uintptr_t)a), nvn_handle_live((uintptr_t)b), nvn_handle_live((uintptr_t)c));
    cmd_copies_release(1, 0x10000, 0x20000);
    printf("live %d %d %d n %llu bytes %llu\n", nvn_handle_live((uintptr_t)a), nvn_handle_live((uintptr_t)b),
           nvn_handle_live((uintptr_t)c), (unsigned long long)ncopies, (unsigned long long)copy_bytes);
}

static void zombies_(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100), *b = copy_at(0, 0x20000, 0x20100);
    uint64_t now = cmd_submit_next();   // 1
    cmd_copy_touch((uintptr_t)a, now, "t");
    cmd_copy_touch((uintptr_t)b, now, "t");
    replayed_now = 0;
    cmd_copies_release(0, 0x10000, 0x10100);   // submit 1 still queued: kept
    printf("zombies %u live %d\n", nzombies, nvn_handle_live((uintptr_t)a));
    cmd_copies_release(0, 0x50000, 0x50100);   // a sweep before submit 1 is replayed frees nothing
    printf("zombies %u\n", nzombies);
    replayed_now = 1;
    cmd_copies_release(0, 0x50000, 0x50100);   // now it goes
    printf("zombies %u\n", nzombies);
    cmd_copies_release(0, 0x20000, 0x20100);   // b: its last use already replayed, freed at once
    printf("zombies %u\n", nzombies);
}

static void clones(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100);
    uint64_t h = (uintptr_t)a, out;
    replayed_now = 0;
    cmd_copies_claim_async(&h, &out, 1, 1);
    printf("first %d clones %llu\n", out == h, (unsigned long long)n_clones);
    cmd_copies_claim_async(&h, &out, 1, 1);   // the same submit again: no clone
    printf("same %d clones %llu\n", out == h, (unsigned long long)n_clones);
    cmd_copies_claim_async(&h, &out, 1, 2);   // submit 1 still queued, deferred binds unknown: a clone
    printf("queued %d clones %llu zombies %u same bytes %d\n", out == h, (unsigned long long)n_clones, nzombies,
           !memcmp((uint8_t *)(uintptr_t)out, a, nvn_copy_size(h)) && nvn_copy_size(out) == nvn_copy_size(h));
    cmd_copy_set_deferred(h, 0);   // holds none: shared
    cmd_copies_claim_async(&h, &out, 1, 3);
    printf("no deferred %d clones %llu\n", out == h, (unsigned long long)n_clones);
    replayed_now = 3;
    cmd_copy_set_deferred(h, 1);
    cmd_copies_claim_async(&h, &out, 1, 4);   // everything replayed
    printf("replayed %d clones %llu zombies %u\n", out == h, (unsigned long long)n_clones, nzombies);
    uint64_t gone = h + 8;
    cmd_copies_claim_async(&gone, &out, 1, 5);
}

static void records(const char *what) {
    size_t n;
    uint8_t *r = recording(3, &n);
    op_hdr *d = (op_hdr *)(void *)(r + 8);
    if (!strcmp(what, "jump")) d->op = OP_JUMP;
    if (!strcmp(what, "call")) d->op = OP_CALL;
    if (!strcmp(what, "odd")) d->size = 12;
    if (!strcmp(what, "unknown")) d->op = OP_COUNT_;
    if (!strcmp(what, "nobegin")) ((op_hdr *)(void *)r)->op = OP_DRAW;
    if (!strcmp(what, "short")) n -= 8;   // the end record cut off
    if (!strcmp(what, "tail")) {           // bytes after OP_END
        r = realloc(r, n + 16);
        memset(r + n, 0, 16);
        n += 16;
    }
    uint8_t *c = cmd_copy_flatten(r, n);
    printf("ok %zu %d\n", (size_t)nvn_copy_size((uintptr_t)c), !memcmp(c, r, n));
}

static void handover(void) {
    printf("takes %d %d\n", cmd_copy_takes(256 * KIB), cmd_copy_takes(256 * KIB - 8));
    size_t got;
    uint8_t *seg = cmd_seg_resize(NULL, 0, 300 * KIB, &got), *r;
    size_t n;
    r = recording(5, &n);
    memcpy(seg, r, n);
    seg = cmd_seg_resize(seg, n, 600 * KIB, &got);   // grown: the records move with it
    uint8_t *c = cmd_copy_take(seg, n);
    printf("same %d size %zu records %d room %d\n", c == seg, (size_t)nvn_copy_size((uintptr_t)c), !memcmp(c, r, n),
           got >= 600 * KIB);
}

static void stream(void) {
    uint8_t *ops = nvn_stream_alloc(32);
    memset(ops, 0x5a, 32);
    uint64_t h = nvn_stream_commit(ops, 32);
    const op_hdr *b = (const op_hdr *)(uintptr_t)h, *e = (const op_hdr *)(uintptr_t)(h + 40);
    printf("begin %u %u end %u %u size %llu zombies %u\n", b->op, b->size, e->op, e->size,
           (unsigned long long)nvn_copy_size(h), nzombies);
    replayed_now = nsubmits;
    cmd_copies_release(0, 0x90000, 0x90100);
    printf("zombies %u\n", nzombies);
}

static void empty_maps(void) {
    copy_lock.excl_n = 0;
    copy_lock.shared_n = 0;
    replayed_calls = 0;
    cmd_copies_release(1, 0x10000, 0x20000);
    cmd_copies_release(0, 0x10000, 0x20000);
    cmd_copies_release(0, 0x20000, 0x10000);
    cmd_copies_release(0, 0x10000, 0x10000);
    printf("excl %llu shared %llu replayed %llu\n", (unsigned long long)copy_lock.excl_n,
           (unsigned long long)copy_lock.shared_n, (unsigned long long)replayed_calls);
}

static void non_overlap(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100);
    uint8_t *b = copy_at(0, 0x30000, 0x30100);
    copy_lock.excl_n = 0;
    copy_lock.shared_n = 0;
    replayed_calls = 0;
    cmd_copies_release(0, 0x10100, 0x10200);   // same page 1, disjoint range
    cmd_copies_release(0, 0x20000, 0x21000);   // empty page 2
    printf("excl %llu shared %llu replayed %llu\n", (unsigned long long)copy_lock.excl_n,
           (unsigned long long)copy_lock.shared_n, (unsigned long long)replayed_calls);

    copy_lock.excl_n = 0;
    copy_lock.shared_n = 0;
    replayed_calls = 0;
    cmd_copies_release(1, 0x10000, 0x40000);   // cmd_pages still empty
    printf("cmd_empty excl %llu shared %llu replayed %llu\n", (unsigned long long)copy_lock.excl_n,
           (unsigned long long)copy_lock.shared_n, (unsigned long long)replayed_calls);

    int la = nvn_handle_live((uintptr_t)a);
    int lb = nvn_handle_live((uintptr_t)b);
    printf("live %d %d n %llu\n", la, lb, (unsigned long long)ncopies);
}

static void skip_zombies(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100);
    (void)copy_at(0, 0x40000, 0x40100);
    cmd_copy_touch((uintptr_t)a, 2, "t");
    replayed_now = 0;
    cmd_copies_release(0, 0x10000, 0x10100);   // zombie with used_at = 2; live copy stays at 0x40000

    copy_lock.excl_n = 0;
    copy_lock.shared_n = 0;
    replayed_calls = 0;
    cmd_copies_release(0, 0x50000, 0x50100);
    cmd_copies_release(0, 0x50000, 0x50100);
    replayed_now = 1;
    cmd_copies_release(0, 0x50000, 0x50100);
    printf("before excl %llu shared %llu replayed %llu nzombies %u\n",
           (unsigned long long)copy_lock.excl_n, (unsigned long long)copy_lock.shared_n,
           (unsigned long long)replayed_calls, nzombies);

    replayed_now = 2;
    cmd_copies_release(0, 0x50000, 0x50100);
    printf("swept excl %llu shared %llu replayed %llu nzombies %u\n",
           (unsigned long long)copy_lock.excl_n, (unsigned long long)copy_lock.shared_n,
           (unsigned long long)replayed_calls, nzombies);

    cmd_copies_release(0, 0x50000, 0x50100);
    printf("after excl %llu shared %llu replayed %llu nzombies %u\n",
           (unsigned long long)copy_lock.excl_n, (unsigned long long)copy_lock.shared_n,
           (unsigned long long)replayed_calls, nzombies);
}

static void zombies_keep(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100);
    cmd_copy_touch((uintptr_t)a, 1, "t");
    replayed_now = 0;
    cmd_copies_release(0, 0x10000, 0x10100);   // copy_pages now empty, zombie used_at = 1

    copy_lock.excl_n = 0;
    copy_lock.shared_n = 0;
    replayed_calls = 0;
    replayed_now = 0;
    cmd_copies_release(0, 0x50000, 0x50100);
    replayed_now = 2;
    cmd_copies_release(0, 0x50000, 0x50100);
    printf("keep_before excl %llu shared %llu nzombies %u\n",
           (unsigned long long)copy_lock.excl_n, (unsigned long long)copy_lock.shared_n, nzombies);

    replayed_now = 3;
    cmd_copies_release(0, 0x50000, 0x50100);
    printf("keep_after excl %llu shared %llu nzombies %u\n",
           (unsigned long long)copy_lock.excl_n, (unsigned long long)copy_lock.shared_n, nzombies);
}

static void deferred_test(void) {
    // 1. Small copies + empty copy_bucket cleanup
    (void)copy_at(0, 0x10000, 0x10100);
    (void)copy_at(0, 0x10200, 0x10300);
    free_under_copy = 0;
    block_lock_under_copy = 0;
    check_no_block_lock_under_copy_lock = 1;
    cmd_copies_release(0, 0x10000, 0x11000);
    check_no_block_lock_under_copy_lock = 0;
    printf("small free_under %llu blk_under %llu ncopies %llu\n",
           (unsigned long long)free_under_copy, (unsigned long long)block_lock_under_copy,
           (unsigned long long)ncopies);

    // 2. Large copies (>= 256 KiB): block_put into blocks[] + eviction past BLOCK_N (24)
    for (int i = 0; i < BLOCK_N + 2; i++) {
        size_t n;
        uint8_t *r = recording(16384 + i * 8, &n);
        uint8_t *c = cmd_copy_flatten(r, n);
        free(r);
        uintptr_t lo = 0x200000u + (uintptr_t)i * 0x10000u;
        cmd_copy_add(0, lo, lo + 0x100u, c);
    }
    free_under_copy = 0;
    block_lock_under_copy = 0;
    block_lock.excl_n = 0;
    check_no_block_lock_under_copy_lock = 1;
    cmd_copies_release(0, 0x200000u, 0x200000u + (uintptr_t)(BLOCK_N + 2) * 0x10000u);
    check_no_block_lock_under_copy_lock = 0;
    printf("large free_under %llu blk_under %llu blk_excl %llu nblocks %d ncopies %llu\n",
           (unsigned long long)free_under_copy, (unsigned long long)block_lock_under_copy,
           (unsigned long long)block_lock.excl_n, nblocks, (unsigned long long)ncopies);

    // 3. cmd_copies_claim_async zombie sweep of a large copy
    size_t nl;
    uint8_t *rl = recording(16384, &nl);
    uint8_t *la = cmd_copy_flatten(rl, nl);
    free(rl);
    cmd_copy_add(0, 0x30000, 0x30100, la);
    uint64_t sub1 = cmd_submit_next();
    cmd_copy_touch((uintptr_t)la, sub1, "t");
    replayed_now = 0;
    cmd_copies_release(0, 0x30000, 0x30100);

    uint8_t *lb = copy_at(0, 0x40000, 0x40100);
    uint64_t hb = (uintptr_t)lb, out = 0;
    replayed_now = sub1;
    free_under_copy = 0;
    block_lock_under_copy = 0;
    block_lock.excl_n = 0;
    check_no_block_lock_under_copy_lock = 1;
    cmd_copies_claim_async(&hb, &out, 1, sub1 + 1);
    check_no_block_lock_under_copy_lock = 0;
    printf("claim free_under %llu blk_under %llu blk_excl %llu nzombies %u\n",
           (unsigned long long)free_under_copy, (unsigned long long)block_lock_under_copy,
           (unsigned long long)block_lock.excl_n, nzombies);
    cmd_copies_release(0, 0x40000, 0x40100);
    replayed_now = sub1 + 1;
    cmd_copies_release(0, 0x50000, 0x50100);

    // 4. Spill past DEFER_INLINE (64) in a single cmd_copies_release
    for (int i = 0; i < 80; i++) {
        uintptr_t lo = 0x500000u + (uintptr_t)i * 0x10000u;
        (void)copy_at(0, lo, lo + 0x100u);
    }
    free_under_copy = 0;
    block_lock_under_copy = 0;
    check_no_block_lock_under_copy_lock = 1;
    cmd_copies_release(0, 0x500000u, 0x500000u + 80u * 0x10000u);
    check_no_block_lock_under_copy_lock = 0;
    printf("spill free_under %llu blk_under %llu ncopies %llu copy_bytes %llu\n",
           (unsigned long long)free_under_copy, (unsigned long long)block_lock_under_copy,
           (unsigned long long)ncopies, (unsigned long long)copy_bytes);
}

static void copy_check_test(void) {
    size_t n1, n2;
    uint8_t *r1 = recording(16384, &n1);
    uint8_t *a = cmd_copy_flatten(r1, n1);
    free(r1);
    cmd_copy_add(0, 0x10000, 0x10100, a);

    uint8_t *r2 = recording(2, &n2);
    uint8_t *b = cmd_copy_flatten(r2, n2);
    free(r2);
    cmd_copy_add(0, 0x20000, 0x20100, b);
    uint64_t sub1 = cmd_submit_next();
    cmd_copy_touch((uintptr_t)b, sub1, "t");

    free_under_copy = 0;
    block_lock_under_copy = 0;
    check_no_block_lock_under_copy_lock = 1;
    replayed_now = 0;
    cmd_copies_release(0, 0x10000, 0x10100);   // who == 1
    cmd_copies_release(0, 0x20000, 0x20100);   // queued -> zombie
    replayed_now = 1;
    cmd_copies_release(0, 0x30000, 0x30100);   // who == 0
    check_no_block_lock_under_copy_lock = 0;

    int ptr_a = chk[0].pf == (copy_prefix *)(void *)a - 1;
    int ptr_b = chk[1].pf == (copy_prefix *)(void *)b - 1;
    int a_zero = ptr_a ? 1 : -1;
    if (ptr_a) {
        for (size_t i = 0; i < n1; i++) {
            if (a[i] != 0) { a_zero = 0; break; }
        }
    }
    int b_zero = ptr_b ? 1 : -1;
    if (ptr_b) {
        for (size_t i = 0; i < n2; i++) {
            if (b[i] != 0) { b_zero = 0; break; }
        }
    }
    printf("partA zero %d %d ptrs %d %d nblocks %d free_under %llu blk_under %llu chk0 %d %llu %llu %llu chk1 %d %llu %llu %llu\n",
           a_zero, b_zero, ptr_a, ptr_b, nblocks, (unsigned long long)free_under_copy,
           (unsigned long long)block_lock_under_copy, chk[0].who, (unsigned long long)chk[0].bytes,
           (unsigned long long)chk[0].used_at, (unsigned long long)chk[0].replayed, chk[1].who,
           (unsigned long long)chk[1].bytes, (unsigned long long)chk[1].used_at,
           (unsigned long long)chk[1].replayed);

    log_on = 1;
    nvn_copy_explain(a + 16);
    nvn_copy_explain(b + 8);
    log_on = 0;

    free_under_copy = 0;
    block_lock_under_copy = 0;
    check_no_block_lock_under_copy_lock = 1;
    for (uint32_t i = 0; i < CHK_RING + 10; i++) {
        uintptr_t lo = 0x100000u + (uintptr_t)i * 0x10000u;
        (void)copy_at(0, lo, lo + 0x100u);
        cmd_copies_release(0, lo, lo + 0x100u);
    }
    check_no_block_lock_under_copy_lock = 0;
    printf("partB free_under %llu blk_under %llu ncopies %llu nzombies %u\n",
           (unsigned long long)free_under_copy, (unsigned long long)block_lock_under_copy,
           (unsigned long long)ncopies, nzombies);
}

static void def_offs_test(void) {
    // Empty side-list: valid, count 0, no heap allocation
    uint8_t *a = copy_at(0, 0x10000, 0x10100);
    const uint32_t *offs = (const uint32_t *)0x1;
    uint32_t n = 99;
    int v0 = cmd_copy_def_list((uintptr_t)a, &offs, &n);
    cmd_copy_set_def_offs(a, NULL, 0);
    int v1 = cmd_copy_def_list((uintptr_t)a, &offs, &n);
    printf("empty v0 %d v1 %d n %u ptr %d\n", v0, v1, n, offs == NULL);

    // Non-empty side-list: clone duplicates def_offs cleanly, release frees outside copy_lock
    uint8_t *b = copy_at(0, 0x20000, 0x20100);
    uint32_t src_offs[3] = {8, 40, 88};
    cmd_copy_set_def_offs(b, src_offs, 3);
    int vb = cmd_copy_def_list((uintptr_t)b, &offs, &n);
    printf("nonempty v %d n %u vals %u %u %u\n", vb, n, offs[0], offs[1], offs[2]);

    uint64_t hb = (uintptr_t)b, out1 = 0, out2 = 0;
    replayed_now = 0;
    cmd_copies_claim_async(&hb, &out1, 1, 1);
    cmd_copies_claim_async(&hb, &out2, 1, 2);   // queued -> clone
    const uint32_t *coffs = NULL;
    uint32_t cn = 0;
    int vc = cmd_copy_def_list(out2, &coffs, &cn);
    printf("clone diff %d v %d n %u vals %u %u %u distinct_buf %d\n",
           out2 != hb, vc, cn, coffs[0], coffs[1], coffs[2], coffs != offs);

    free_under_copy = 0;
    block_lock_under_copy = 0;
    check_no_block_lock_under_copy_lock = 1;
    replayed_now = 2;
    cmd_copies_release(0, 0x10000, 0x30000);   // frees a, b, and clone zombie + their def_offs
    check_no_block_lock_under_copy_lock = 0;
    printf("freed free_under %llu blk_under %llu ncopies %llu nzombies %u\n",
           (unsigned long long)free_under_copy, (unsigned long long)block_lock_under_copy,
           (unsigned long long)ncopies, nzombies);
}

static void hmap64_test(void) {
    nvn_hmap64 m;
    nvn_hm64_init(&m);
    int ok = (nvn_hm64_get(&m, 42) == NULL && nvn_hm64_del(&m, 42) == NULL);
    // Insert 200 entries (forces multiple grows past initial 64)
    for (uint64_t i = 1; i <= 200; i++) {
        uint64_t k = i * 0x100000001ull;
        if (nvn_hm64_put(&m, k, (void *)(uintptr_t)(i + 1000)) != NULL) ok = 0;
    }
    // Overwrite one key and verify old value returned
    void *old = nvn_hm64_put(&m, 7 * 0x100000001ull, (void *)(uintptr_t)9999);
    if (old != (void *)(uintptr_t)1007 || nvn_hm64_get(&m, 7 * 0x100000001ull) != (void *)(uintptr_t)9999) ok = 0;
    // Delete odd entries (exercises backward-shift on probe chains) and verify even entries remain
    for (uint64_t i = 1; i <= 200; i += 2) {
        uint64_t k = i * 0x100000001ull;
        void *exp = (void *)(uintptr_t)(i == 7 ? 9999 : i + 1000);
        if (nvn_hm64_del(&m, k) != exp) ok = 0;
        if (nvn_hm64_get(&m, k) != NULL) ok = 0;
    }
    for (uint64_t i = 2; i <= 200; i += 2) {
        uint64_t k = i * 0x100000001ull;
        if (nvn_hm64_get(&m, k) != (void *)(uintptr_t)(i + 1000)) ok = 0;
    }
    uint32_t n_mid = m.n;
    nvn_hm64_clear(&m, NULL);
    if (m.n != 0 || nvn_hm64_get(&m, 2 * 0x100000001ull) != NULL) ok = 0;
    free(m.slots);
    printf("hmap64 ok %d mid %u end %u\n", ok, n_mid, m.n);
}

static void touch_batch(void) {
    uint8_t *a = copy_at(0, 0x10000, 0x10100), *b = copy_at(0, 0x20000, 0x20100);
    uint64_t hs[2] = {(uintptr_t)a, (uintptr_t)b}, bs[2] = {0};
    uint64_t now = cmd_submit_next();
    copy_lock.shared_n = 0;
    cmd_copy_touch_batch(hs, 2, now, "tb", bs);
    uint64_t shared1 = copy_lock.shared_n;
    cmd_copy_touch_batch(hs, 2, now, "tb", NULL);   // same now: skips store, still valid
    printf("shared %llu sizes %llu %llu used %llu %llu\n", (unsigned long long)shared1,
           (unsigned long long)bs[0], (unsigned long long)bs[1],
           (unsigned long long)((copy_prefix *)(void *)a - 1)->used_at,
           (unsigned long long)((copy_prefix *)(void *)b - 1)->used_at);
}

int main(int argc, char **argv) {
    if (argc > 2) knob_cache = atoi(argv[2]);
    if (argc > 3) knob_handover = atoi(argv[3]);
    const char *w = argv[1];
    if (!strcmp(w, "cache")) cache();
    else if (!strcmp(w, "touch_batch")) touch_batch();
    else if (!strcmp(w, "bounds")) bounds();
    else if (!strcmp(w, "bytes")) bytes();
    else if (!strcmp(w, "pick")) pick();
    else if (!strcmp(w, "release")) release();
    else if (!strcmp(w, "zombies")) zombies_();
    else if (!strcmp(w, "clones")) clones();
    else if (!strcmp(w, "handover")) handover();
    else if (!strcmp(w, "stream")) stream();
    else if (!strcmp(w, "empty_maps")) empty_maps();
    else if (!strcmp(w, "non_overlap")) non_overlap();
    else if (!strcmp(w, "skip_zombies")) skip_zombies();
    else if (!strcmp(w, "zombies_keep")) zombies_keep();
    else if (!strcmp(w, "deferred")) deferred_test();
    else if (!strcmp(w, "copy_check")) copy_check_test();
    else if (!strcmp(w, "def_offs")) def_offs_test();
    else if (!strcmp(w, "hmap64")) hmap64_test();
    else records(w);
    return 0;
}
"""

STRESS_HARNESS = r"""
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef SRWLOCK PlatMutex;
#define PLAT_MUTEX_INIT SRWLOCK_INIT
static void plat_mutex_lock(PlatMutex *m) { AcquireSRWLockExclusive(m); }
static void plat_mutex_unlock(PlatMutex *m) { ReleaseSRWLockExclusive(m); }
static void plat_mutex_lock_shared(PlatMutex *m) { AcquireSRWLockShared(m); }
static void plat_mutex_unlock_shared(PlatMutex *m) { ReleaseSRWLockShared(m); }
#else
#include <pthread.h>
typedef pthread_rwlock_t PlatMutex;
#define PLAT_MUTEX_INIT PTHREAD_RWLOCK_INITIALIZER
static void plat_mutex_lock(PlatMutex *m) { pthread_rwlock_wrlock(m); }
static void plat_mutex_unlock(PlatMutex *m) { pthread_rwlock_unlock(m); }
static void plat_mutex_lock_shared(PlatMutex *m) { pthread_rwlock_rdlock(m); }
static void plat_mutex_unlock_shared(PlatMutex *m) { pthread_rwlock_unlock(m); }
#endif

#include "nvn_hmap.h"

static int rt_knob(const char *name, const char *def) {
    (void)name;
    (void)def;
    return 1;
}
#define RT_KNOB_ON(mode) ((mode) == 2 ? 0 : (mode) == 3 ? 1 : (mode))
static void rt_log(const char *fmt, ...) { (void)fmt; }
#define NVN_LOG(...) ((void)0)
static void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "fatal: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    abort();
}
static const char *cfg_get(const char *name) { return getenv(name); }
static uint64_t replayed_now = 0;
static uint64_t gfx_replayed_submits(void) {
    return __atomic_load_n(&replayed_now, __ATOMIC_ACQUIRE);
}
static uint64_t cmd_pin_count(void) { return 0; }
typedef struct { int x; } tex_t;
typedef struct { uint32_t op, size; } op_hdr;
enum { OP_END, OP_JUMP, OP_BEGIN, OP_CALL, OP_DRAW, OP_COUNT_ };

#include "copies.inc"

static uint8_t *make_recording(int k, size_t *n) {
    *n = 8 + 16 * (size_t)k + 8;
    uint8_t *p = calloc(1, *n);
    if (!p) abort();
    op_hdr b = {OP_BEGIN, 8}, d = {OP_DRAW, 16}, e = {OP_END, 8};
    memcpy(p, &b, 8);
    for (int i = 0; i < k; i++) memcpy(p + 8 + 16 * i, &d, 8);
    memcpy(p + *n - 8, &e, 8);
    return p;
}

#define N_WORKERS 4
#define WORKER_ITERS 1200
#define SUBMIT_ITERS 400

static void run_worker(int tid) {
    uintptr_t base_t = (uintptr_t)(tid + 1) * (uintptr_t)0x10000000ull;
    char buf[512];
    for (int it = 0; it < WORKER_ITERS; it++) {
        int k = (it % 100 == 0) ? 16384 : 2;
        size_t n;
        uint8_t *r = make_recording(k, &n);
        uint8_t *c = cmd_copy_flatten(r, n);
        free(r);
        int by_cmd = it & 1;
        uintptr_t lo = base_t + (uintptr_t)(it % 16) * 0x10000u;
        uintptr_t hi = lo + 0x100u;
        cmd_copy_add(by_cmd, lo, hi, c);
        uint64_t sub = nvn_submit_count();
        cmd_copy_touch((uintptr_t)c, sub, "worker");
        // Non-overlapping probe on empty page & disjoint offset on same page
        cmd_copies_release(by_cmd, base_t + 0x08000000u, base_t + 0x08010000u);
        cmd_copies_release(by_cmd, lo + 0x200u, lo + 0x400u);
        cmd_copies_release(by_cmd, lo, hi);
        if ((it % 25) == 0) {
            if (nvn_cmd_census(buf, sizeof buf) == 0) abort();
        }
    }
}

static void run_submit(void) {
    uintptr_t base_s = (uintptr_t)0x80000000ull;
    uint64_t handles[4];
    for (int s = 0; s < 4; s++) {
        size_t n;
        uint8_t *r = make_recording(2, &n);
        uint8_t *c = cmd_copy_flatten(r, n);
        free(r);
        uintptr_t lo = base_s + (uintptr_t)s * 0x10000u;
        cmd_copy_add(0, lo, lo + 0x100u, c);
        handles[s] = (uintptr_t)c;
    }
    uint64_t out[4];
    for (int it = 0; it < SUBMIT_ITERS; it++) {
        if ((it % 4) == 0) {
            int slot = (it / 4) % 4;
            uintptr_t lo = base_s + (uintptr_t)slot * 0x10000u;
            cmd_copies_release(0, lo, lo + 0x100u);
            size_t n;
            uint8_t *r = make_recording((it % 40 == 0) ? 16384 : 2, &n);
            uint8_t *c = cmd_copy_flatten(r, n);
            free(r);
            cmd_copy_add(0, lo, lo + 0x100u, c);
            handles[slot] = (uintptr_t)c;
        }
        uint64_t now = cmd_submit_next();
        cmd_copies_claim_async(handles, out, 4, now);
        cmd_copy_set_deferred(handles[it % 4], (it % 3) == 0);
        uint8_t *ops = nvn_stream_alloc(32);
        memset(ops, 0x5a, 32);
        nvn_stream_commit(ops, 32);
        if (now > 3) __atomic_store_n(&replayed_now, now - 3, __ATOMIC_RELEASE);
        cmd_copies_release(0, base_s + 0x08000000u, base_s + 0x08010000u);
    }
}

#ifdef _WIN32
static DWORD WINAPI worker_entry(LPVOID arg) {
    run_worker((int)(intptr_t)arg);
    return 0;
}
static DWORD WINAPI submit_entry(LPVOID arg) {
    (void)arg;
    run_submit();
    return 0;
}
#else
static void *worker_entry(void *arg) {
    run_worker((int)(intptr_t)arg);
    return NULL;
}
static void *submit_entry(void *arg) {
    (void)arg;
    run_submit();
    return NULL;
}
#endif

int main(void) {
#ifdef _WIN32
    HANDLE wt[N_WORKERS], st;
    for (int i = 0; i < N_WORKERS; i++) {
        wt[i] = CreateThread(NULL, 0, worker_entry, (LPVOID)(intptr_t)i, 0, NULL);
        if (!wt[i]) abort();
    }
    st = CreateThread(NULL, 0, submit_entry, NULL, 0, NULL);
    if (!st) abort();
    WaitForMultipleObjects(N_WORKERS, wt, TRUE, INFINITE);
    WaitForSingleObject(st, INFINITE);
    for (int i = 0; i < N_WORKERS; i++) CloseHandle(wt[i]);
    CloseHandle(st);
#else
    pthread_t wt[N_WORKERS], st;
    for (int i = 0; i < N_WORKERS; i++) {
        if (pthread_create(&wt[i], NULL, worker_entry, (void *)(intptr_t)i) != 0) abort();
    }
    if (pthread_create(&st, NULL, submit_entry, NULL) != 0) abort();
    for (int i = 0; i < N_WORKERS; i++) pthread_join(wt[i], NULL);
    pthread_join(st, NULL);
#endif

    uint64_t final_rep = cmd_submit_next() + 10;
    __atomic_store_n(&replayed_now, final_rep, __ATOMIC_RELEASE);
    for (int i = 0; i < N_WORKERS; i++) {
        uintptr_t base_t = (uintptr_t)(i + 1) * (uintptr_t)0x10000000ull;
        cmd_copies_release(0, base_t, base_t + 0x100000u);
        cmd_copies_release(1, base_t, base_t + 0x100000u);
    }
    cmd_copies_release(0, (uintptr_t)0x80000000ull, (uintptr_t)0x80100000ull);
    cmd_copies_release(0, (uintptr_t)0x90000000ull, (uintptr_t)0x90010000ull);
    printf("done ncopies %llu bytes %llu zombies %u\n", (unsigned long long)ncopies,
           (unsigned long long)copy_bytes, nzombies);
    return 0;
}
"""


def _cut_source() -> tuple[str, str]:
    text = SOURCE.read_text(encoding="utf-8")
    cut = text[text.index("#define COPY_MAGIC") :]  # the whole file after its includes
    hmap = HMAP.read_text(encoding="utf-8")
    return cut, hmap


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut, hmap = _cut_source()
    return srccut.build(
        tmp_path_factory.mktemp("copies"),
        HARNESS,
        {"copies.inc": cut, "nvn_hmap.h": hmap},
        flags=("-std=gnu11", "-Wall", "-Werror"),
    )


@pytest.fixture(scope="module")
def stress_exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut, hmap = _cut_source()
    flags = ("-std=gnu11", "-O1", "-Wall", "-Werror") if os.name == "nt" else (
        "-std=gnu11", "-O1", "-Wall", "-Werror", "-pthread"
    )
    return srccut.build(
        tmp_path_factory.mktemp("copies_stress"),
        STRESS_HARNESS,
        {"copies.inc": cut, "nvn_hmap.h": hmap},
        name="stress",
        flags=flags,
    )


def run(exe: Path, *args: str) -> list[str]:
    r = srccut.run(exe, *args)
    assert r.returncode in (0, 3), r.stderr
    return r.stdout.splitlines()


def run_env(exe: Path, overrides: dict[str, str] | None, *args: str) -> list[str]:
    env = os.environ.copy()
    for k in ("MKW_COPY_KEEP", "MKW_COPY_CHECK", "MKW_COPY_CACHE", "MKW_REC_HANDOVER", "MKW_CHECK_RECORDS"):
        env.pop(k, None)
    if overrides:
        env.update(overrides)
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode in (0, 3), r.stderr
    return r.stdout.splitlines()


def test_cache_gives_a_kept_block_to_a_request_it_fits(exe: Path) -> None:
    assert run(exe, "cache") == [
        "cap 393216 made 1",  # 300 KiB and an eighth, in 64 KiB steps
        "reused 1 hits 1 kept 0",
        "too small reused 0 made 2",
        "fit 393216",  # the smallest that fits: 384 KiB, not 960 KiB
        "fit 983040",
        "small cap 0",  # under 256 KiB: the allocator's, not kept
        "kept 1",
    ]


def test_cache_takes_the_smallest_block_that_fits(exe: Path) -> None:
    assert run(exe, "pick") == ["smaller 1", "new 1 made 3"]


def test_cache_off_keeps_nothing(exe: Path) -> None:
    out = run(exe, "cache", "0")
    # hits and kept, not the address: the allocator may give the block it was just given back (Windows' heap does)
    assert out[0] == "cap 0 made 0" and out[1].endswith(" hits 0 kept 0")


def cap(kib: int) -> int:
    """block_get's room for a request of kib KiB: an eighth more, in 64 KiB steps."""
    return (kib * 1024 * 9 // 8 + 0xFFFF) & ~0xFFFF


def test_cache_keeps_24_blocks_the_oldest_going_first(exe: Path) -> None:
    caps = [cap(256 + i * 64) for i in range(30)]
    assert run(exe, "bounds") == [f"kept 24 bytes {sum(caps[6:])} oldest {caps[6]}"]


def test_cache_keeps_at_most_64_mib(exe: Path) -> None:
    assert run(exe, "bytes") == [f"kept 1 newest 1 bytes {cap(30 * 1024)}"]


def test_release_by_overlap_and_by_the_right_index(exe: Path) -> None:
    assert run(exe, "release") == [
        "live 1 1 1 n 3",
        "live 1 1 1",
        "live 0 1 1",  # #961: the copy keyed by command memory stays
        "live 0 0 1",
        "live 0 0 0 n 0 bytes 0",
    ]


def test_a_copy_still_queued_waits_for_the_replay(exe: Path) -> None:
    assert run(exe, "zombies") == ["zombies 1 live 0", "zombies 1", "zombies 0", "zombies 0"]


def test_a_copy_an_earlier_submit_reads_is_cloned(exe: Path) -> None:
    out = run(exe, "clones")
    assert out[-1].endswith("is not a live recording (released or never recorded)")  # a handle never recorded
    assert out[:-1] + ["fatal"] == [
        "first 1 clones 0",
        "same 1 clones 0",
        "queued 0 clones 1 zombies 1 same bytes 1",
        "no deferred 1 clones 1",
        "replayed 1 clones 1 zombies 0",
        "fatal",
    ]


@pytest.mark.parametrize("bad", ["jump", "call", "odd", "unknown", "nobegin", "short", "tail"])
def test_a_corrupt_recording_stops_at_its_copy(exe: Path, bad: str) -> None:
    out = run_env(exe, None, bad)
    assert len(out) == 1 and out[0].startswith("fatal: nvn: "), out


def test_def_offs_attach_clone_and_deferred_free(exe: Path) -> None:
    assert run_env(exe, None, "def_offs") == [
        "empty v0 0 v1 1 n 0 ptr 1",
        "nonempty v 1 n 3 vals 8 40 88",
        "clone diff 1 v 1 n 3 vals 8 40 88 distinct_buf 1",
        "freed free_under 0 blk_under 0 ncopies 0 nzombies 0",
    ]


def test_hmap64_insert_grow_delete_and_clear(exe: Path) -> None:
    assert run_env(exe, None, "hmap64") == ["hmap64 ok 1 mid 100 end 0"]


def test_a_good_recording_is_copied_whole(exe: Path) -> None:
    assert run(exe, "good") == ["ok 64 1"]


def test_handover_takes_large_buffers_with_the_cache_on(exe: Path) -> None:
    assert run(exe, "handover") == ["takes 1 0", "same 1 size 96 records 1 room 1"]
    assert run(exe, "handover", "0")[0] == "takes 0 0"  # no cache, no handover
    assert run(exe, "handover", "1", "0")[0] == "takes 0 0"


def test_a_stream_is_framed_and_freed_once_replayed(exe: Path) -> None:
    assert run(exe, "stream") == ["begin 2 8 end 0 8 size 48 zombies 1", "zombies 0"]


def test_release_empty_maps_skips_locks_and_replayed_query(exe: Path) -> None:
    assert run_env(exe, None, "empty_maps") == ["excl 0 shared 0 replayed 0"]


def test_release_non_overlapping_range_uses_shared_lock_only(exe: Path) -> None:
    assert run_env(exe, None, "non_overlap") == [
        "excl 0 shared 2 replayed 0",
        "cmd_empty excl 0 shared 0 replayed 0",
        "live 1 1 n 2",
    ]


def test_redundant_zombie_sweep_skipped_until_replayed_advances(exe: Path) -> None:
    assert run_env(exe, None, "skip_zombies") == [
        "before excl 0 shared 3 replayed 3 nzombies 1",
        "swept excl 1 shared 4 replayed 4 nzombies 0",
        "after excl 1 shared 5 replayed 4 nzombies 0",
    ]
    assert run_env(exe, {"MKW_COPY_KEEP": "2"}, "zombies_keep") == [
        "keep_before excl 0 shared 0 nzombies 1",
        "keep_after excl 1 shared 0 nzombies 0",
    ]


def test_deferred_free_and_block_put_outside_copy_lock(exe: Path) -> None:
    assert run_env(exe, None, "deferred") == [
        "small free_under 0 blk_under 0 ncopies 0",
        "large free_under 0 blk_under 0 blk_excl 26 nblocks 24 ncopies 0",
        "claim free_under 0 blk_under 0 blk_excl 1 nzombies 0",
        "spill free_under 0 blk_under 0 ncopies 0 copy_bytes 0",
    ]


def test_copy_check_safe_with_deferred_frees(exe: Path) -> None:
    out = run_env(exe, {"MKW_COPY_CHECK": "1"}, "copy_check")
    bytes_a = 8 + 16 * 16384 + 8
    bytes_b = 8 + 16 * 2 + 8
    assert out[0] == (
        f"partA zero 1 1 ptrs 1 1 nblocks 0 free_under 0 blk_under 0 "
        f"chk0 1 {bytes_a} 0 0 chk1 0 {bytes_b} 1 1"
    )
    assert "16 bytes into a command copy of " in out[1]
    assert f"{bytes_a} bytes freed by a release with no use pending" in out[1]
    assert "last used by submit 0, the replay had done 0 then and 1 now" in out[1]
    assert "8 bytes into a command copy of " in out[2]
    assert f"{bytes_b} bytes freed by the sweep of released copies" in out[2]
    assert "last used by submit 1, the replay had done 1 then and 1 now" in out[2]
    assert out[3] == "partB free_under 0 blk_under 0 ncopies 0 nzombies 0"


def test_concurrent_copy_lock_stress(stress_exe: Path) -> None:
    for overrides in (None, {"MKW_COPY_CHECK": "1"}):
        out = run_env(stress_exe, overrides)
        assert out == ["done ncopies 0 bytes 0 zombies 0"]


def test_cmd_copy_touch_batch_uses_single_shared_lock(exe: Path) -> None:
    assert run_env(exe, None, "touch_batch") == ["shared 1 sizes 48 48 used 1 1"]
