"""The boot prewarm's crash mark (prewarm_mark in runtime/gfx/vk/pipe/vk_pipe_keys.c), cut from the real source and
run on real files: a start that dies while the prewarm builds pipelines leaves `<keys>.prewarm` naming the GPU and
driver and counting the deaths in a row; the prewarm is skipped from the second (#983: with one, a Steam Deck closed
from outside during its first prewarm skipped it in 25 of the next 36 starts). A mark from before the count is one
death, and another GPU or driver starts over. A skip lasts until the port's next version, which tries once (#1217:
the skip was for ever, about 40 % of the AMD Windows logs drew with pipelines built in the race).

Usage: uv run pytest tests/runtime/gfx/vk/pipe/test_vk_pipe_keys.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/pipe/vk_pipe_keys.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t vendorID, deviceID, driverVersion; char deviceName[256]; } VkPhysicalDeviceProperties;
typedef struct { VkPhysicalDeviceProperties props; } VkCtx;
static VkCtx ctx = {{0x1002, 0x163f, 5, "AMD Custom GPU 0405 (RADV VANGOGH)"}};
static VkCtx *vk_ctx(void) { return &ctx; }
static struct { char path[512]; uint32_t built, failed, promoted, left; int loading; } K;
static char rt_port_version[64] = "0.1.26";
static void rt_log(const char *fmt, ...) { (void)fmt; }
static void *plat_file_read(const char *path, uint64_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b = malloc(4096);
    *n = fread(b, 1, 4096, f);
    fclose(f);
    return b;
}
static int plat_file_write_atomic(const char *path, const void *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fwrite(buf, 1, n, f);
    return fclose(f) == 0;
}
static int plat_file_delete(const char *path) { return remove(path) == 0; }

typedef enum { VK_PREWARM_IDLE = 0, VK_PREWARM_LOADING, VK_PREWARM_PAIRS, VK_PREWARM_KEYS } VkPrewarmPhase;
typedef struct { VkPrewarmPhase phase; uint32_t done, total; } VkPrewarmProgress;

typedef int PlatMutex;
#define PLAT_MUTEX_INIT 0
static void plat_mutex_lock(PlatMutex *m) { if (*m) abort(); *m = 1; }
static void plat_mutex_unlock(PlatMutex *m) { if (!*m) abort(); *m = 0; }

#include "progress.inc"
#include "mark.inc"

static void prebuild_report(void) {}
static void complete(int pool, int pipe) {
    struct Job { int demanded, prebuild; } job = {0, 1}, *j = &job;
    if (pool) {
#include "pool.inc"
    } else {
#include "warm.inc"
    }
}

int main(int argc, char **argv) {   // KEYS_PATH [DRIVER [VERSION]], "--progress", or "--abandon KEYS_PATH ACTIVE"
    if (argc >= 2 && !strcmp(argv[1], "--workers")) {
        VkPrewarmProgress p;
        uint32_t queued = 4;
        K.loading = 1;
        K.left = queued;
        prewarm_progress_set(VK_PREWARM_LOADING, 0, 0);
        complete(1, 1);   // a pool job finished before publication
#include "publish.inc"
        for (int i = 0; i < 4; i++) {
            if (i) complete(i != 2, i != 1);   // a failed pool build, a dedicated worker, then the pool
            vk_pipeline_prewarm_progress(&p);
            printf("%d %u/%u left %u\n", (int)p.phase, p.done, p.total, K.left);
        }
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "--early-close")) {
        snprintf(K.path, sizeof K.path, "%s", argv[2]);
        char mark[600];
        prewarm_progress_set(VK_PREWARM_LOADING, 0, 0);
        vk_pipeline_prewarm_abandon();
        prewarm_mark(mark, sizeof mark);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "--abandon")) {
        snprintf(K.path, sizeof K.path, "%s", argv[2]);
        char mark[600];
        if (!prewarm_mark(mark, sizeof mark)) return 2;
        if (atoi(argv[3])) prewarm_progress_set(VK_PREWARM_PAIRS, 1, 10);
        else prewarm_progress_set(VK_PREWARM_IDLE, 0, 0);
        vk_pipeline_prewarm_abandon();
        printf("done\n");
        return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "--progress")) {
        VkPrewarmProgress p;
        vk_pipeline_prewarm_progress(&p);
        printf("init %d %u/%u\n", (int)p.phase, p.done, p.total);
        prewarm_progress_set(VK_PREWARM_LOADING, 0, 0);
        vk_pipeline_prewarm_progress(&p);
        printf("load %d %u/%u\n", (int)p.phase, p.done, p.total);
        prewarm_progress_set(VK_PREWARM_PAIRS, 0, 2);
        prewarm_progress_inc(VK_PREWARM_PAIRS);
        prewarm_progress_inc(VK_PREWARM_PAIRS);
        prewarm_progress_inc(VK_PREWARM_PAIRS);   // clamped at total
        vk_pipeline_prewarm_progress(&p);
        printf("pairs %d %u/%u\n", (int)p.phase, p.done, p.total);
        prewarm_progress_set(VK_PREWARM_KEYS, 0, 3);
        prewarm_progress_inc(VK_PREWARM_PAIRS);   // stale detached worker from earlier phase: ignored
        prewarm_progress_inc(VK_PREWARM_KEYS);
        vk_pipeline_prewarm_progress(&p);
        printf("keys %d %u/%u\n", (int)p.phase, p.done, p.total);
        prewarm_progress_set(VK_PREWARM_IDLE, 0, 0);
        prewarm_progress_inc(VK_PREWARM_KEYS);    // stale after idle: ignored
        vk_pipeline_prewarm_progress(&p);
        printf("idle %d %u/%u\n", (int)p.phase, p.done, p.total);
        return 0;
    }
    snprintf(K.path, sizeof K.path, "%s", argv[1]);
    if (argc > 2) ctx.props.driverVersion = (uint32_t)atoi(argv[2]);
    if (argc > 3) snprintf(rt_port_version, sizeof rt_port_version, "%s", argv[3]);
    char mark[600];
    printf("%d\n", prewarm_mark(mark, sizeof mark));
    return 0;
}
"""

WHO = "1002:163f AMD Custom GPU 0405 (RADV VANGOGH) driver 5\n"


def died(n: int, build: str = "0.1.26") -> str:
    return f"{WHO}died {n}\nbuild {build}\n"


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    mark = srccut.between(SOURCE, "#define PREWARM_DEATHS", "static void prewarm_unmark(") + srccut.function(
        SOURCE, "void vk_pipeline_prewarm_abandon("
    )
    progress = srccut.between(SOURCE, "#define PW_COUNT_MASK", "static int id_cmp(")
    # Exercise the two actual completion paths with the driver and queue replaced by scripted results.
    pool = srccut.function(SOURCE, "static void pipe_worker(")
    warm = srccut.function(SOURCE, "static void warm_builder(")
    run = srccut.function(SOURCE, "static void prewarm_run(")
    publish = run[run.index("K.loading = 0;") :].split("plat_mutex_unlock", 1)[0]
    cuts = {
        "mark.inc": mark,
        "progress.inc": progress,
        "pool.inc": pool[pool.index("if (j->prebuild) {") :].split("A.low_running", 1)[0],
        "warm.inc": warm[warm.index("K.promoted +=") :].split("if (!--A.inflight)", 1)[0],
        "publish.inc": publish,
    }
    return srccut.build(tmp_path_factory.mktemp("pipe_keys"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def start(exe: Path, keys: Path, *driver: str) -> str:
    r = srccut.run(exe, str(keys), *driver)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_skipped_from_the_second_death(exe: Path, tmp_path: Path) -> None:
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    assert start(exe, keys) == "1" and mark.read_text() == died(1)
    assert start(exe, keys) == "1" and mark.read_text() == died(2)  # one death: tried again (#983)
    assert start(exe, keys) == "0" and mark.read_text() == died(2)  # two in a row: skipped


def test_mark_from_before_the_count_is_one_death(exe: Path, tmp_path: Path) -> None:
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    mark.write_bytes(WHO.encode())
    assert start(exe, keys) == "1" and mark.read_text() == died(2)


def test_another_driver_starts_over(exe: Path, tmp_path: Path) -> None:
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    mark.write_bytes(died(2).encode())  # bytes: Windows' text mode would write \r\n
    assert start(exe, keys, "6") == "1" and mark.read_text().endswith("driver 6\ndied 1\nbuild 0.1.26\n")


def test_a_skip_from_an_older_version_is_tried_once(exe: Path, tmp_path: Path) -> None:
    """#1217: a mark from before the version line (0.1.25 and older) or from another release tries once more."""
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    mark.write_bytes((WHO + "died 2\n").encode())  # as 0.1.25 left it
    assert start(exe, keys, "5", "0.1.26") == "1" and mark.read_text() == died(2)
    assert start(exe, keys, "5", "0.1.26") == "0"  # it died again: skipped for the rest of 0.1.26
    assert start(exe, keys, "5", "0.1.27") == "1" and mark.read_text() == died(2, "0.1.27")


def test_prewarm_progress_phases_clamping_and_stale_worker_guard(exe: Path) -> None:
    """#1166: packed atomic progress tracks phase/done/total, clamps at total, and ignores stale-phase increments."""
    r = srccut.run(exe, "--progress")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "init 0 0/0",
        "load 1 0/0",
        "pairs 2 2/2",
        "keys 3 1/3",
        "idle 0 0/0",
    ]


def test_abandon_removes_mark_while_prewarm_is_active(exe: Path, tmp_path: Path) -> None:
    """#1166: closing the progress window cleanly deletes the crash mark so it does not disable prewarm."""
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    r = srccut.run(exe, "--abandon", str(keys), "1")
    assert r.returncode == 0, r.stderr
    assert not mark.exists()


def test_abandon_leaves_mark_alone_when_prewarm_is_idle(exe: Path, tmp_path: Path) -> None:
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    r = srccut.run(exe, "--abandon", str(keys), "0")
    assert r.returncode == 0, r.stderr
    assert mark.exists()


def test_close_before_marker_publication_does_not_count_as_a_crash(exe: Path, tmp_path: Path) -> None:
    keys, mark = tmp_path / "pipes.keys", tmp_path / "pipes.prewarm"
    for _ in range(2):
        r = srccut.run(exe, "--early-close", str(keys))
        assert r.returncode == 0, r.stderr
        assert not mark.exists()
    assert start(exe, keys) == "1"


def test_both_worker_paths_count_keys_before_and_after_unlock(exe: Path) -> None:
    r = srccut.run(exe, "--workers")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [f"3 {done}/4 left {4 - done}" for done in range(1, 5)]


LOCK_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void *VkPipeline, *VkDevice;
typedef int VkPipelineBindPoint;
typedef struct GfxShader { int id; } GfxShader;
typedef struct Layout { int id; } Layout;
typedef struct Bindings { int n; } Bindings;
typedef struct VkPipeState { const GfxShader *vs, *fs; } VkPipeState;
typedef struct VkPipeInfo { VkPipeline pipeline; } VkPipeInfo;
typedef struct GKey { const GfxShader *vs; int meshp; } GKey;
typedef struct CsKey { const GfxShader *cs; uint32_t compute; } CsKey;
typedef struct Pipe { VkPipeInfo info; VkPipeline fast; int building, gave_up, fast_tried; void *job; const Layout *lay; } Pipe;
typedef struct { uint64_t hits, pending_skips, failures, compute; } VkPipeStats;
typedef int PlatMutex;
typedef int PlatCond;

#define VK_NULL_HANDLE NULL
#define VK_PIPELINE_BIND_POINT_COMPUTE 1
#define PERF_PIPE 0
#define PERF_CNT_PIPE_WAIT 0
#define PERF_CNT_PIPE_SKIP 1
#define GIVE_UP_MS 5000u

static struct { PlatMutex lock; int gpl; VkDevice device; VkPipeStats stats; struct { uint64_t dlinks, slow; double dlink_ms, dlink_max; } g; } P;
static struct { int on; } U;
static PlatCond done_cv;
static char locks[32];
static int nlocks;
static uint64_t hit_incs, misses;
static Pipe *stub_pipe;
static Pipe stub_miss_pipe;

static void lk(char c) { assert(nlocks < (int)sizeof locks - 1); locks[nlocks++] = c; locks[nlocks] = 0; }
static void plat_mutex_lock(PlatMutex *m) { (void)m; lk('X'); }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; lk('x'); }
static void plat_mutex_lock_shared(PlatMutex *m) { (void)m; lk('S'); }
static void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; lk('s'); }
static void plat_cond_broadcast(PlatCond *c) { (void)c; }
static void plat_cond_wait_ms(PlatCond *c, PlatMutex *m, uint32_t ms) { (void)c, (void)m, (void)ms; }
static int ensure_init(void) { return 1; }
static void gkey_fill(const VkPipeState *s, GKey *k) { k->vs = s->vs; k->meshp = 0; }
static uint64_t key_hash(const void *k, size_t n) { (void)k, (void)n; return 1; }
static uint64_t cs_key(CsKey *k, const GfxShader *cs, uint32_t first) {
    memset(k, 0, sizeof *k);
    k->cs = cs, k->compute = 1 + first;
    return 1;
}
static Pipe *pipe_find(const void *k, size_t n, uint64_t h) { (void)k, (void)n, (void)h; return stub_pipe; }
static void pipe_hit_inc(void) { hit_incs++; }
static Pipe *pipe_miss(const VkPipeState *s, const GKey *k, uint64_t h, int async, int *queued) {
    (void)s, (void)k, (void)h, (void)async;
    *queued = 1;
    misses++;
    stub_miss_pipe.building = 1;
    stub_miss_pipe.info.pipeline = NULL;
    return &stub_miss_pipe;
}
static void job_lower(void *j) { (void)j; }
static void lib_wait(const VkPipeState *s, const GKey *k, Layout *l, double end) { (void)s, (void)k, (void)l, (void)end; }
static VkPipeline gpl_link(const VkPipeState *s, const GKey *k, const Layout *l, int b, int *f) { (void)s, (void)k, (void)l, (void)b, (void)f; return NULL; }
static void vkDestroyPipeline(VkDevice d, VkPipeline p, const void *a) { (void)d, (void)p, (void)a; }
static void promote(Pipe *p) { (void)p; }
static void gave_up_report(Pipe *p, const VkPipeState *s, const GKey *k, uint32_t w) { (void)p, (void)s, (void)k, (void)w; }
static double now_ms(void) { return 0; }
static uint64_t pipe_qpc(void) { return 0; }
static double ms_since(uint64_t t) { (void)t; return 0; }
static uint64_t perf_begin(void) { return 0; }
static void perf_end(int k, uint64_t t) { (void)k, (void)t; }
static void perf_count(int k) { (void)k; }
static const char *cfg_get(const char *k) { (void)k; return NULL; }
static void rt_log(const char *f, ...) { (void)f; }
static Layout *compute_layout(const GfxShader *cs, Bindings *B, const char **why) {
    (void)cs, (void)B;
    *why = "stub";
    return NULL;
}
static VkPipeline compute_create(const GfxShader *cs, const Layout *l, uint32_t first) {
    (void)cs, (void)l, (void)first;
    return NULL;
}
static const uint8_t *gfx_shader_key(const GfxShader *cs) {
    (void)cs;
    static const uint8_t k[4] = {0};
    return k;
}
static Pipe *pipe_add(const void *k, size_t n, uint64_t h, VkPipeline p, const Layout *l, const Bindings *B,
                      VkPipelineBindPoint bp, uint32_t vi) {
    (void)k, (void)n, (void)h, (void)p, (void)l, (void)B, (void)bp, (void)vi;
    misses++;
    stub_miss_pipe.building = 0;
    stub_miss_pipe.info.pipeline = NULL;
    return &stub_miss_pipe;
}

#include "pipe_graphics.inc"
#include "compute_first.inc"

static void reset(void) { locks[0] = 0; nlocks = 0; hit_incs = 0; misses = 0; }

int main(void) {
    GfxShader vs = {1};
    VkPipeState s = {&vs, NULL};
    const VkPipeInfo *info = NULL;
    int pending = -1;

    // Ready hit with valid pipeline: shared lock only, counts hit
    Pipe ready = {.info = {(VkPipeline)(uintptr_t)0x1234}, .building = 0};
    stub_pipe = &ready;
    reset();
    VkPipeline r = pipe_graphics(&s, &info, 1, &pending, 0, 0);
    assert(r == (VkPipeline)(uintptr_t)0x1234 && info == &ready.info && pending == 0);
    assert(!strcmp(locks, "Ss") && hit_incs == 1 && misses == 0);

    // Ready failed hit (!building, NULL pipeline): shared lock only, counts hit
    Pipe failed = {.info = {NULL}, .building = 0};
    stub_pipe = &failed;
    reset();
    r = pipe_graphics(&s, &info, 1, &pending, 0, 0);
    assert(r == NULL && info == &failed.info && pending == 0);
    assert(!strcmp(locks, "Ss") && hit_incs == 1 && misses == 0);

    // GPL fast-linked hit (building && pipeline): shared lock only, does NOT count hit
    Pipe fast = {.info = {(VkPipeline)(uintptr_t)0x5678}, .building = 1};
    stub_pipe = &fast;
    reset();
    r = pipe_graphics(&s, &info, 1, &pending, 0, 0);
    assert(r == (VkPipeline)(uintptr_t)0x5678 && info == &fast.info && pending == 0);
    assert(!strcmp(locks, "Ss") && hit_incs == 0 && misses == 0);

    // Pending without fast link: shared lock, then exclusive lock
    Pipe pend = {.info = {NULL}, .building = 1};
    stub_pipe = &pend;
    reset();
    r = pipe_graphics(&s, &info, 1, &pending, 0, 0);
    assert(r == NULL && pending == 1);
    assert(!strcmp(locks, "SsXx") && hit_incs == 0 && misses == 0);

    // Miss: shared lock, then exclusive lock + pipe_miss
    stub_pipe = NULL;
    reset();
    r = pipe_graphics(&s, &info, 1, &pending, 0, 0);
    assert(r == NULL && pending == 1);
    assert(!strcmp(locks, "SsXx") && hit_incs == 0 && misses == 1);

    // Compute hit: shared lock only, counts hit
    stub_pipe = &ready;
    reset();
    r = vk_pipeline_compute_first(&vs, 0, &info);
    assert(r == (VkPipeline)(uintptr_t)0x1234 && info == &ready.info);
    assert(!strcmp(locks, "Ss") && hit_incs == 1 && misses == 0);

    // Compute miss: shared lock, then exclusive lock + pipe_add
    stub_pipe = NULL;
    reset();
    r = vk_pipeline_compute_first(&vs, 0, &info);
    assert(r == NULL);
    assert(!strcmp(locks, "SsXx") && hit_incs == 0 && misses == 1);

    puts("ok");
    return 0;
}
"""


def test_pipeline_lookups_use_shared_lock_fast_path(tmp_path: Path) -> None:
    cuts = {
        "pipe_graphics.inc": srccut.function(SOURCE, "VkPipeline pipe_graphics("),
        "compute_first.inc": srccut.function(SOURCE, "VkPipeline vk_pipeline_compute_first("),
    }
    exe = srccut.build(tmp_path, LOCK_HARNESS, cuts, name="pipe_locks", flags=("-std=gnu11", "-Wall", "-Werror"))
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
