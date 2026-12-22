// Music, effects and voices told apart by where their samples came from (audio_tags.h).
//
// The game has no music bus: its submixes (Sound/Bus/BusSetting.byml) are Direct, FieldDepth, Room, Mirror and an
// analyser tap, and music, effects and voices go through the same ones. What tells them apart is the sound's name:
// BGM_* (and Dm_*, the movies' soundtracks) music, Voice_* voices, anything else (SE_, Ap_, CmnObj_...) effects. The
// samples are DSP-ADPCM the game hands to the renderer where it loaded them, from two places:
// - Sound/Resource/Stream/<name>.bwav, read as it streams: each RomFS read of one marks its destination range;
// - Sound/Resource/*.bars.zs archives (BgmAll, M_Bgm, Driver_<character>...), decompressed by the host's zstd: the
//   decompressed archive is walked once (audio_tag_decoded, from sdk/ov/ov_zstd.c) and each BWAV marked by its name.
// A voice takes the category of the range its wave buffer points into. A read of another file over a marked range
// clears it (the heap is reused); a voice whose samples come from neither stays untagged and follows the effects.
//
// The table is a sorted array of disjoint ranges [start, end) with a category, adjacent ranges of one category merged
// (a stream read chunk after chunk is one range). Writers are the file threads, the reader the render thread.
#include "audio_tags.h"

#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "dispatch.h"
#include "platform/platform.h"

typedef struct { uintptr_t start, end; int cat; } Range;

static PlatMutex lock = PLAT_MUTEX_INIT;
static Range *ranges;
static int count, cap;
static uint32_t tag_seq;                           // even = stable, odd = updating (seqlock for tag_min/tag_max/count)
static uintptr_t tag_min = UINTPTR_MAX, tag_max;   // lockless envelope of ranges[] for untagged reads/writes
static uint64_t copies[AUDIO_CAT_COUNT];   // memcpys that carried a tag, per category (MKW_TRACE=audio)

static inline int tag_envelope_miss_point(uintptr_t addr) {
    uint32_t s1 = __atomic_load_n(&tag_seq, __ATOMIC_ACQUIRE);
    if (s1 & 1u) return 0;
    int c = __atomic_load_n(&count, __ATOMIC_RELAXED);
    uintptr_t lo = __atomic_load_n(&tag_min, __ATOMIC_RELAXED);
    uintptr_t hi = __atomic_load_n(&tag_max, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&tag_seq, __ATOMIC_RELAXED) != s1) return 0;
    return !c || addr < lo || addr >= hi;
}

static inline int tag_envelope_disjoint(uintptr_t addr, uintptr_t end) {
    uint32_t s1 = __atomic_load_n(&tag_seq, __ATOMIC_ACQUIRE);
    if (s1 & 1u) return 0;
    int c = __atomic_load_n(&count, __ATOMIC_RELAXED);
    uintptr_t lo = __atomic_load_n(&tag_min, __ATOMIC_RELAXED);
    uintptr_t hi = __atomic_load_n(&tag_max, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&tag_seq, __ATOMIC_RELAXED) != s1) return 0;
    return !c || end <= lo || addr >= hi;
}

static inline int tag_copy_envelope_miss(uintptr_t src, uintptr_t dst, uintptr_t end) {
    uint32_t s1 = __atomic_load_n(&tag_seq, __ATOMIC_ACQUIRE);
    if (s1 & 1u) return 0;
    int c = __atomic_load_n(&count, __ATOMIC_RELAXED);
    uintptr_t lo = __atomic_load_n(&tag_min, __ATOMIC_RELAXED);
    uintptr_t hi = __atomic_load_n(&tag_max, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&tag_seq, __ATOMIC_RELAXED) != s1) return 0;
    return !c || ((src < lo || src >= hi) && (end <= lo || dst >= hi));
}

uint64_t audio_tag_copies(int cat) { return cat >= 0 && cat < AUDIO_CAT_COUNT ? __atomic_load_n(&copies[cat], __ATOMIC_RELAXED) : 0; }

int audio_cat_of_name(const char *name, size_t n) {
    if (n >= 4 && !memcmp(name, "BGM_", 4)) return AUDIO_CAT_MUSIC;
    if (n >= 3 && !memcmp(name, "Dm_", 3)) return AUDIO_CAT_MUSIC;
    if (n >= 6 && !memcmp(name, "Voice_", 6)) return AUDIO_CAT_VOICES;
    return AUDIO_CAT_EFFECTS;
}

int audio_cat_of_path(const char *path) {
    if (!path) return AUDIO_CAT_UNTAGGED;
    const char *name = strrchr(path, '/');
    name = name ? name + 1 : path;
    size_t n = strlen(name);
    if (n < 5 || strcmp(name + n - 5, ".bwav")) return AUDIO_CAT_UNTAGGED;
    return audio_cat_of_name(name, n - 5);
}

static uint32_t le32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static int by_offset(const void *a, const void *b) {
    uint32_t x = ((const uint32_t *)a)[0], y = ((const uint32_t *)b)[0];
    return x < y ? -1 : x > y;
}

// A BARS archive (version 1.2, little-endian, as MKW's Sound/Resource/*.bars): "BARS", size, BOM 0xfeff, version, the
// asset count n, n CRC32s of the names, then per asset (AMTA offset, BWAV offset). An AMTA ("AMTA", BOM, version, its
// size at +8) holds the asset's name at +0x24 + its u32 at +0x24. Each BWAV runs to the next asset's (several assets
// share one) or to the archive's end. Anything out of bounds stops the walk: the archive is game data, not trusted.
int audio_tag_bars(const uint8_t *p, uint64_t n) {
    if (n < 16 || memcmp(p, "BARS", 4) || le32(p + 4) > n || p[8] != 0xff || p[9] != 0xfe) return 0;
    n = le32(p + 4);
    uint32_t assets = le32(p + 12);
    uint64_t table = 16 + (uint64_t)assets * 4;
    if (!assets || table + (uint64_t)assets * 8 > n) return 0;
    uint32_t (*a)[2] = malloc((size_t)assets * sizeof *a);   // {BWAV offset, category}
    if (!a) return 0;
    for (uint32_t i = 0; i < assets; i++) {
        uint32_t amta = le32(p + table + i * 8), bwav = le32(p + table + i * 8 + 4);
        if ((uint64_t)amta + 0x28 > n || memcmp(p + amta, "AMTA", 4) || (uint64_t)bwav + 4 > n || memcmp(p + bwav, "BWAV", 4)) {
            free(a);
            return 0;
        }
        uint64_t at = (uint64_t)amta + 0x24 + le32(p + amta + 0x24);
        const uint8_t *end = at < n ? memchr(p + at, 0, n - at) : NULL;
        a[i][0] = bwav;
        a[i][1] = (uint32_t)(end ? audio_cat_of_name((const char *)p + at, (size_t)(end - (p + at))) : AUDIO_CAT_EFFECTS);
    }
    qsort(a, assets, sizeof *a, by_offset);
    for (uint32_t i = 0; i < assets; i++) {
        uint32_t next = i + 1 < assets ? a[i + 1][0] : (uint32_t)n;
        if (next > a[i][0]) audio_tag_write((uintptr_t)(p + a[i][0]), next - a[i][0], (int)a[i][1]);
    }
    free(a);
    return (int)assets;
}

void audio_tag_copy(uintptr_t dst, uintptr_t src, uint64_t n) {
    if (!n || dst + n < dst) return;
    if (tag_copy_envelope_miss(src, dst, dst + (uintptr_t)n)) return;
    int cat = audio_tag_at(src);
    if (cat != AUDIO_CAT_UNTAGGED) __atomic_add_fetch(&copies[cat], 1, __ATOMIC_RELAXED);
    audio_tag_write(dst, n, cat);
}

void audio_tag_decoded(const uint8_t *p, uint64_t n) {
    audio_tag_write((uintptr_t)p, n, AUDIO_CAT_UNTAGGED);
    audio_tag_bars(p, n);
}

// The first range that ends after addr.
static int first_after(uintptr_t addr) {
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (ranges[mid].end <= addr) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

void audio_tag_write(uintptr_t addr, uint64_t n, int cat) {
    if (!n || addr + n < addr) return;
    uintptr_t end = addr + (uintptr_t)n;
    if (cat == AUDIO_CAT_UNTAGGED) {   // the usual case, any other file: lockless seqlock envelope check before shared lock
        if (tag_envelope_disjoint(addr, end)) return;
        plat_mutex_lock_shared(&lock);
        int i = first_after(addr), clear = i < count && ranges[i].start < end;
        plat_mutex_unlock_shared(&lock);
        if (!clear) return;
    }
    plat_mutex_lock(&lock);
    int i = first_after(addr);
    // ranges[i, j) overlap [addr, end); the pieces of ranges[i] before addr and of ranges[j-1] after end stay.
    int j = i;
    while (j < count && ranges[j].start < end) j++;
    Range head = {0}, tail = {0};
    int has_head = i < j && ranges[i].start < addr, has_tail = i < j && ranges[j - 1].end > end;
    if (has_head) head = (Range){ranges[i].start, addr, ranges[i].cat};
    if (has_tail) tail = (Range){end, ranges[j - 1].end, ranges[j - 1].cat};
    Range put[3];
    int k = 0;
    if (has_head) put[k++] = head;
    if (cat != AUDIO_CAT_UNTAGGED) put[k++] = (Range){addr, end, cat};
    if (has_tail) put[k++] = tail;
    int grow = k - (j - i);
    if (count + grow > cap) {
        int ncap = cap ? cap * 2 : 256;
        while (ncap < count + grow) ncap *= 2;
        Range *r = realloc(ranges, (size_t)ncap * sizeof *r);
        if (!r) rt_fatal("audio: tag table out of memory (%d ranges)", count);
        ranges = r, cap = ncap;
    }
    memmove(ranges + i + k, ranges + j, (size_t)(count - j) * sizeof *ranges);
    memcpy(ranges + i, put, (size_t)k * sizeof *ranges);
    int ncount = count + grow;
    // merge with same-category neighbours that touch (a stream's next chunk)
    int lo = i > 0 ? i - 1 : 0, hi = i + k < ncount ? i + k : ncount - 1;
    for (int a = hi; a > lo; a--)
        if (ranges[a - 1].end == ranges[a].start && ranges[a - 1].cat == ranges[a].cat) {
            ranges[a - 1].end = ranges[a].end;
            memmove(ranges + a, ranges + a + 1, (size_t)(ncount - a - 1) * sizeof *ranges);
            ncount--;
        }
    uint32_t s = __atomic_load_n(&tag_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&tag_seq, s + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&tag_min, ncount > 0 ? ranges[0].start : UINTPTR_MAX, __ATOMIC_RELAXED);
    __atomic_store_n(&tag_max, ncount > 0 ? ranges[ncount - 1].end : 0, __ATOMIC_RELAXED);
    __atomic_store_n(&count, ncount, __ATOMIC_RELAXED);
    __atomic_store_n(&tag_seq, s + 2u, __ATOMIC_RELEASE);
    plat_mutex_unlock(&lock);
}

int audio_tag_at(uintptr_t addr) {
    if (tag_envelope_miss_point(addr)) return AUDIO_CAT_UNTAGGED;
    plat_mutex_lock_shared(&lock);
    int i = first_after(addr), cat = i < count && ranges[i].start <= addr ? ranges[i].cat : AUDIO_CAT_UNTAGGED;
    plat_mutex_unlock_shared(&lock);
    return cat;
}

int audio_tag_count(void) {
    plat_mutex_lock_shared(&lock);
    int n = count;
    plat_mutex_unlock_shared(&lock);
    return n;
}

static float percent(const char *key) {
    double pct = cfg_double(key);
    return (float)((pct < 0 ? 0 : pct > 100 ? 100 : pct) / 100);
}

float audio_cat_gain(int cat) {
    static float gain[AUDIO_CAT_COUNT] = {1, 1, 1, 1};
    static unsigned seen = ~0u;
    unsigned ver = cfg_version();
    if (ver != seen) {
        seen = ver;
        gain[AUDIO_CAT_MUSIC] = percent("MKW_MUSIC_VOLUME");
        gain[AUDIO_CAT_EFFECTS] = gain[AUDIO_CAT_UNTAGGED] = percent("MKW_EFFECTS_VOLUME");
        gain[AUDIO_CAT_VOICES] = percent("MKW_VOICE_VOLUME");
    }
    return cat >= 0 && cat < AUDIO_CAT_COUNT ? gain[cat] : 1.0f;
}
