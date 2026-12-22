"""Music, effects and voices told apart by the sound file a voice's samples were read from (runtime/audio/audio_tags.c),
cut out of the source with stubbed settings and locks (discussion #834: separate music and effects volumes):

- a RomFS path's category by its file name: a stream's BGM_*.bwav (or Dm_*, the movies) music, Voice_*.bwav voices,
  any other .bwav effects, other files none;
- a decompressed BARS archive (BgmAll, M_Bgm, Driver_<character>) tags each BWAV by its asset's name in its AMTA, up to
  the next asset's BWAV, and a malformed one (bad magic, an offset past its end) tags nothing; the game's memcpy
  carries a tag to its destination, and a copy of untagged bytes clears it;
- a read tags its range, a stream's next chunk merges into it, and a read of another file over part of it clears only
  that part (the heap is reused); a sound read over another sound retags it;
- each category's gain is its MKW_*_VOLUME setting, read again when the settings change, and untagged sounds follow
  the effects' volume.

Usage: uv run pytest tests/runtime/audio/test_audio_tags.py
"""

from __future__ import annotations

from pathlib import Path

import srccut

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "runtime/audio/audio_tags.c"
HEADER = ROOT / "runtime/audio/audio_tags.h"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "audio_tags.h"

typedef struct { void *p; } PlatMutex;
#define PLAT_MUTEX_INIT {0}
static void plat_mutex_lock(PlatMutex *m) { (void)m; }
static void plat_mutex_unlock(PlatMutex *m) { (void)m; }
static int shared_locks;
static void plat_mutex_lock_shared(PlatMutex *m) { (void)m; shared_locks++; }
static void plat_mutex_unlock_shared(PlatMutex *m) { (void)m; }
static void rt_fatal(const char *fmt, ...) { (void)fmt; exit(70); }

static unsigned version = 1;
static double music = 100, effects = 100, voices = 100;
static unsigned cfg_version(void) { return version; }
static double cfg_double(const char *key) {
    if (!strcmp(key, "MKW_MUSIC_VOLUME")) return music;
    if (!strcmp(key, "MKW_EFFECTS_VOLUME")) return effects;
    if (!strcmp(key, "MKW_VOICE_VOLUME")) return voices;
    exit(71);
}

#include "tags.inc"

static void put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }
// A BARS with three assets as MKW's: names BGM_A, Voice_B, SE_C; BWAVs at 0x200, 0x300 (shared by two) and 0x380.
static uint8_t bars[0x400];
static void make_bars(void) {
    static const char *const names[3] = {"BGM_Stage_A", "Voice_Mario_B", "SE_Item_C"};
    static const uint32_t bwav[3] = {0x200, 0x380, 0x300};
    memset(bars, 0, sizeof bars);
    memcpy(bars, "BARS", 4), put32(bars + 4, sizeof bars), bars[8] = 0xff, bars[9] = 0xfe, put32(bars + 12, 3);
    for (int i = 0; i < 3; i++) {
        uint32_t amta = 0x60 + (uint32_t)i * 0x40;
        put32(bars + 16 + 12 + i * 8, amta), put32(bars + 16 + 12 + i * 8 + 4, bwav[i]);
        memcpy(bars + amta, "AMTA", 4), put32(bars + amta + 8, 0x40), put32(bars + amta + 0x24, 0x8);
        memcpy(bars + amta + 0x2c, names[i], strlen(names[i]) + 1);
        memcpy(bars + bwav[i], "BWAV", 4);
    }
}

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main(void) {
    CHECK(audio_cat_of_path("Sound/Resource/Stream/BGM_Stage_PeachBeach_Outro04.bwav") == AUDIO_CAT_MUSIC);
    CHECK(audio_cat_of_path("Sound/Resource/Stream/Voice_Peach_Damage_Low_06.bwav") == AUDIO_CAT_VOICES);
    CHECK(audio_cat_of_path("Sound/Resource/Stream/SE_UI_SurvivalGateThrow_01.bwav") == AUDIO_CAT_EFFECTS);
    CHECK(audio_cat_of_path("Sound/Resource/Stream/Ap_Kart_Engine_00.bwav") == AUDIO_CAT_EFFECTS);
    CHECK(audio_cat_of_path("Sound/Resource/Stream/Dm_SV01_OP.bwav") == AUDIO_CAT_MUSIC);
    CHECK(audio_cat_of_path("Sound/Bgm/bgm.Product.100.byml") == AUDIO_CAT_UNTAGGED);
    CHECK(audio_cat_of_path("Sound/Resource/Stream/BGM_Battle_00.bwav.zs") == AUDIO_CAT_UNTAGGED);
    CHECK(audio_cat_of_path(NULL) == AUDIO_CAT_UNTAGGED);

    // a music stream read in two chunks is one range
    audio_tag_write(0x10000, 0x1000, AUDIO_CAT_MUSIC);
    audio_tag_write(0x11000, 0x1000, AUDIO_CAT_MUSIC);
    CHECK(audio_tag_count() == 1);
    CHECK(audio_tag_at(0x10000) == AUDIO_CAT_MUSIC && audio_tag_at(0x11fff) == AUDIO_CAT_MUSIC);
    CHECK(audio_tag_at(0x12000) == AUDIO_CAT_UNTAGGED && audio_tag_at(0xffff) == AUDIO_CAT_UNTAGGED);

    // a voice clip after it, an effect inside the music, and a reused heap block in the middle
    audio_tag_write(0x20000, 0x800, AUDIO_CAT_VOICES);
    audio_tag_write(0x10800, 0x100, AUDIO_CAT_EFFECTS);
    CHECK(audio_tag_count() == 4);
    CHECK(audio_tag_at(0x107ff) == AUDIO_CAT_MUSIC && audio_tag_at(0x10800) == AUDIO_CAT_EFFECTS);
    CHECK(audio_tag_at(0x10900) == AUDIO_CAT_MUSIC && audio_tag_at(0x20400) == AUDIO_CAT_VOICES);
    audio_tag_write(0x11800, 0x9000, AUDIO_CAT_UNTAGGED);   // another file over the music's end and the voice
    CHECK(audio_tag_at(0x117ff) == AUDIO_CAT_MUSIC && audio_tag_at(0x11800) == AUDIO_CAT_UNTAGGED);
    CHECK(audio_tag_at(0x20400) == AUDIO_CAT_VOICES);   // 0x11800 + 0x9000 = 0x1a800: the voice is past it
    audio_tag_write(0x1a000, 0x6400, AUDIO_CAT_UNTAGGED);
    CHECK(audio_tag_at(0x20000) == AUDIO_CAT_UNTAGGED && audio_tag_at(0x20400) == AUDIO_CAT_VOICES);
    // Lockless envelope fast-reject for untagged writes outside [tag_min, tag_max]
    shared_locks = 0;
    audio_tag_write(0x5000, 0x1000, AUDIO_CAT_UNTAGGED);    // ends strictly before tag_min (0x10000)
    audio_tag_write(0x20800, 0x1000, AUDIO_CAT_UNTAGGED);   // starts at tag_max (0x20800)
    CHECK(shared_locks == 0);
    audio_tag_write(0x10000, 0x1, AUDIO_CAT_UNTAGGED);      // exact lower boundary overlaps -> takes shared lock
    CHECK(shared_locks == 1);
    audio_tag_write(0x0, 0x100000, AUDIO_CAT_UNTAGGED);
    CHECK(audio_tag_count() == 0 && audio_tag_at(0x10000) == AUDIO_CAT_UNTAGGED);
    shared_locks = 0;
    audio_tag_write(0x10000, 0x1000, AUDIO_CAT_UNTAGGED);   // empty table: skips shared lock
    CHECK(shared_locks == 0);

    // many clips: the table grows past its first allocation, and lookups stay right
    for (int i = 0; i < 1000; i++) audio_tag_write(0x100000 + (uintptr_t)i * 0x200, 0x100, i % 2 ? AUDIO_CAT_EFFECTS : AUDIO_CAT_VOICES);
    CHECK(audio_tag_count() == 1000);
    CHECK(audio_tag_at(0x100000 + 7 * 0x200 + 0x80) == AUDIO_CAT_EFFECTS);
    CHECK(audio_tag_at(0x100000 + 8 * 0x200 + 0x80) == AUDIO_CAT_VOICES);
    CHECK(audio_tag_at(0x100000 + 8 * 0x200 + 0x180) == AUDIO_CAT_UNTAGGED);

    // a decompressed archive: each BWAV by its asset's name, to the next one's start
    audio_tag_write(0, UINTPTR_MAX, AUDIO_CAT_UNTAGGED);
    make_bars();
    uintptr_t b = (uintptr_t)bars;
    CHECK(audio_tag_bars(bars, sizeof bars) == 3);
    CHECK(audio_tag_at(b + 0x1ff) == AUDIO_CAT_UNTAGGED && audio_tag_at(b + 0x200) == AUDIO_CAT_MUSIC);
    CHECK(audio_tag_at(b + 0x2ff) == AUDIO_CAT_MUSIC && audio_tag_at(b + 0x300) == AUDIO_CAT_EFFECTS);
    CHECK(audio_tag_at(b + 0x380) == AUDIO_CAT_VOICES && audio_tag_at(b + 0x3ff) == AUDIO_CAT_VOICES);
    audio_tag_write(b, sizeof bars, AUDIO_CAT_UNTAGGED);
    bars[0x300] = 'X';   // an asset that is not a BWAV: the archive is not trusted
    CHECK(audio_tag_bars(bars, sizeof bars) == 0 && audio_tag_count() == 0);
    make_bars();
    put32(bars + 16 + 12 + 4, 0x500);   // a BWAV offset past the end
    CHECK(audio_tag_bars(bars, sizeof bars) == 0);
    CHECK(audio_tag_bars(bars, 8) == 0);

    // a copy carries its source's category; a copy of untagged bytes clears the destination
    audio_tag_write(0, UINTPTR_MAX, AUDIO_CAT_UNTAGGED);
    audio_tag_write(0x40000, 0x2000, AUDIO_CAT_MUSIC);
    shared_locks = 0;
    audio_tag_copy(0x90000, 0x70000, 0x1000);   // both src and dst outside [tag_min, tag_max]: zero locks
    CHECK(shared_locks == 0);
    CHECK(audio_tag_at(0x70000) == AUDIO_CAT_UNTAGGED && shared_locks == 0);
    audio_tag_copy(0x80000, 0x40000, 0x2000);
    CHECK(audio_tag_at(0x81fff) == AUDIO_CAT_MUSIC && audio_tag_copies(AUDIO_CAT_MUSIC) == 1);
    audio_tag_copy(0x80000, 0x90000, 0x1000);
    CHECK(audio_tag_at(0x80000) == AUDIO_CAT_UNTAGGED && audio_tag_at(0x81000) == AUDIO_CAT_MUSIC);
    // Moving the sole tagged range updates the seqlock envelope so old address misses and new address hits
    audio_tag_write(0, UINTPTR_MAX, AUDIO_CAT_UNTAGGED);
    audio_tag_write(0x300000, 0x1000, AUDIO_CAT_VOICES);
    shared_locks = 0;
    CHECK(audio_tag_at(0x40000) == AUDIO_CAT_UNTAGGED && shared_locks == 0);
    CHECK(audio_tag_at(0x300500) == AUDIO_CAT_VOICES && shared_locks == 1);

    // the gains follow the settings, live
    CHECK(audio_cat_gain(AUDIO_CAT_MUSIC) == 1.0f && audio_cat_gain(AUDIO_CAT_VOICES) == 1.0f);
    music = 20, effects = 50, voices = 0, version++;
    CHECK(audio_cat_gain(AUDIO_CAT_MUSIC) == 0.2f);
    CHECK(audio_cat_gain(AUDIO_CAT_EFFECTS) == 0.5f && audio_cat_gain(AUDIO_CAT_UNTAGGED) == 0.5f);
    CHECK(audio_cat_gain(AUDIO_CAT_VOICES) == 0.0f);
    music = 150, version++;
    CHECK(audio_cat_gain(AUDIO_CAT_MUSIC) == 1.0f);
    printf("%d failures\n", fails);
    return fails != 0;
}
"""


def test_audio_tags(tmp_path: Path) -> None:
    body = srccut.between(SOURCE, "typedef struct { uintptr_t start", "float audio_cat_gain(int cat) {")
    body += srccut.function(SOURCE, "float audio_cat_gain(int cat) {")
    exe = srccut.build(tmp_path, HARNESS, {"audio_tags.h": HEADER.read_text(encoding="utf-8"), "tags.inc": body})
    r = srccut.run(exe)
    assert r.returncode == 0, r.stdout + r.stderr
