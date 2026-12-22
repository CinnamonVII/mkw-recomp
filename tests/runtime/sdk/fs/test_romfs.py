"""The loose RomFS index of runtime/sdk/fs/romfs.c (load_loose_index's walk), cut from the real source and run on a
folder made here (the POSIX walk, nftw) and on a listing stood in for plat_fs_list (the Windows walk):

- dot-files at any depth stay out of the index, and so does what a dot-folder holds: the dump tool's .listing files
  and the ._ file macOS writes beside each file it copies to another file system (AppleDouble, #1199). The game's
  files are all there.

Usage: uv run pytest tests/runtime/sdk/fs/test_romfs.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "runtime/sdk/fs/romfs.c"

# the dump's paths: the game's files, then what is not
GAME = ["Mals/USen/LayoutMsg.msarc", "System/Resource/ResourceSizeTable.Product.100.rsizetable.zs"]
NOT_GAME = [".listing", "Mals/USen/.listing", "Mals/._USen", "Mals/USen/._LayoutMsg.msarc", ".fseventsd/0000",
            "Mals/.hidden/x.msarc"]  # fmt: skip

COMMON = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char loose_root[2048];
static void need(int c, const char *m) { if (!c) { puts(m); exit(1); } }
#define rt_fatal(...) (printf(__VA_ARGS__), putchar('\n'), exit(1))
"""

MAIN = r"""
int main(int argc, char **argv) {
    snprintf(loose_root, sizeof loose_root, "%s", argc > 1 ? argv[1] : "R");
    loose_root_len = strlen(loose_root);
    if (loose_walk() != 0) return 2;
    for (size_t i = 0; i < loose_n; i++) puts(loose_files[i].name);
    return 0;
}
"""

POSIX = "#define _XOPEN_SOURCE 700\n#include <ftw.h>\n#include <sys/stat.h>\n" + COMMON + '#include "cut.c"\n' + MAIN


def windows_harness() -> str:
    """The Windows walk (loose_entry) over a listing kept here: every folder of the dump with its entries."""
    rows = []
    for path in GAME + NOT_GAME:
        parts = path.split("/")
        for i, name in enumerate(parts):
            kind = "PLAT_FS_FILE" if i == len(parts) - 1 else "PLAT_FS_DIR"
            row = f'{{"{"/".join(["R", *parts[:i]])}", "{name}", {kind}}}'
            if row not in rows:
                rows.append(row)
    return (
        COMMON
        + "enum { PLAT_FS_OK, PLAT_FS_FILE, PLAT_FS_DIR };\n"
        + "typedef struct { const char *dir, *name; int kind; } Row;\n"
        + "static const Row rows[] = {" + ", ".join(rows) + "};\n"
        + "static int plat_fs_list(const char *dir, int (*cb)(const char *, int, uint64_t, void *), void *ctx) {\n"
        + "    for (size_t i = 0; i < sizeof rows / sizeof *rows; i++)\n"
        + "        if (!strcmp(rows[i].dir, dir) && !cb(rows[i].name, rows[i].kind, 1, ctx)) break;\n"
        + "    return PLAT_FS_OK;\n}\n"
        + "#ifndef _WIN32\n#define _WIN32 1\n#endif\n"
        + '#include "cut.c"\n'
        + MAIN
    )


def cut() -> str:
    return srccut.between(SOURCE, "static size_t loose_root_len;", "static int loose_order(")


@pytest.mark.skipif(os.name == "nt", reason="the POSIX walk (nftw); Windows takes loose_entry, tested below")
def test_posix_walk_leaves_dot_files_out(tmp_path: Path) -> None:
    dump = tmp_path / "romfs"
    for path in GAME + NOT_GAME:
        (dump / path).parent.mkdir(parents=True, exist_ok=True)
        (dump / path).write_bytes(b"\x00\x05\x16\x07Mac OS X" if "._" in path else path.encode())
    r = srccut.run(srccut.build(tmp_path, POSIX, {"cut.c": cut()}), str(dump))
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(r.stdout.splitlines()) == sorted(GAME)


def test_windows_walk_leaves_dot_files_out(tmp_path: Path) -> None:
    r = srccut.run(srccut.build(tmp_path, windows_harness(), {"cut.c": cut()}, name="w"), "R")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(r.stdout.splitlines()) == sorted(GAME)


INDEX_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t offset, size; uint32_t name, len; } Entry;
static uint8_t *index_bytes;
static uint64_t file_count, strings_offset;
static char **added;
static size_t nadded;
static Entry entry(uint64_t i) { Entry e; memcpy(&e, index_bytes + 24 + i * 24, 24); return e; }
static const char *entry_name(Entry e) { return (const char *)index_bytes + strings_offset + e.name; }

#include "idx.inc"

int main(void) {
    static const char *const names[] = {"A/one.bin", "B/two.bwav", "Mals/USen/msg.msarc"};
    static const char *const add_names[] = {"Mod/extra.bin"};
    size_t str_len = 0;
    for (int i = 0; i < 3; i++) str_len += strlen(names[i]) + 1;
    file_count = 3;
    strings_offset = 24 + file_count * 24;
    index_bytes = calloc(1, strings_offset + str_len);
    uint32_t off = 0;
    for (uint64_t i = 0; i < file_count; i++) {
        Entry e = {.offset = i * 16, .size = 16, .name = off, .len = (uint32_t)strlen(names[i])};
        memcpy(index_bytes + 24 + i * 24, &e, 24);
        memcpy(index_bytes + strings_offset + off, names[i], e.len + 1);
        off += e.len + 1;
    }
    added = (char **)add_names;
    nadded = 1;
    name_ht_build();
    assert(file_index("A/one.bin") == 0);
    assert(file_index("B/two.bwav") == 1);
    assert(file_index("Mals/USen/msg.msarc") == 2);
    assert(file_index("Mod/extra.bin") == 3);
    assert(file_index("Missing/nope.bin") == UINT64_MAX);
    free(name_ht);
    free(index_bytes);
    puts("ok");
    return 0;
}
"""


def test_file_index_hash_lookup_and_added_fallback(tmp_path: Path) -> None:
    cuts = (
        srccut.between(SOURCE, "static uint32_t *name_ht;", "static uint32_t handle_ovl[NH];")
        + "\n"
        + srccut.between(SOURCE, "static uint64_t lower(", "static int folder_exists(")
    )
    exe = srccut.build(tmp_path, INDEX_HARNESS, {"idx.inc": cuts}, name="idx", flags=("-std=gnu11", "-Wall", "-Werror"))
    r = srccut.run(exe)
    assert r.returncode == 0 and r.stdout == "ok\n", r.stdout + r.stderr
