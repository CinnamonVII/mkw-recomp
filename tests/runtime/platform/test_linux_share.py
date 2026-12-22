"""When guest pages can be shared with the GPU on Linux (runtime/platform/linux_share.c plat_shared_open), cut from the
source with the host's page size and /dev/udmabuf stood in:

- a host with pages larger than 4 KiB (Apple silicon's 16 KiB) shares nothing, saying why, and the caller keeps its
  copies: guest pages swap in one at a time and a larger host page would take its neighbours along (76ba6118, #914);
  on 4 KiB pages it goes on to /dev/udmabuf, and says so when that cannot be opened.

Usage: uv run pytest tests/runtime/platform/test_linux_share.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

import srccut

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux's memfd and udmabuf")

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "runtime/platform/linux_share.c"

HARNESS = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <linux/udmabuf.h>

#define PG 4096ull
#define PS_LIMIT (1ull << 30)
#ifndef MFD_ALLOW_SEALING
#define MFD_ALLOW_SEALING 2u
#endif
#ifndef F_ADD_SEALS
#define F_ADD_SEALS 1033
#define F_SEAL_SHRINK 2
#endif
typedef struct { int memfd, dmabuf; uint64_t size; uint8_t *map; } PlatShared;
typedef struct { volatile int32_t state; } PlatOnce;
#define PLAT_ONCE_INIT {0}
static uint8_t **at;
static int dev = -2;
static PlatOnce share_once = PLAT_ONCE_INIT;
static void plat_once(PlatOnce *o, void (*fn)(void *arg), void *arg) {
    if (!o->state) { o->state = 1; fn(arg); }
}
static uint64_t page;
static uint64_t plat_page_size(void) { return page; }
static void *plat_mem_alloc(uint64_t n) { return calloc(1, n); }
static int opened;
static int fake_open(const char *p, int f) { (void)p, (void)f; opened++; return -1; }   // no udmabuf here
#define open fake_open
void plat_shared_close(PlatShared *s);

#include "share.inc"

int main(int argc, char **argv) {   // HOST_PAGE_SIZE
    page = strtoull(argv[1], NULL, 0);
    PlatShared s;
    const char *why = "";
    int ok = plat_shared_open(1u << 20, &s, &why);
    printf("%d %d %s\n", ok, opened, why);
    (void)argc;
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = (srccut.function(SOURCE, "static void share_init(") + srccut.function(SOURCE, "int plat_shared_open(") +
           srccut.function(SOURCE, "void plat_shared_close("))
    return srccut.build(tmp_path_factory.mktemp("share"), HARNESS, {"share.inc": cut})


@pytest.mark.parametrize(
    ("page", "says"),
    [
        (16384, "0 0 host pages are larger than 4 KiB"),  # 76ba6118, #914
        (65536, "0 0 host pages are larger than 4 KiB"),
        (4096, "0 1 /dev/udmabuf cannot be opened"),
    ],
)
def test_sharing_needs_4_kib_host_pages(exe: Path, page: int, says: str) -> None:
    r = srccut.run(exe, str(page))
    assert r.returncode == 0 and r.stdout.strip() == says, r.stderr
