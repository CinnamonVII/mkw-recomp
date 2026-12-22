"""AMD Anti-Lag 2 (runtime/gfx/vk/device/vk_antilag.c, MKW_ANTILAG), cut from the source over a driver that prints each
vkAntiLagUpdateAMD it gets, with the extension as vk_antilag.h spells it for older Vulkan headers:

- off, nothing reaches the driver; on, each game frame gives its input stage and then its present stage with the same
  id, mode on, maxFPS 0, on the device of vk_ctx().
- turned on during play, the frames already simulated give no present stage; turned off, the driver is told once.
- a driver without the extension or without the entry point: no call, and the menu's note says not available.
- a driver with it, on a device made with the row off (the extension only with it on at start): no call, and the
  menu's note says after a restart.
- with NVIDIA Reflex running it stays off; Reflex asked for where it cannot run does not stop it.
- after the shutdown nothing reaches the driver, and a new device starts again.

Usage: uv run pytest tests/runtime/gfx/vk/device/test_vk_antilag.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/device/vk_antilag.c"
HEADER = ROOT / "runtime/gfx/vk/device/vk_antilag.h"

HARNESS = r"""
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- stand-ins: Vulkan before VK_AMD_anti_lag, so the header's own spelling of the extension is what is built
typedef void *VkDevice;
typedef uint32_t VkBool32;
typedef int VkStructureType;
#define VK_NULL_HANDLE 0
#define VKAPI_PTR
#include "ext.inc"

__attribute__((format(printf, 1, 2))) static void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("log ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}
typedef struct { VkDevice device; int has_anti_lag, anti_lag_have; } VkCtx;
static VkCtx the_ctx = {(VkDevice)0x11, 1, 0};
static int have_ctx = 1;
static const VkCtx *vk_ctx(void) { return have_ctx ? &the_ctx : NULL; }
static const char *antilag = "off", *reflex = "off";
static unsigned version = 1;
static const char *cfg_value(const char *k) { return !strcmp(k, "MKW_ANTILAG") ? antilag : reflex; }
static unsigned cfg_version(void) { return version; }
static int reflex_runs;
static int vk_rfx_available(void) { return reflex_runs; }
static uint64_t fake_now_ns, fake_sleep_ns;
static uint64_t plat_now_ns(void) { return fake_now_ns; }
static void plat_sleep_ms(int ms) { (void)ms; }
enum { PERF_PACE = 1 };
static uint64_t perf_begin(void) { return 1; }
static void perf_end(int kind, uint64_t t0) { (void)kind, (void)t0; }

// ---- the driver
static void fake_update(VkDevice dev, const VkAntiLagDataAMD *d) {
    if (d->mode == VK_ANTI_LAG_MODE_ON_AMD && d->pPresentationInfo &&
        d->pPresentationInfo->stage == VK_ANTI_LAG_STAGE_INPUT_AMD && fake_sleep_ns) {
        fake_now_ns += fake_sleep_ns;
        fake_sleep_ns = 0;
    }
    printf("update mode %d maxfps %u device %d", (int)d->mode, d->maxFPS, dev == the_ctx.device);
    if (d->pPresentationInfo)
        printf(" %s %llu\n", d->pPresentationInfo->stage == VK_ANTI_LAG_STAGE_INPUT_AMD ? "input" : "present",
               (unsigned long long)d->pPresentationInfo->frameIndex);
    else
        printf(" no stage\n");
    if (d->sType != VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD ||
        (d->pPresentationInfo && d->pPresentationInfo->sType != VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD))
        printf("bad sType\n");
}
static int entry_point = 1;
typedef void (*PFN_vkVoidFunction)(void);
static PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice d, const char *name) {
    (void)d;
    return entry_point && !strcmp(name, "vkAntiLagUpdateAMD") ? (PFN_vkVoidFunction)fake_update : NULL;
}

#include "antilag.inc"

// OP ARG...: have 0|1 | init EXT ENTRY | cfg ANTILAG REFLEX | rfx 0|1 | now MS | sleep MS | active | start ID | present ID | menu | shutdown | noctx
int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        const char *op = argv[i];
        if (!strcmp(op, "init")) {
            the_ctx.has_anti_lag = atoi(argv[i + 1]), entry_point = atoi(argv[i + 2]), i += 2;
            vk_al_init();
        } else if (!strcmp(op, "have")) the_ctx.anti_lag_have = atoi(argv[++i]);
        else if (!strcmp(op, "cfg")) antilag = argv[i + 1], reflex = argv[i + 2], version++, i += 2;
        else if (!strcmp(op, "rfx")) reflex_runs = atoi(argv[++i]);
        else if (!strcmp(op, "now")) fake_now_ns = strtoull(argv[++i], NULL, 10) * 1000000ull;
        else if (!strcmp(op, "sleep")) fake_sleep_ns = strtoull(argv[++i], NULL, 10) * 1000000ull;
        else if (!strcmp(op, "active")) printf("active %d\n", vk_al_active());
        else if (!strcmp(op, "start")) vk_al_frame_start(strtoull(argv[++i], NULL, 10));
        else if (!strcmp(op, "present")) vk_al_present(strtoull(argv[++i], NULL, 10));
        else if (!strcmp(op, "menu")) printf("menu %d\n", vk_al_menu_state());
        else if (!strcmp(op, "shutdown")) vk_al_shutdown();
        else if (!strcmp(op, "noctx")) have_ctx = 0;
        else return 2;
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cuts = {
        "ext.inc": srccut.between(HEADER, "#define VK_AMD_anti_lag 1\n", "#endif\n\n#ifdef __cplusplus"),
        "antilag.inc": srccut.between(SOURCE, "#define AL_HITCH_NS", "void vk_al_shutdown(")
        + srccut.function(SOURCE, "void vk_al_shutdown("),
    }
    return srccut.build(tmp_path_factory.mktemp("antilag"), HARNESS, cuts, flags=("-std=gnu11", "-Wall", "-Werror"))


def run(exe: Path, *ops: str) -> list[str]:
    r = srccut.run(exe, *ops)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def updates(lines: list[str]) -> list[str]:
    return [x.removeprefix("update mode ") for x in lines if x.startswith("update")]


READY = "log antilag: VK_AMD_anti_lag ready"


def test_off_nothing_reaches_the_driver(exe: Path) -> None:
    assert run(exe, "init", "1", "1", "start", "5", "present", "5", "menu") == [READY, "menu 0"]


def test_each_frame_gives_its_input_stage_then_its_present_stage(exe: Path) -> None:
    out = run(exe, "init", "1", "1", "cfg", "on", "off", "start", "5", "present", "5", "start", "6", "present", "6")
    assert out[:2] == [READY, "log antilag: AMD Anti-Lag 2 on (frame 5)"]
    assert updates(out) == [
        "1 maxfps 0 device 1 input 5",
        "1 maxfps 0 device 1 present 5",
        "1 maxfps 0 device 1 input 6",
        "1 maxfps 0 device 1 present 6",
    ]
    assert "bad sType" not in out


def test_the_present_may_come_after_the_next_frames_input(exe: Path) -> None:
    # the game thread runs ahead of the present thread: each present still carries its own frame's id
    out = run(exe, "init", "1", "1", "cfg", "on", "off", "start", "5", "start", "6", "present", "5", "present", "6")
    assert [x.split()[-2:] for x in updates(out)] == [
        ["input", "5"],
        ["input", "6"],
        ["present", "5"],
        ["present", "6"],
    ]


def test_turned_on_during_play_the_frames_before_it_give_no_present_stage(exe: Path) -> None:
    ops = ("init", "1", "1", "start", "5", "start", "6", "cfg", "on", "off", "start", "7")
    out = run(exe, *ops, "present", "5", "present", "6", "present", "7", "present", "0")
    assert updates(out) == ["1 maxfps 0 device 1 input 7", "1 maxfps 0 device 1 present 7"]


def test_turned_off_the_driver_is_told_once(exe: Path) -> None:
    ops = ("init", "1", "1", "cfg", "on", "off", "start", "5", "cfg", "off", "off", "start", "6", "start", "7")
    out = run(exe, *ops, "present", "5", "present", "6", "present", "7")
    assert updates(out) == ["1 maxfps 0 device 1 input 5", "2 maxfps 0 device 1 no stage"]
    assert "log antilag: AMD Anti-Lag 2 off (frame 6)" in out


@pytest.mark.parametrize(
    ("ext", "entry", "said"),
    [
        ("0", "1", "log antilag: the driver has no VK_AMD_anti_lag: AMD Anti-Lag 2 unavailable"),
        ("1", "0", "log antilag: VK_AMD_anti_lag enabled, but the driver gives no vkAntiLagUpdateAMD"),
    ],
)
def test_a_driver_without_it_gets_no_call_and_the_menu_says_so(exe: Path, ext: str, entry: str, said: str) -> None:
    out = run(exe, "init", ext, entry, "menu", "cfg", "on", "off", "menu", "start", "5", "present", "5")
    assert out == [said, "menu 0", "menu 2"]  # no note with the row off; not available with it on


def test_a_device_made_with_it_off_gets_no_call_and_the_menu_says_after_a_restart(exe: Path) -> None:
    # the driver has it, the device was made with MKW_ANTILAG off (vk_device.c enables it only when on at start)
    out = run(exe, "have", "1", "init", "0", "1", "cfg", "on", "off", "menu", "start", "5", "present", "5")
    assert out[0] == "log antilag: VK_AMD_anti_lag left out (MKW_ANTILAG off at start): AMD Anti-Lag 2 after a restart"
    assert out[1:] == ["menu 1"]


def test_the_menu_has_no_note_where_it_runs_or_before_the_device(exe: Path) -> None:
    assert run(exe, "init", "1", "1", "cfg", "on", "off", "menu")[-1] == "menu 0"
    assert run(exe, "cfg", "on", "off", "noctx", "menu") == ["menu 0"]


def test_with_reflex_running_it_stays_off(exe: Path) -> None:
    out = run(exe, "init", "1", "1", "rfx", "1", "cfg", "on", "boost", "start", "5", "present", "5")
    assert out == [READY, "log antilag: NVIDIA Reflex is running: AMD Anti-Lag 2 stays off"]
    # Reflex turned off in the menu: Anti-Lag takes over at the next frame
    out = run(exe, "init", "1", "1", "rfx", "1", "cfg", "on", "on", "start", "5", "cfg", "on", "off", "start", "6")
    assert updates(out) == ["1 maxfps 0 device 1 input 6"]


def test_reflex_asked_for_where_it_cannot_run_does_not_stop_it(exe: Path) -> None:
    out = run(exe, "init", "1", "1", "rfx", "0", "cfg", "on", "on", "start", "5")  # a Radeon with reflex = on left set
    assert updates(out) == ["1 maxfps 0 device 1 input 5"]


def test_after_the_shutdown_nothing_reaches_the_driver_and_a_new_device_starts_again(exe: Path) -> None:
    ops = ("init", "1", "1", "cfg", "on", "off", "start", "5", "shutdown", "start", "6", "present", "5", "menu")
    out = run(exe, *ops, "init", "1", "1", "start", "7", "present", "5", "present", "7")
    assert updates(out) == [
        "1 maxfps 0 device 1 input 5",
        "1 maxfps 0 device 1 input 7",  # on again for the new device, told from its first frame
        "1 maxfps 0 device 1 present 7",  # frame 5 was the old device's
    ]
    assert "menu 2" in out  # between the two devices


def test_active_tracks_on_off_and_shutdown(exe: Path) -> None:
    out = run(exe, "init", "1", "1", "active", "cfg", "on", "off", "start", "1", "active", "shutdown", "active")
    assert [x for x in out if x.startswith("active")] == ["active 0", "active 1", "active 0"]


def test_hitch_gap_resets_driver_history_and_skips_stale_present(exe: Path) -> None:
    ops = ("init", "1", "1", "cfg", "on", "off", "now", "100", "start", "5")
    out = run(exe, *ops, "now", "200", "start", "6", "present", "5", "present", "6")
    assert updates(out) == [
        "1 maxfps 0 device 1 input 5",
        "2 maxfps 0 device 1 no stage",  # flushed after 100 ms gap (>= 80 ms)
        "1 maxfps 0 device 1 input 6",
        "1 maxfps 0 device 1 present 6",  # stale frame 5 skipped
    ]
    assert any("reset after 100.0 ms frame gap" in x for x in out)


def test_long_driver_sleep_resets_driver_history_and_backs_off(exe: Path) -> None:
    ops = ("init", "1", "1", "cfg", "on", "off", "now", "100", "sleep", "40", "start", "5")
    out = run(exe, *ops, "active", "present", "5", "now", "160", "start", "6", "present", "6",
              "now", "200", "start", "124", "present", "124",
              "now", "240", "sleep", "40", "start", "125", "active", "start", "424", "start", "425", "active")
    assert updates(out) == [
        "1 maxfps 0 device 1 input 5",
        "2 maxfps 0 device 1 no stage",  # flushed and paused 120 frames after 40 ms sleep (>= 35 ms)
        "1 maxfps 0 device 1 input 125",  # resumes once backoff expires (frame 5 + 120)
        "2 maxfps 0 device 1 no stage",  # second strike pauses 300 frames (125 + 300 = 425)
        "1 maxfps 0 device 1 input 425",
    ]
    assert [x for x in out if x.startswith("active")] == ["active 0", "active 0", "active 1"]
    assert any("reset after 40.0 ms driver sleep; paused 120 frames" in x for x in out)
