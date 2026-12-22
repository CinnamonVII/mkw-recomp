// AMD Anti-Lag 2 for MKW (MKW_ANTILAG=off|on) through VK_AMD_anti_lag: what NVIDIA Reflex (vk_reflex_frame.c) is
// on NVIDIA's driver, for Radeon. The driver is told two moments of each game frame and holds the frame's start back
// so the game reads the controller as late as the GPU allows:
//
//   game thread, before the game's frame update (game.c host_frame_update, where Reflex sleeps): the INPUT stage, with
//     the frame's id. The driver may wait inside this call.
//   present thread, right before the vkQueuePresentKHR of that game frame (vk_backend.c): the PRESENT stage, with the
//     same id (the id the back end gives the present, as Reflex's markers).
//
// Frames made by frame generation are not reported: the driver sees one present per game frame, the one that carries
// the input it timed. maxFPS is 0: the game paces itself (MKW_FPS, the display), and the present stage comes after
// that wait. The mode is only ever ON or OFF, never the driver's own choice: the row says what runs.
//
// The device is made with the extension only when MKW_ANTILAG is on at start (vk_device.c), as Reflex's: what enabling
// it costs a driver's submits with the row off was not measured. Off and on again is live; first turned on in the menu,
// after a restart. RADV of Mesa 26.3.1 offers it itself (RX 7900 XTX, 09/12/2026); a Mesa that has it only in its
// VK_LAYER_MESA_anti_lag layer needs that layer turned on by the player (ENABLE_LAYER_MESA_ANTI_LAG=1). With Reflex
// running too (a driver with both), Reflex keeps the frame and this stays off.
//
// The placement of the two stages and reporting no made frame are also what DKB Recomp does (ideas only, GPL-3.0:
// docs/project/research.md); the calls are VK_AMD_anti_lag's own (Khronos' proposal text).
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_antilag.h"
#include "vk_reflex_frame.h"

#define AL_HITCH_NS 80000000ull       // >= 80 ms frame-to-frame gap: reset driver IIR history so it does not decay over ~60 frames
#define AL_SLEEP_CAP_NS 35000000ull   // >= 35 ms input-stage sleep: flush driver IIR history and back off
#define AL_BACKOFF_BASE 120u          // frames paused after a sleep-cap trip (120 -> 300 -> 900)
#define AL_BACKOFF_MID 300u
#define AL_BACKOFF_MAX 900u
#define AL_STRIKE_RESET 1800u         // clean frames before resetting sleep_strikes

static struct {
    PFN_vkAntiLagUpdateAMD update;   // NULL: not available (no extension, or the driver gives no entry point)
    VkDevice dev;
    unsigned cfg_seen;
    int want;            // MKW_ANTILAG is on and Reflex is not running
    int on;              // the mode the driver was last told
    uint64_t first;      // the first frame whose input stage was given since it went on: presents before it give none
    uint64_t frames;
    uint64_t last_start_ns, resets;
    uint64_t backoff_until;          // while id < backoff_until: paused after a sleep-cap trip (atomic for present/active)
    uint64_t last_sleep_id;
    uint32_t sleep_strikes;
} A = {.cfg_seen = ~0u};

// The two stages come from two threads with no lock around the driver call: the input stage may wait up to a frame,
// and a lock would hold the present behind it. vk_al_shutdown turns new calls away and waits for the admitted ones
// before vk_device.c destroys the device (the scheme of vk_reflex_frame.c).
static int users, closing;
static int enter(void) {
    __atomic_add_fetch(&users, 1, __ATOMIC_SEQ_CST);
    if (!__atomic_load_n(&closing, __ATOMIC_SEQ_CST) && __atomic_load_n(&A.update, __ATOMIC_ACQUIRE)) return 1;
    __atomic_sub_fetch(&users, 1, __ATOMIC_RELEASE);
    return 0;
}
static void leave(void) { __atomic_sub_fetch(&users, 1, __ATOMIC_RELEASE); }

void vk_al_init(void) {
    __atomic_store_n(&closing, 1, __ATOMIC_SEQ_CST);   // Vulkan can be initialized again after vk_shutdown
    const VkCtx *c = vk_ctx();
    PFN_vkAntiLagUpdateAMD f = NULL;
    if (c && c->has_anti_lag) {
        f = (PFN_vkAntiLagUpdateAMD)vkGetDeviceProcAddr(c->device, "vkAntiLagUpdateAMD");
        rt_log("antilag: VK_AMD_anti_lag %s", f ? "ready" : "enabled, but the driver gives no vkAntiLagUpdateAMD");
    } else if (c && c->anti_lag_have)
        rt_log("antilag: VK_AMD_anti_lag left out (MKW_ANTILAG off at start): AMD Anti-Lag 2 after a restart");
    else
        rt_log("antilag: the driver has no VK_AMD_anti_lag: AMD Anti-Lag 2 unavailable");
    A.dev = c ? c->device : VK_NULL_HANDLE;
    A.cfg_seen = ~0u, A.want = 0, A.frames = 0, A.last_start_ns = 0, A.resets = 0;
    A.last_sleep_id = 0, A.sleep_strikes = 0;
    __atomic_store_n(&A.backoff_until, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&A.on, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&A.update, f, __ATOMIC_RELEASE);
    __atomic_store_n(&closing, 0, __ATOMIC_SEQ_CST);
}

// The menu's note under MKW_ANTILAG: 0 none, 1 after a restart (the driver has VK_AMD_anti_lag, but the device was made
// with the row off), 2 not available on this PC (no VK_AMD_anti_lag: not a Radeon driver, or one too old).
int vk_al_menu_state(void) {
    const VkCtx *c = vk_ctx();
    if (!c || strcmp(cfg_value("MKW_ANTILAG"), "on")) return 0;
    if (__atomic_load_n(&A.update, __ATOMIC_ACQUIRE)) return 0;
    return c->anti_lag_have && !c->has_anti_lag ? 1 : 2;
}

static void tell(VkAntiLagModeAMD mode, int staged, VkAntiLagStageAMD stage, uint64_t id) {
    VkAntiLagPresentationInfoAMD p = {.sType = VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD, .stage = stage,
                                      .frameIndex = id};
    VkAntiLagDataAMD d = {.sType = VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD, .mode = mode, .maxFPS = 0,
                          .pPresentationInfo = staged ? &p : NULL};
    A.update(A.dev, &d);
}

void vk_al_frame_start(uint64_t id) {
    if (!enter()) return;
    unsigned v = cfg_version();
    if (v != A.cfg_seen) {   // the setting, and Reflex's, read again when a setting changes
        A.cfg_seen = v;
        int asked = !strcmp(cfg_value("MKW_ANTILAG"), "on");
        int reflex = asked && strcmp(cfg_value("MKW_REFLEX"), "off") && vk_rfx_available();
        if (reflex && !A.on) rt_log("antilag: NVIDIA Reflex is running: AMD Anti-Lag 2 stays off");
        A.want = asked && !reflex;
    }
    int on = __atomic_load_n(&A.on, __ATOMIC_ACQUIRE);
    if (A.want != on) {
        if (!A.want) {
            A.last_start_ns = 0, A.last_sleep_id = 0, A.sleep_strikes = 0;
            __atomic_store_n(&A.backoff_until, 0, __ATOMIC_RELEASE);
            tell(VK_ANTI_LAG_MODE_OFF_AMD, 0, VK_ANTI_LAG_STAGE_INPUT_AMD, 0);   // once: the mode alone
        } else {
            __atomic_store_n(&A.first, id, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&A.on, on = A.want, __ATOMIC_RELEASE);
        rt_log("antilag: AMD Anti-Lag 2 %s (frame %llu)", on ? "on" : "off", (unsigned long long)id);
    }
    if (on) {
        uint64_t until = __atomic_load_n(&A.backoff_until, __ATOMIC_ACQUIRE);
        if (until) {
            if (id < until) {
                A.last_start_ns = plat_now_ns();
                leave();
                return;
            }
            __atomic_store_n(&A.backoff_until, 0, __ATOMIC_RELEASE);
            __atomic_store_n(&A.first, id, __ATOMIC_RELEASE);
            A.last_start_ns = 0;
        }
        if (A.sleep_strikes && A.last_sleep_id && id > A.last_sleep_id && id - A.last_sleep_id >= AL_STRIKE_RESET)
            A.sleep_strikes = 0;
        uint64_t t0 = plat_now_ns();
        if (A.last_start_ns && t0 > A.last_start_ns && t0 - A.last_start_ns >= AL_HITCH_NS) {
            // Reset driver's IIR frame-time filter after a long stall so it does not decay over dozens of frames.
            tell(VK_ANTI_LAG_MODE_OFF_AMD, 0, VK_ANTI_LAG_STAGE_INPUT_AMD, 0);
            __atomic_store_n(&A.first, id, __ATOMIC_RELEASE);
            if (++A.resets == 1 || A.resets % 32 == 0)
                rt_log("antilag: reset after %.1f ms frame gap (%llu resets)", (t0 - A.last_start_ns) / 1e6,
                       (unsigned long long)A.resets);
        }
        uint64_t p0 = perf_begin();
        tell(VK_ANTI_LAG_MODE_ON_AMD, 1, VK_ANTI_LAG_STAGE_INPUT_AMD, id);
        perf_end(PERF_PACE, p0);
        uint64_t t1 = plat_now_ns();
        uint64_t slept = t1 > t0 ? t1 - t0 : 0;
        if (slept >= AL_SLEEP_CAP_NS) {
            // Pause Anti-Lag with escalating backoff instead of re-enabling on the very next frame (avoids 350+ reset loops).
            uint32_t s = ++A.sleep_strikes;
            uint32_t pause = s == 1 ? AL_BACKOFF_BASE : s == 2 ? AL_BACKOFF_MID : AL_BACKOFF_MAX;
            A.last_sleep_id = id;
            __atomic_store_n(&A.backoff_until, id + pause, __ATOMIC_RELEASE);
            tell(VK_ANTI_LAG_MODE_OFF_AMD, 0, VK_ANTI_LAG_STAGE_INPUT_AMD, 0);
            __atomic_store_n(&A.first, id + pause, __ATOMIC_RELEASE);
            if (++A.resets == 1 || A.resets % 32 == 0)
                rt_log("antilag: reset after %.1f ms driver sleep; paused %u frames (%llu resets)", slept / 1e6,
                       pause, (unsigned long long)A.resets);
        }
        A.last_start_ns = t1;
        if (++A.frames % 3600 == 0) rt_log("antilag: %llu frames", (unsigned long long)A.frames);
    }
    leave();
}

void vk_al_present(uint64_t id) {
    if (!id || !enter()) return;
    // only a frame whose input stage the driver was given: not one simulated before the setting went on
    if (__atomic_load_n(&A.on, __ATOMIC_ACQUIRE) && !__atomic_load_n(&A.backoff_until, __ATOMIC_ACQUIRE) &&
        id >= __atomic_load_n(&A.first, __ATOMIC_ACQUIRE))
        tell(VK_ANTI_LAG_MODE_ON_AMD, 1, VK_ANTI_LAG_STAGE_PRESENT_AMD, id);
    leave();
}

int vk_al_active(void) {
    return __atomic_load_n(&A.update, __ATOMIC_ACQUIRE) != NULL && __atomic_load_n(&A.on, __ATOMIC_ACQUIRE) != 0 &&
           __atomic_load_n(&A.backoff_until, __ATOMIC_ACQUIRE) == 0;
}

void vk_al_shutdown(void) {
    if (!__atomic_load_n(&A.update, __ATOMIC_ACQUIRE)) return;
    __atomic_store_n(&closing, 1, __ATOMIC_SEQ_CST);
    // A driver call still running while the device is destroyed is invalid: wait for it, as vk_rfx_shutdown does. The
    // input stage waits a frame at most.
    uint64_t next_report = plat_now_ns() + 500000000ull;
    while (__atomic_load_n(&users, __ATOMIC_ACQUIRE)) {
        uint64_t now = plat_now_ns();
        if (now >= next_report) {
            rt_log("antilag: waiting for %d admitted call(s) before device destruction",
                   __atomic_load_n(&users, __ATOMIC_ACQUIRE));
            next_report = now + 1000000000ull;
        }
        plat_sleep_ms(1);
    }
    __atomic_store_n(&A.update, NULL, __ATOMIC_RELEASE);
    __atomic_store_n(&A.on, 0, __ATOMIC_RELEASE);
    A.last_start_ns = 0, A.last_sleep_id = 0, A.sleep_strikes = 0;
    __atomic_store_n(&A.backoff_until, 0, __ATOMIC_RELEASE);
    A.dev = VK_NULL_HANDLE;
}
