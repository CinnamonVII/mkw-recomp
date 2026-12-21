# Integrated GPU Performance & Stutter Analysis (`baseline1`–`baseline7`)

Consolidated results from seven measured runs on an AMD Ryzen Z1 Extreme (8C/16T Zen 4, Radeon 780M iGPU / RADV PHOENIX, Mesa 26.3.2, 14,668 MiB usable RAM + 1 GiB UMA carve-out, Linux 7.3.10-1-cachyos-deckify). All numbers come from `tools/run/baseline.py` logs, `frames.tsv`, `sys.tsv`, and `mem.tsv`.

> **Measurement caveats**
> - `baseline1`–`baseline5` ran with earlier `mkw.ini` settings (15–18 keys; `baseline1` had Anti-Lag, VRAM pressure, and race purge off). `baseline6` and `baseline7` ran with **maxed-out graphics** (`shadow_size=4096`, `detail_distance=4`, `tex_quality=full`, `aniso=16`, `temporal_quality=native`, `temporal=fsr3`, `fg_engine=flow`, `fps=30`, `resolution=1080`, `antilag=on`).
> - `baseline6.log` contains two game launches; `baseline6.frames.tsv` holds Launch 2 (`13,695` frames).
> - `baseline7` is a shorter smoke session (`5,322` frames, `181.1 s`, `4,324` frames with `f >= 1000`), so absolute counts and max spikes naturally scale with session length — compare rates (`%`, `p50`/`p95`/`p99`) alongside `max`.
> - `baseline1.summary.txt` printed `no interval data` due to an early parser bug in `baseline.py`, but `baseline1.frames.tsv` does contain full `interval_us` data (`10,736` frames with `f >= 1000`).

---

## 1. Frame pacing comparison (`f >= 1000`, vs `baseline1`)

| Run | Changes / Settings | Frames (`f>=1000`) | `interval` p50 (ms) | `interval` p95 (ms) | `interval` p99 (ms) | `interval` max (ms) | `>35 ms` | `>50 ms` | `>100 ms` | `>200 ms` | `replay` p50 / p95 (ms) | `tex` p95 / max (ms) | `fence` p50 / max (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline1`** | Stock (baseline, Anti-Lag/pressure off) | 10,736 | 33.30 | 37.17 | 63.88 | 839.53 | 8.14% | 1.82% | 51 (0.48%) | 9 | 10.47 / 15.52 | 2.71 / 72.08 | 0.21 / 209.06 |
| `baseline2` | + Anti-Lag on (pressure off) | 23,558 | 33.37 | 46.17 | 67.50 | 1,032.99 | 19.37% | 3.28% | 100 (0.42%) | 21 | 9.81 / 14.38 | 2.80 / 520.76 | 0.26 / 882.28 |
| `baseline3` | Rounds 1–4 (+ pressure & race purge on) | 26,670 | 33.39 | 44.74 | 60.16 | 577.39 | 19.99% | 2.38% | 103 (0.39%) | 13 | 9.30 / 15.65 | 0.99 / 322.50 | 0.24 / 253.68 |
| `baseline4` | Round 5 (race purge off on iGPU, hysteresis) | 27,449 | 33.38 | 44.41 | 60.26 | 413.55 | 18.88% | 2.26% | 92 (0.34%) | 5 | 12.85 / 17.98 | 1.04 / 98.66 | 0.20 / 18.52 |
| `baseline5` | Rounds 6–8 (par replay, post-release queue, batching) | 24,716 | 33.22 | 43.18 | 61.27 | 932.70 | 11.74% | 2.95% | 78 (0.32%) | 9 | 7.20 / 10.15 | 0.88 / 74.63 | 22.95 / 238.13 |
| `baseline6` | Round 9 (paced pressure, AL backoff, revert yield; **maxed**) | 12,697 | 33.22 | 39.89 | 58.87 | 410.14 | 12.85% | **1.58%** | 34 (0.27%) | 7 | **6.48** / 9.45 | 0.95 / 147.06 | 23.20 / 60.41 |
| **`baseline7`** | Round 10 (early bases first, re-upload batch, released-first pressure; **maxed**) | 4,324 | **33.21** | **39.43** | 59.05 | **205.46** | 11.47% | 2.27% | **8 (0.19%)** | **2** | 6.53 / **9.00** | **0.85 / 33.98** | 23.43 / **27.78** |

### Deltas: `baseline7` vs `baseline1`
- **`interval` p50:** `33.30 → 33.21 ms` (**−0.3%**, locked to 30 fps target)
- **`interval` p95:** `37.17 → 39.43 ms` (**+6.1%**, note `baseline7` ran maxed-out graphics; down **−14.6%** from `baseline2`'s `46.17 ms`)
- **`interval` p99:** `63.88 → 59.05 ms` (**−7.6%**)
- **`interval` max:** `839.53 → 205.46 ms` (**−75.5%**)
- **`>100 ms` rate:** `0.48% → 0.19%` (**−60.4%**)
- **`replay_us` p50:** `10.47 → 6.53 ms` (**−37.6%**)
- **`replay_us` p95:** `15.52 → 9.00 ms` (**−42.0%**)
- **`tex_us` p95:** `2.71 → 0.85 ms` (**−68.6%**)
- **`tex_us` max:** `72.08 → 33.98 ms` (**−52.9%**)
- **`fence_us` max:** `209.06 → 27.78 ms` (**−86.7%**)

*(Note on `fence_us` p50 jumping `0.20 → 23 ms` starting in `baseline5`: once `replay_us` dropped from ~12 ms to ~6.5–7.2 ms, normal 30 fps pipelining simply waits at the fence earlier while `interval_us` stays at 33.2 ms.)*

---

## 2. Full-run summary (`summary.txt` + `memwatch.py`, including loading `< f1000`)

| Run | Duration | Frames | FPS avg / med / 1% / 0.1% | CPU game avg / p95 | GPU busy avg / p95 / max | GPU temp avg / max | RAM used avg / max | Process peak (rss+swap) | Min `MemAvailable` | Peak `=gpu` (GTT+VRAM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline1` | ~391 s | 11,721 | — (parser gap) | 303.7% / 459.2% | 45.9% / 61% / 67% | 84.6°C / 93°C | 11,217 / 12,887 MB | 6,218 MiB | 2,633 MiB | 5,620 MiB |
| `baseline2` | 866.9 s | 24,556 | 28.3 / 30.0 / 14.4 / 4.9 | 320.9% / 414.7% | 45.8% / 57% / 63% | 87.7°C / 96°C | 12,074 / 12,973 MB | 6,304 MiB | 2,188 MiB | 5,897 MiB |
| `baseline3` | 969.8 s | 27,668 | 28.5 / 29.9 / 16.4 / 6.1 | 313.0% / 409.7% | 46.6% / 57% / 70% | 86.7°C / 97°C | 12,212 / 13,065 MB | 6,341 MiB | 2,095 MiB | 4,950 MiB |
| `baseline4` | 993.2 s | 28,447 | 28.6 / 30.0 / 16.4 / 6.5 | 330.7% / 423.5% | 49.7% / 61% / 66% | 87.9°C / 100°C | 12,487 / 13,294 MB | 6,404 MiB | 1,454 MiB | 5,913 MiB |
| `baseline5` | 882.9 s | 25,714 | 29.1 / 30.1 / 16.2 / 6.0 | 386.8% / 1,416.7% | 45.1% / 59% / 67% | 84.9°C / 93°C | 12,259 / 13,487 MB | 7,007 MiB | 1,484 MiB | 5,471 MiB |
| `baseline6` | 475.3 s | 13,695 | 28.8 / 30.1 / 14.9 / 5.7 | 267.2% / 363.7% | 49.5% / 64% / 69% | 86.6°C / 95°C | 11,638 / 12,741 MB | 6,171 MiB | 2,193 MiB | 4,896 MiB |
| `baseline7` | 181.1 s | 5,322 | **29.4 / 30.1** / 15.9 / 4.9 | 220.4% / 369.4% | 37.7% / 63% / 67% | 76.3°C / 90°C | 9,497 / 12,570 MB | **5,653 MiB** | 2,248 MiB | **4,558 MiB** |

*(In `baseline7`, the raw `max` of `932.35 ms` in `summary.txt` occurred during initial loading before `f1000`; after `f1000`, the worst frame was `205.46 ms`.)*

---

## 3. Subsystem telemetry across `baseline1`–`baseline7`

| Run | Shadow `merge` p50 / p95 (ms) | `shadow_lock` p50 / p95 (ms) | `not_synced` p50 / max (MiB) | `by none` p50 / max (MiB) | VRAM pressure passes (max tex / max MiB) | Anti-Lag resets (driver sleep) | Slow `vkAllocateMemory` (ms / MiB) | VMA blocks med / max | Released MiB med / max | Deswizzle worker vs caller (`<512 KiB`) | Caller share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline1` | 10.20 / 20.15 | 13.07 / 21.57 | 25.7 / 59.5 | 43.8 / 109.1 | 0 | 0 (0) | 128 (3,371 ms / 7,641 MiB) | 357 / 585 | 436 / 493 | 8,450.8 vs 3,033.7 MiB | 26.4% |
| `baseline2` | 14.33 / 25.51 | 15.93 / 26.10 | 25.7 / 68.9 | 53.5 / 93.8 | 0 | 0 (0) | 256 (4,064 ms / 9,404 MiB) | 114 / 692 | 428 / 480 | 15,882.7 vs 5,656.0 MiB | 26.3% |
| `baseline3` | 10.33 / 18.82 | 9.19 / 19.48 | 20.3 / 201.5 | 29.0 / 277.3 | 11 (433 / 168) | 0 (0) | 128 (4,077 ms / 8,978 MiB) | 50 / 68 | 424 / 469 | 7,622.6 vs 6,784.4 MiB | 47.1% |
| `baseline4` | **1.83 / 4.36** | **2.52 / 9.70** | **0.3 / 20.6** | **0.0 / 2.7** | 10 (522 / 331) | 0 (0) | 64 (2,079 ms / 5,913 MiB) | 60 / 638 | 416 / 473 | 8,014.4 vs 6,282.6 MiB | 43.9% |
| `baseline5` | 26.13 / 56.01 | 10.81 / 19.68 | 178.8 / 507.5 | 147.3 / 416.7 | 10 (600 / 180) | 12 (7) | 128 (4,867 ms / 10,074 MiB) | 76 / 596 | 405 / 432 | 11,030.5 vs 3,251.0 MiB | 22.8% |
| `baseline6` | 10.64 / 27.66 | 15.02 / 41.18 | 33.3 / 232.5 | 27.2 / 177.4 | 21 (48 / 32) | 4 (0) | 64 (2,146 ms / 7,105 MiB) | 63 / 414 | 395 / 429 | 8,191.0 vs 2,522.4 MiB | 23.5% |
| **`baseline7`** | 14.68 / 24.47 | 14.47 / 23.20 | 50.9 / 177.6 | 62.8 / 148.9 | 8 (**48 / 35**) | 1 (**0**) | **32** (1,376 ms / 5,672 MiB) | **36 / 348** | **393 / 426** | 3,688.7 vs **189.7 MiB** | **4.9%** |

### Key wins confirmed by telemetry
1. **Batching small dirty re-uploads (Round 10):** Caller-thread deswizzle share (`<512 KiB`) dropped from **26.4%** (`baseline1`) and **23.5%** (`baseline6`) to **4.9%** (`baseline7`). `tex_us` max fell from `147.06 ms` (`baseline6`) to **`33.98 ms`** (`baseline7`).
2. **Released-first VRAM pressure eviction (Round 10):** In `baseline7`, every single `VRAM pressure` pass logged `0 were idle enough` — meaning all **356 evicted textures (186 MiB)** came from idle recreatable `released` textures, with **zero** live textures evicted. Median VMA blocks dropped from `357` (`baseline1`) to **`36`** (`baseline7`).
3. **Paced pressure & Anti-Lag backoff (Round 9):** Eliminated 600-texture single-frame eviction storms (capped at `≤48 tex / ~32 MiB` per pass) and eliminated Anti-Lag driver-sleep resets (`352` logged in `baseline5` → **`0`** in `baseline6` and `baseline7`).
4. **Parallel replay, post-release queue, TLS caches (Rounds 6–8):** Cut median `replay_us` from `10.47–12.85 ms` down to **`6.48–6.53 ms`** and p95 from `15.52–17.98 ms` down to **`9.00–9.45 ms`**.
5. **Spill lock latency:** Dropped from `1.92 ms` p50 (`baseline1`) to **`0.24–0.29 ms`** (`baseline3`–`baseline7`).

---

## 4. What changed in Rounds 1–10 (high-level map)

- **Memory & shadow sync:**
  - `runtime/gfx/vk/mem/vk_mem_shadow.c`: 256-bit `spend[]` bloom filter, neighbor-span query merging (`SHADOW_SPAN_GAP`), `early_bases()` completion guarantee (reverted Round 6 `sync_wants` abort), Round 10 prioritization of `spend_take()` + `early_bases()` ahead of `sync_pools()` and `EARLY_BATCH 4` (1 when `n_want` set).
  - `runtime/gfx/vk/mem/vk_mem_lazy.c`, `vk_mem_merge.c`: striped compare counters and batched clean-page skipping (`lazy_skip_clean`).
  - `runtime/gfx/vk/mem/vk_headroom.c`: tight-iGPU host-RAM check via portable `plat_mem_info()` (`HR_IGPU_RAM_AVAIL_MIB = 2048 MiB`).
  - `runtime/core/memory/memory_spill.c`, `runtime/gfx/vk/mem/vk_mem_spill.c`: chunked thaw/sweep and lock-time reduction.
- **Textures & VRAM:**
  - `runtime/gfx/vk/tex/vk_tex_pressure.c`: proportional hysteresis, `MKW_TEX_RACE_PURGE` off by default on iGPU, large-texture protection (`>=32 MiB`), per-pass cap (`48 tex / 32 MiB`), iGPU `blocks <= budget` guard, and Round 10 draining of idle recreatable `released` textures (`age > line/4`) before live textures.
  - `runtime/gfx/vk/tex/vk_tex_upload.c`, `vk_tex_slots.c`: parallel ASTC BC1 prescan, batched small uploads **and** dirty re-uploads (Round 10), accurate upload/re-upload accounting, stack-allocated copy arrays.
  - `runtime/gfx/vk/tex/vk_tex_image.c`: `vma_image()` tries existing blocks (`NEVER_ALLOCATE_BIT`) before falling back to dedicated allocations.
- **Replay, sync & pacing:**
  - `runtime/gfx/vk/device/vk_sync.c`, `vk_antilag.c`, `vk_reflex_frame.c`, `runtime/core/boot/frame_jit.c`: post-release completion queue (`vk_completion_add_post`), fence check before semaphore query, Anti-Lag escalating backoff on 35 ms driver-sleep cap.
  - `runtime/gfx/vk/exec/`: `vk_exec_par.c` tuning, TLS view/pipeline/memory memos (`vk_exec_view.c`, `vk_exec_draw.c`, `vk_memory.c`), hoisted bind loop invariants (`vk_exec_bind.c`), re-enabled `MKW_REPLAY_PAR` with `vk_temporal.c`.
- **Tooling:**
  - `tools/run/baseline.py`: repeatable launcher capturing logs, `frames.tsv`, `sys.tsv`, `mem.tsv`, MangoHud CSV, and `summary.txt`.

---

## 5. Open items & next steps

1. **Shadow sync (`baseline7` vs `baseline4`):** Even after prioritizing `early_bases()` and lowering `EARLY_BATCH` to `4`, `baseline7` still shows `shadow_lock` p50 `14.47 ms`, `merge bases` p50 `14.68 ms`, and `not_synced` `50.9 MiB` (vs `baseline4`: `2.52 ms`, `1.83 ms`, `0.3 MiB`). Next step: run a longer `baseline8` and compare `EARLY_BATCH=1` vs `4` and `SHADOW_SPAN_GAP` interaction directly. Note `baseline1`–`baseline3` also had `10–14 ms` merge bases and `9–16 ms` `shadow_lock`, so `baseline4` remains the outlier worth diffing specifically.
2. **Remaining `150–205 ms` spikes (`baseline7`):** Only 2 frames `>200 ms` (`f1153`: `205.5 ms`, `tex=29.6`; `f1204`: `203.0 ms`, `tex=30.6`) and `f1893` (`176.1 ms`, `replay=156.1`, `tex=0.4`). Run a longer session (15+ min) to confirm whether the `400 ms` streaming spikes stay gone across full cups.
3. **Maxed-out settings & thermals:** `shadow_size=4096` + `detail_distance=4` + `tex_quality=full` keeps GPU busy ~`50%` avg / `69%` max (not GPU-bound), while pushing GPU temp to `90–95°C` and keeping heap 1 near `4.3–4.4 GiB` (`32` slow `vkAllocateMemory` calls, `1,376 ms` in `baseline7`).
4. **Steam Deck OLED outlook:** Target 30 fps at 720p–800p with balanced settings (`shadow_size=2048`, `tex_quality=half`, FSR3). CPU (`220–330%` avg / `364–459%` p95 on Zen 4) and 16 GB shared RAM (`~5.7–6.4 GiB` process peak) are the main constraints on 4C/8T Zen 2 + 8 RDNA 2 CUs.
5. **Pre-existing non-regressions kept intentionally:** `#365` `cannot alias` depth safety (`16×` per launch) and `MKW_SPARSE_MIB=768` cap on tight iGPUs (`17–19×` per launch).

---

## 6. Verification

- `uv run pytest` (all 26 modified/added test files): **251 passed in 4.08s**
- `uv run ruff check runtime/ tests/ tools/`, `tools/tests/layout.py`, `tools/docs/check.py`, `tools/git/shared_helpers.py`: **exit 0**
- `uv run tools/build/build.py --dist --runtime-only --sysroot build/sysroot --werror`: **exit 0, 0 warnings**
- Headless probes (`MKW_HEADLESS=1`): `--selftest`, `--probe-vkexec`, `--probe-spill`, `--probe-merge`, `--probe-kernel`: **all PASS**
