#!/usr/bin/env python3
"""Launch mkw-recomp and log FPS, frame-time stutters, CPU%, GPU%, VRAM and RSS.

Why: gives a repeatable baseline in build/run/<NAME>.{log,frames.tsv,sys.tsv,summary.txt}
before making performance changes, using the runtime's own MKW_FRAMES per-present
timer together with low-overhead /proc and /sys/class/drm sampling.

Usage:
  uv run tools/run/baseline.py [NAME] [--exe PATH] [--interval 0.5] [-- ARG...]
  uv run tools/run/baseline.py --report NAME
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import paths  # noqa: E402


def find_default_exe(root: Path) -> Path | None:
    appimages = sorted((root / "build" / "release").glob("*.AppImage"))
    if appimages:
        return appimages[-1]
    for candidate in (root / "build" / "dist" / "linux" / "mkw", root / "build" / "mkw"):
        if candidate.is_file():
            return candidate
    return None


def find_amd_drm() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")):
        dev = Path(p).parent
        out["gpu_busy"] = Path(p)
        vram = dev / "mem_info_vram_used"
        if vram.is_file():
            out["vram_used"] = vram
        for t in sorted(dev.glob("hwmon/hwmon*/temp1_input")):
            out["gpu_temp"] = t
            break
        break
    return out


def read_cpu_totals() -> tuple[int, int]:
    """Return (busy_jiffies, total_jiffies) from /proc/stat."""
    with open("/proc/stat", "r", encoding="utf-8") as f:
        parts = f.readline().split()[1:]
    vals = [int(x) for x in parts]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    total = sum(vals)
    return total - idle, total


def read_proc_stat(pid: int) -> tuple[int, int] | None:
    """Return (cpu_jiffies, rss_bytes) for pid, or None if exited."""
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
            s = f.read()
        # comm can contain spaces/parens, so split after last ')'
        rest = s[s.rfind(")") + 2 :].split()
        utime, stime = int(rest[11]), int(rest[12])
        rss_pages = int(rest[21])
        return utime + stime, rss_pages * os.sysconf("SC_PAGE_SIZE")
    except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
        return None


def read_meminfo() -> tuple[float, float, float] | None:
    """Return (used_mb, total_mb, used_pct) from /proc/meminfo."""
    try:
        vals: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("MemTotal:", "MemAvailable:")):
                    k, v = line.split(":", 1)
                    vals[k] = int(v.strip().split()[0])  # kB
        if "MemTotal" not in vals or "MemAvailable" not in vals:
            return None
        total_mb = vals["MemTotal"] / 1024.0
        used_mb = (vals["MemTotal"] - vals["MemAvailable"]) / 1024.0
        used_pct = 100.0 * used_mb / total_mb if total_mb > 0 else 0.0
        return used_mb, total_mb, used_pct
    except (OSError, ValueError, IndexError):
        return None


def read_int(path: Path | None) -> int | None:
    if not path:
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def read_frame_intervals(frames_tsv: Path) -> list[float]:
    """Read frame intervals (ms) from MKW_FRAMES TSV."""
    if not frames_tsv.is_file():
        return []
    intervals: list[float] = []
    with open(frames_tsv, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\n").split("\t")
        col = None
        scale = 1.0
        for name, div in (("interval_us", 1000.0), ("interval_ms", 1.0), ("interval", 1.0), ("dt_ms", 1.0)):
            if name in header:
                col = header.index(name)
                scale = div
                break
        if col is None:
            # Fallback: first numeric-looking line check skipped if header unknown
            return []
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= col:
                continue
            try:
                ms = float(parts[col]) / scale
            except ValueError:
                continue
            if 0.0 < ms < 10_000.0:
                intervals.append(ms)
    return intervals


def read_sys_rows(sys_tsv: Path) -> dict[str, list[float]]:
    cols: dict[str, list[float]] = {
        "cpu_total": [],
        "cpu_proc": [],
        "rss_mb": [],
        "ram_used_mb": [],
        "ram_pct": [],
        "gpu_busy": [],
        "vram_mb": [],
        "gpu_temp_c": [],
    }
    if not sys_tsv.is_file():
        return cols
    with open(sys_tsv, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {k: header.index(k) for k in cols if k in header}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            for k, i in idx.items():
                if i < len(parts) and parts[i] != "":
                    try:
                        cols[k].append(float(parts[i]))
                    except ValueError:
                        pass
    return cols


def format_summary(name: str, frames_tsv: Path, sys_tsv: Path, log_path: Path) -> str:
    lines = [f"=== Baseline summary: {name} ==="]
    intervals = read_frame_intervals(frames_tsv)
    if intervals:
        total_s = sum(intervals) / 1000.0
        avg_ms = sum(intervals) / len(intervals)
        med_ms = pct(intervals, 50)
        p95_ms = pct(intervals, 95)
        p99_ms = pct(intervals, 99)
        p999_ms = pct(intervals, 99.9)
        max_ms = max(intervals)
        n = len(intervals)
        s33 = sum(1 for x in intervals if x > 33.33)
        s50 = sum(1 for x in intervals if x > 50.0)
        s100 = sum(1 for x in intervals if x > 100.0)
        s2x = sum(1 for x in intervals if x > med_ms * 2.0)
        lines += [
            f"Frames:     {n} over {total_s:.1f}s",
            f"FPS:        avg {1000.0/avg_ms:.1f} | med {1000.0/med_ms:.1f}"
            f" | 1% low {1000.0/p99_ms:.1f} | 0.1% low {1000.0/p999_ms:.1f}",
            f"Frame ms:   avg {avg_ms:.2f} | med {med_ms:.2f} | p95 {p95_ms:.2f}"
            f" | p99 {p99_ms:.2f} | max {max_ms:.2f}",
            f"Stutters:   >33.3ms: {s33} ({100*s33/n:.1f}%)"
            f" | >50ms: {s50} ({100*s50/n:.1f}%)"
            f" | >100ms: {s100} ({100*s100/n:.1f}%)"
            f" | >2x med: {s2x} ({100*s2x/n:.1f}%)",
        ]
    else:
        lines.append(f"Frames:     no interval data in {frames_tsv}")

    scols = read_sys_rows(sys_tsv)
    def stat(label: str, key: str, unit: str) -> str | None:
        v = scols.get(key)
        if not v:
            return None
        return f"{label:<12}avg {sum(v)/len(v):.1f}{unit} | p95 {pct(v, 95):.1f}{unit} | max {max(v):.1f}{unit}"

    for label, key, unit in (
        ("CPU total:", "cpu_total", "%"),
        ("CPU game:", "cpu_proc", "%"),
        ("GPU busy:", "gpu_busy", "%"),
        ("VRAM:", "vram_mb", " MB"),
        ("RAM used:", "ram_used_mb", " MB"),
        ("RAM %:", "ram_pct", "%"),
        ("RAM RSS:", "rss_mb", " MB"),
        ("GPU temp:", "gpu_temp_c", " C"),
    ):
        row = stat(label, key, unit)
        if row:
            lines.append(row)

    lines.append(f"Files:      {log_path.name}, {frames_tsv.name}, {sys_tsv.name}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch mkw-recomp and log a performance baseline.")
    ap.add_argument("name", nargs="?", default=None, help="Run name (default: baseline-YYYYMMDD-HHMMSS)")
    ap.add_argument("--exe", type=Path, default=None, help="Path to mkw binary or AppImage")
    ap.add_argument("--interval", type=float, default=0.5, help="System sampling interval in seconds")
    ap.add_argument("--no-mangohud", action="store_true", help="Do not wrap launch with MangoHud CSV logging")
    ap.add_argument("--no-memwatch", action="store_true", help="Do not run tools/run/memwatch.py alongside the game")
    ap.add_argument("--report", metavar="NAME", help="Only print summary for an existing baseline run")
    argv = sys.argv[1:]
    if "--" in argv:
        cut = argv.index("--")
        ours, extra = argv[:cut], argv[cut + 1 :]
    else:
        ours, extra = argv, []
    args = ap.parse_args(ours)

    run_dir = paths.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.report:
        name = args.report
        log_path = run_dir / f"{name}.log"
        frames_tsv = run_dir / f"{name}.frames.tsv"
        sys_tsv = run_dir / f"{name}.sys.tsv"
        print(format_summary(name, frames_tsv, sys_tsv, log_path), end="")
        return 0

    name = args.name or time.strftime("baseline-%Y%m%d-%H%M%S")
    exe = args.exe or find_default_exe(paths.ROOT)
    if not exe or not exe.is_file():
        print("Error: could not find mkw binary or AppImage. Pass --exe PATH.", file=sys.stderr)
        return 1

    log_path = run_dir / f"{name}.log"
    frames_tsv = run_dir / f"{name}.frames.tsv"
    sys_tsv = run_dir / f"{name}.sys.tsv"
    mem_tsv = run_dir / f"{name}.mem.tsv"
    summary_path = run_dir / f"{name}.summary.txt"

    env = os.environ.copy()
    env.setdefault("MKW_FRAMES", str(frames_tsv))
    env.setdefault("MKW_TRACE", "perf")
    env.setdefault("MKW_PERF_SLOW_MS", "50")

    cmd = [str(exe), *extra]
    mangohud = shutil.which("mangohud") if not args.no_mangohud else None
    if mangohud:
        mh_dir = run_dir / f"{name}.mangohud"
        mh_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault(
            "MANGOHUD_CONFIG",
            f"output_folder={mh_dir},log_duration=0,autostart_log=1,"
            "cpu_stats,gpu_stats,ram,vram,fps,frametime",
        )
        cmd = [mangohud, *cmd]

    drm = find_amd_drm()
    print(f"Launching: {' '.join(cmd)}")
    print(f"Logging to: {run_dir}/{name}.{{log,frames.tsv,sys.tsv,summary.txt}}")
    if mangohud:
        print(f"MangoHud CSV: {run_dir}/{name}.mangohud/")
    if drm:
        print(f"GPU sensor: {drm['gpu_busy']}")

    ncpu = os.cpu_count() or 1
    memwatch_proc: subprocess.Popen[bytes] | None = None
    with (
        open(log_path, "w", encoding="utf-8") as log_f,
        open(sys_tsv, "w", encoding="utf-8") as sys_f,
    ):
        sys_f.write("elapsed_s\tcpu_total\tcpu_proc\trss_mb\tram_used_mb\tram_pct\tgpu_busy\tvram_mb\tgpu_temp_c\n")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        memwatch_script = paths.ROOT / "tools" / "run" / "memwatch.py"
        if not args.no_memwatch and memwatch_script.is_file():
            memwatch_proc = subprocess.Popen(
                [sys.executable, str(memwatch_script), str(mem_tsv), "--log", str(log_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        t0 = time.monotonic()
        prev_busy, prev_total = read_cpu_totals()
        prev_proc = read_proc_stat(proc.pid)

        try:
            while proc.poll() is None:
                time.sleep(max(0.1, args.interval))
                elapsed = time.monotonic() - t0
                cur_busy, cur_total = read_cpu_totals()
                cur_proc = read_proc_stat(proc.pid)

                dt = max(1, cur_total - prev_total)
                cpu_total = 100.0 * (cur_busy - prev_busy) / dt
                cpu_proc = ""
                rss_mb = ""
                if cur_proc is not None and prev_proc is not None:
                    cpu_proc = f"{100.0 * ncpu * (cur_proc[0] - prev_proc[0]) / dt:.1f}"
                    rss_mb = f"{cur_proc[1] / (1024 * 1024):.1f}"
                elif cur_proc is not None:
                    rss_mb = f"{cur_proc[1] / (1024 * 1024):.1f}"

                mem = read_meminfo()
                ram_used = "" if mem is None else f"{mem[0]:.1f}"
                ram_pct = "" if mem is None else f"{mem[2]:.1f}"
                gpu_busy = read_int(drm.get("gpu_busy"))
                vram_b = read_int(drm.get("vram_used"))
                gpu_temp = read_int(drm.get("gpu_temp"))

                sys_f.write(
                    f"{elapsed:.2f}\t{cpu_total:.1f}\t{cpu_proc}\t{rss_mb}\t"
                    f"{ram_used}\t{ram_pct}\t"
                    f"{'' if gpu_busy is None else gpu_busy}\t"
                    f"{'' if vram_b is None else f'{vram_b / (1024 * 1024):.1f}'}\t"
                    f"{'' if gpu_temp is None else f'{gpu_temp / 1000.0:.1f}'}\n"
                )
                sys_f.flush()
                prev_busy, prev_total = cur_busy, cur_total
                prev_proc = cur_proc
        except KeyboardInterrupt:
            print("\nInterrupted; stopping game...", file=sys.stderr)
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        finally:
            if memwatch_proc is not None and memwatch_proc.poll() is None:
                memwatch_proc.terminate()
                try:
                    memwatch_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    memwatch_proc.kill()

    summary = format_summary(name, frames_tsv, sys_tsv, log_path)
    summary_script = paths.ROOT / "tools" / "run" / "summary.py"
    if summary_script.is_file() and log_path.is_file() and log_path.stat().st_size > 0:
        res = subprocess.run(
            [sys.executable, str(summary_script), str(log_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.stdout.strip():
            summary += f"\n--- tools/run/summary.py ---\n{res.stdout}"
    memwatch_script = paths.ROOT / "tools" / "run" / "memwatch.py"
    if memwatch_script.is_file() and mem_tsv.is_file() and mem_tsv.stat().st_size > 0:
        res = subprocess.run(
            [sys.executable, str(memwatch_script), "--report", str(mem_tsv)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.stdout.strip():
            summary += f"\n--- tools/run/memwatch.py ---\n{res.stdout}"
    summary_path.write_text(summary, encoding="utf-8")
    print()
    print(summary, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
