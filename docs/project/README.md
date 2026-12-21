# docs/project

The project's own documents: where it comes from, how fast it runs, what is next and what every release says.

| File | What it is |
|---|---|
| [research.md](research.md) | Initial research: the executable, Switch 2 hardware, every source used with its license, NVN2 against NVN1, shaders |
| [performance.md](performance.md) | How fast the game runs on real machines: how the figures are read and a summary by GPU, generated from `performance.tsv` |
| [igpu-perf-analysis.md](igpu-perf-analysis.md) | Consolidated `baseline1`–`baseline7` comparison, subsystem telemetry, Rounds 1–10 optimization summary, and open items on AMD Radeon 780M iGPU |
| [performance-recomplauncher.tsv](performance-recomplauncher.tsv) | RecompLauncher reviews as aggregates only, per release and per GPU (reviews, share with problems, race speed and fps of the logged races), written by the maintainers' review tool |
| [performance.tsv](performance.tsv) | One row per measured run (version, machine, resolution, race speed, frame times, source report), made from the report's `mkw.log` by `tools/docs/perf_runs.py add N` |
| [roadmap.md](roadmap.md), [roadmap.toml](roadmap.toml) | The open work in order of priority; the page is generated from the TOML (`tools/docs/roadmap.py`) |
| `release-template.md` | What every release's notes repeat (install, updating, known issues, reporting); `tools/build/notes.py` fills it with the version's section of `CHANGELOG.md` |
| [upscaling.md](upscaling.md) | DLSS, FSR 3.1, FSR 4, DLSS Frame Generation, FSR 3.1 frame generation, NVIDIA Reflex and AMD Anti-Lag 2: settings and how they hook into the game |
