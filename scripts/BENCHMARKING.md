# Benchmark Generation Guide

This guide covers building dispenso benchmarks and generating an interactive
performance dashboard across Linux, Mac, and Windows.

The scripts used here are maintainer tooling and change between releases; see
[README.md](README.md).

## Prerequisites

None beyond a C++ toolchain, CMake, and Python 3. The dashboard generator
(`generate_plotly_benchmarks.py`) uses only the Python standard library and
emits a self-contained HTML file with Plotly.js loaded from a CDN.

## Quick Start (Build + Run)

The simplest way to build and run benchmarks is with `run_benchmarks.py --build`:

```bash
# Build and run all benchmarks
python3 scripts/run_benchmarks.py --build \
  -o docs/benchmark_results/my-platform.json

# Build and run only pipeline benchmark
python3 scripts/run_benchmarks.py --build -B pipeline \
  -o docs/benchmark_results/my-platform.json

# Use a custom compiler
python3 scripts/run_benchmarks.py --build \
  --cmake-args="-DCMAKE_CXX_COMPILER=g++-13" \
  -o docs/benchmark_results/my-platform.json

# Clean rebuild with custom build directory
python3 scripts/run_benchmarks.py --build --clean \
  -b /tmp/dispenso-bench \
  -o docs/benchmark_results/my-platform.json
```

The script auto-detects your platform (e.g., `linux-threadripper-96c`,
`macos-m4-12c`) and includes it in the output. Override with `--platform`:

```bash
python3 scripts/run_benchmarks.py --build \
  --platform my-custom-label \
  -o docs/benchmark_results/my-custom-label.json
```

### Build Flags

| Flag | Description |
|------|-------------|
| `--build` | Enable cmake configure + build before running |
| `--build-dir` / `-b` | Build directory (default: `/tmp/dispenso-build`) |
| `--source-dir` / `-s` | Dispenso source root (default: auto-detected) |
| `--jobs` / `-j` | Parallel build jobs (default: all cores) |
| `--clean` | Wipe build directory before configuring |
| `--cmake-args` | Extra cmake flags (repeatable) |

## Per-Platform Manual Build

If you prefer to configure and build manually, or need to pass
platform-specific options not covered by `--cmake-args`:

### Linux

```bash
mkdir /tmp/dispenso-bench && cd /tmp/dispenso-bench
cmake <path-to-dispenso> \
  -DDISPENSO_BUILD_TESTS=OFF \
  -DDISPENSO_BUILD_BENCHMARKS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/g++ \
  -DFETCHCONTENT_SOURCE_DIR_TASKFLOW=~/dispenso_deps/taskflow-3.11.0
cmake --build . -j$(nproc)
```

### Mac

```bash
mkdir /tmp/dispenso-bench && cd /tmp/dispenso-bench
cmake <path-to-dispenso> \
  -DDISPENSO_BUILD_TESTS=OFF \
  -DDISPENSO_BUILD_BENCHMARKS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 \
  -DFETCHCONTENT_SOURCE_DIR_TASKFLOW=~/dispenso_deps/taskflow-3.11.0
cmake --build . -j$(sysctl -n hw.ncpu)
```

If using Homebrew GCC instead of Xcode clang, add:
```
  -DCMAKE_CXX_COMPILER=g++-13
```

### Windows

```bat
mkdir C:\tmp\dispenso-bench && cd C:\tmp\dispenso-bench
cmake <path-to-dispenso> ^
  -DDISPENSO_BUILD_TESTS=OFF ^
  -DDISPENSO_BUILD_BENCHMARKS=ON ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CXX_STANDARD=20 ^
  -DFETCHCONTENT_SOURCE_DIR_TASKFLOW=C:\dispenso_deps\taskflow-3.11.0
cmake --build . --config Release -j
```

Then run benchmarks against the existing build:

```bash
python3 scripts/run_benchmarks.py \
  -b /tmp/dispenso-bench \
  -o docs/benchmark_results/<platform-name>.json
```

## Step 1: Run Benchmarks

After building (either via `--build` or manually), run all benchmarks and
capture results as JSON:

```bash
python3 scripts/run_benchmarks.py \
  -b /tmp/dispenso-bench \
  -o docs/benchmark_results/<platform-name>.json
```

Where `<platform-name>` is a descriptive identifier like `linux-threadripper-96c`,
`macos-m4-12c`, `windows-zen4-24c`, etc. (auto-detected if omitted).

Besides `machine_info` (CPU, memory, compiler, dependency versions) the JSON
records `provenance`: the git revision of the source tree the build was
configured from (`git describe` and full SHA), whether it had uncommitted
changes (and which tracked files), whether this run built the binaries, and
the command line. Since result files are published, the tree's location is
not recorded and paths on the command line are reduced to file names. Commit
before publishing measurements so the revision identifies what was measured.

A published file may also carry `machine_info.run_notes`, a sentence or two the
dashboard shows as a "Run Setup" card. Add it by hand whenever the published
numbers depend on something a plain run would not reproduce: a non-default
kernel or firmware setting, or results assembled from several runs (a suite
rerun merged in, or a statistic over rounds), and say why.

### Run Options

- `-B <regex>` — filter which benchmark executables to run
  (e.g. `-B "pipeline|simple_pool"`)
- `-f <pattern>` — filter individual test cases within benchmarks
  (passed to `--benchmark_filter`)
- `--include-reference` — also run `_reference` benchmarks, which are skipped
  by default (see "Which dispenso benchmarks to publish" below)
- `--min-time <seconds>` — minimum time per benchmark
- `-p <name>` — override auto-detected platform identifier

## Step 2: Generate the Interactive Dashboard

Turn one or more JSON result files into a single self-contained HTML
dashboard with interactive charts, dark/light theme, sidebar navigation,
and per-platform switching:

```bash
# Single platform
python3 scripts/generate_plotly_benchmarks.py \
  docs/benchmark_results/<platform-name>.json \
  -o docs/benchmarks/index.html

# Multiple platforms in one dashboard (switch between them in the UI).
# This is the command that produces the published dashboard:
python3 scripts/generate_plotly_benchmarks.py \
  docs/benchmark_results/linux_x64.json \
  docs/benchmark_results/windows_x64.json \
  docs/benchmark_results/macos_arm64.json \
  docs/benchmark_results/android_arm64.json \
  -o docs/benchmarks/index.html
```

The generator reads the embedded machine info to label each platform, so no
separate compose or landing-page step is needed. `-o` defaults to
`/tmp/dispenso-benchmarks.html` if omitted.

Input order matters: platforms appear in the dashboard in the order given, and
the output is byte-identical only for the same inputs in the same order. To
regenerate the published `docs/benchmarks/index.html` (for example after
changing the generator), pass the files in the order above -- linux_x64,
windows_x64, macos_arm64, android_arm64 -- not `docs/benchmark_results/*.json`,
whose alphabetical order differs. Regenerating with an unchanged generator and
unchanged results should leave `git diff docs/benchmarks/index.html` empty.

## Comparing two revisions

`scripts/compare_refs.py` measures a change rather than publishing a platform:
it builds a baseline revision (default `main`) and a candidate (default
`HEAD`) side by side, runs both in interleaved rounds (alternating which goes
first), and writes `summary.md` and a `.zip` bundle of the raw results to bring
back for analysis. Rerunning the same command resumes where it stopped.

```bash
python3 scripts/compare_refs.py                          # main vs HEAD, 3 rounds
python3 scripts/compare_refs.py -B "simple_for|nested_pool" --rounds 5
```

Both revisions come from `--repo`: this checkout by default, or a path, URL or
git bundle, so an unpushed branch can be compared on another machine:

```bash
git bundle create dispenso.bundle main my-branch          # on the dev machine
python3 compare_refs.py --repo dispenso.bundle --candidate my-branch   # elsewhere
```

(`compare_refs.py` and `run_benchmarks.py` must sit in the same directory; take
them from the candidate's `scripts/`.) Only dispenso's own rows run by default,
since the competitor libraries are the same on both sides; `--all-cases` runs
every row. The power setup is checked and recorded, never changed: the cpufreq
governor and per-package thermal throttle counters on Linux, Low Power Mode and
battery on macOS, the active power plan on Windows. `--summarize WORK_DIR`
prints the table for an existing work directory.

### One command per platform

Three wrappers run `compare_refs.py` with every row (`--all-cases`), check the
tools it needs and fetch Taskflow when it is missing. Each compares `main` with
`HEAD` unless told otherwise (a bundle has no `HEAD`: name the branch with
`--candidate`) and leaves one `.zip` to bring back; rerun with the same
work directory to resume. folly rows are left out (`-DBENCHMARK_WITHOUT_FOLLY=ON`),
since folly is rarely installed off Linux.

| Platform | Command | Notes |
|---|---|---|
| macOS, Linux | `scripts/compare_main_tip.sh --repo dispenso.bundle --candidate my-branch` | TBB from `brew install tbb` / `apt install libtbb-dev` |
| Windows | `powershell -ExecutionPolicy Bypass -File scripts\compare_main_tip.ps1 -Repo dispenso.bundle -Candidate my-branch` | Visual Studio 2022 C++ workload; TBB from vcpkg (`vcpkg install tbb:x64-windows`, `VCPKG_ROOT` set) |
| Ubuntu cloud VM | `sudo scripts/cloud_compare.sh dispenso.bundle --candidate my-branch` | installs packages, runs as a systemd service that resumes after a reboot or a spot eviction (keep the disk: Azure's Deallocate policy); `--upload CMD` runs `CMD <zip>` when done |

Pass `--baseline` (PowerShell: `-Baseline`) for another baseline and `-B REGEX`
to run fewer benchmarks.

### On Google Cloud spot VMs

`scripts/gcp_compare.py` runs the same comparison unattended on a spot VM
(Ubuntu x86-64 or Arm, Windows Server, FreeBSD) and brings the zip back through
a Cloud Storage bucket. It takes no keys: it uses your `gcloud auth login` here,
and the VM a service account that may write only to that bucket. Once per
project:

    scripts/gcp_compare.py setup  --project P --region us-central1 --bucket B
    scripts/gcp_compare.py verify --project P --bucket B

Then per run (`--smoke` runs every step in a few minutes, on a small VM first):

    scripts/gcp_compare.py launch --project P --zone us-central1-a --bucket B \
        --machine-type c4d-standard-384 --os ubuntu --bundle dispenso.bundle \
        -- --candidate my-branch
    scripts/gcp_compare.py status --project P --zone us-central1-a --bucket B --run RUN
    scripts/gcp_compare.py finish --project P --zone us-central1-a --bucket B --run RUN

The VM runs the tests, then the comparison, uploading progress as it goes, and
powers itself off when it ends, on success or failure; `--max-hours` (default
6) stops a hung run. A spot eviction stops it with its disk kept, and `resume`
continues the run. A stopped VM still pays for its disk, so `finish` fetches
the results and deletes the VM; `list` shows any dispenso VMs left.

## Which dispenso benchmarks to publish

The published dashboard is read by people deciding whether to use dispenso,
so each comparison with other libraries uses the dispenso method we recommend
for that workload, chosen by measurement. The competitive thread-scaling
suites (simple_for, summing_for, nested_for) publish exactly one dispenso
line: the benchmark named for the suite in `_OFFICIAL_DISPENSO` in
`generate_plotly_benchmarks.py`, whose source comment says why its method is
the recommended one. If that benchmark changes, update the map; the generator
fails rather than publish a chart without dispenso.

Showing more than one dispenso method is worthwhile where it illustrates a
real choice for users -- kStatic vs kAdaptive chunking in locality, plain vs
bulk scheduling in the pool benchmarks, blocking vs cascaded parallel_for --
but not as a matter of course. Every case costs benchmarking time on every
platform and adds clutter to the charts, so a variant that does not teach a
reader something should not be registered at all, rather than run and hidden.

A benchmark worth keeping for development but not for publication -- a
deliberately weaker configuration kept to show what the recommended one gains,
or an alternative under evaluation -- ends its function name in `_reference`
(`BM_dispenso_static_reference`). The dashboard generator never charts these.

## Notes

- Build directories should be in `/tmp` (or equivalent) to avoid polluting
  the source tree
- Taskflow must be available locally (FetchContent fallback requires internet)
- The libcoro comparison is opt-in: pass `-DBENCHMARK_WITH_LIBCORO=ON` to enable
  it. It is off by default so benchmark builds do not fetch from GitHub, and it
  uses a locally installed or `DISPENSO_DEPS_DIR`/`~/dispenso_deps` copy when
  one is available
- The benchmark runner automatically collects machine info (CPU, cores, memory)
  and includes it in the JSON output
- Platform identifiers are auto-detected from machine info when not specified
- `run_benchmarks.py` and `compare_refs.py` build with `-falign-loops=64` (GCC
  and Clang, when the compiler accepts it), recorded with the CMake arguments.
  Without it, tight-loop timings move by up to 50% with code placement alone, so
  an unrelated change can look like a speedup or a regression. Pass
  `--no-align-loops` to build without it.
- The dashboard embeds the result data directly; Plotly.js itself is loaded
  from a CDN, so viewing the HTML requires internet access
