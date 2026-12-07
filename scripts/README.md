# scripts/

Maintainer tooling for dispenso's own development: benchmarking, revision comparisons, releases
and landing pull requests. **None of it is part of dispenso's API, and none of it is stable.** The
scripts' names, options, output formats and behaviour change from release to release, often with
no notice in the CHANGELOG, and a script can be removed when its job is done or done differently.
The same holds for `.github/scripts/`.

What is stable is the C++ library: the headers under `dispenso/` and its CMake package. If you
build something on top of a script here (a CI job, a results pipeline), copy the script into your
own tree and pin it, or depend on the files it reads and writes rather than on its command line.

You are welcome to use them, for example to reproduce the published benchmarks on your own
hardware ([BENCHMARKING.md](BENCHMARKING.md) shows how). Fixes and improvements are welcome too.

## What is here

| Script | Purpose |
|---|---|
| `run_benchmarks.py` | Builds (with `--build`) and runs the benchmarks and writes one JSON file with machine information. `android_device.py` is its `--adb` backend. |
| `generate_plotly_benchmarks.py` | Turns runner JSON files into the self-contained HTML dashboard. |
| `compare_benchmarks.py` | Side-by-side comparison of two or more runner JSON files. |
| `compare_refs.py` | Builds two git revisions and compares their benchmarks in interleaved rounds on this machine. |
| `compare_main_tip.sh`, `compare_main_tip.ps1` | Unattended wrappers around `compare_refs.py` for macOS/Linux and Windows. |
| `cloud_compare.sh`, `gcp_compare.py` | Run those comparisons on cloud VMs. |
| `profile_windows.py`, `timed_stress_windows.py` | Windows profiling (WPR) and flake counting under load for two revisions. |
| `run_tuning_experiment.py` | Sweeps thread-pool tuning constants across benchmarks. |
| `release.py` | Checks that the version is consistent everywhere, then tags a release. |
| `update_package_managers.py` | Updates the Conan, vcpkg, Homebrew and MacPorts recipes for a new release. |
| `land_stack.py` | Lands a chain of stacked pull requests in one push (used by `.github/workflows/land-stack.yml`). |
| `tests/` | Unit tests for the scripts. |
