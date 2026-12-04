#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Benchmark runner for dispenso.

This script discovers and runs the dispenso benchmarks, collecting results
into a JSON file that includes machine information for reproducibility.

Usage:
    python run_benchmarks.py                          # run only (existing build)
    python run_benchmarks.py --build                  # build + run all
    python run_benchmarks.py --build -B pipeline      # build + run matching
    python run_benchmarks.py --build --cmake-args="-DCMAKE_CXX_COMPILER=g++-13"

The output JSON can then be processed by generate_plotly_benchmarks.py to
create an interactive HTML dashboard.

Requirements:
    None (uses only the Python standard library)
"""

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).parent
DEFAULT_SOURCE_DIR = SCRIPT_DIR.parent
DEFAULT_BUILD_DIR = Path(tempfile.gettempdir()) / "dispenso-build"


ALIGN_LOOPS_FLAG = "-falign-loops=64"


def with_loop_alignment(cmake_args: Optional[List[str]]) -> List[str]:
    """cmake_args with -falign-loops=64 added to CMAKE_CXX_FLAGS, where the compiler takes it.

    Tight-loop timings move by up to 50% with code placement alone (a change elsewhere shifts a
    hot loop across a fetch boundary); aligning every loop to 64 bytes removes most of that, so an
    A/B measures the change rather than where the linker put it. Probed with the compiler the
    build will use, with -Werror, so a compiler that only warns about the flag is left alone.
    """
    args = list(cmake_args or [])
    if platform.system() == "Windows" or any(ALIGN_LOOPS_FLAG in a for a in args):
        return args
    compiler = os.environ.get("CXX", "c++")
    for a in args:
        m = re.match(r"-DCMAKE_CXX_COMPILER(?::\w+)?=(.+)", a)
        if m:
            compiler = m.group(1)
    try:
        probe = subprocess.run(
            [compiler, ALIGN_LOOPS_FLAG, "-Werror", "-fsyntax-only", "-x", "c++", "-"],
            input="int main() { return 0; }\n", capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return args
    if probe.returncode != 0:
        return args
    for i, a in enumerate(args):
        m = re.match(r"(-DCMAKE_CXX_FLAGS(?::\w+)?=)(.*)", a)
        if m:
            args[i] = f"{m.group(1)}{m.group(2)} {ALIGN_LOOPS_FLAG}".replace("= ", "=")
            return args
    return args + [f"-DCMAKE_CXX_FLAGS={ALIGN_LOOPS_FLAG}"]


def get_machine_info() -> Dict[str, Any]:
    """Gather machine information for benchmark context."""
    info = {
        "timestamp": datetime.now().isoformat(),
        "platform": platform.system(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }

    # Try to get more detailed CPU info
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r") as f:
                cpuinfo = f.read()
            # Extract model name
            match = re.search(r"model name\s*:\s*(.+)", cpuinfo)
            if match:
                info["cpu_model"] = match.group(1).strip()
            # Arm kernels list no model name, only implementer and part numbers; lscpu maps
            # those to names (Neoverse-N1, ...).
            if "cpu_model" not in info:
                lscpu = subprocess.run(["lscpu"], capture_output=True, text=True)
                vendor = re.search(r"^Vendor ID:\s*(.+)$", lscpu.stdout, re.M)
                model = re.search(r"^Model name:\s*(.+)$", lscpu.stdout, re.M)
                if model:
                    name = model.group(1).strip()
                    if vendor and vendor.group(1).strip() not in name:
                        name = f"{vendor.group(1).strip()} {name}"
                    info["cpu_model"] = name
            # Count cores
            info["cpu_cores"] = cpuinfo.count("processor\t:")
            # Get cache info
            match = re.search(r"cache size\s*:\s*(.+)", cpuinfo)
            if match:
                info["cache_size"] = match.group(1).strip()
        except Exception as e:
            info["cpu_info_error"] = str(e)

        # Memory info
        try:
            with open("/proc/meminfo", "r") as f:
                meminfo = f.read()
            match = re.search(r"MemTotal:\s*(\d+)", meminfo)
            if match:
                info["memory_kb"] = int(match.group(1))
                info["memory_gb"] = round(int(match.group(1)) / 1024 / 1024, 1)
        except Exception:
            pass

    elif platform.system() == "Darwin":  # macOS
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                info["cpu_model"] = result.stdout.strip()

            result = subprocess.run(
                ["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True
            )
            if result.returncode == 0:
                info["cpu_cores"] = int(result.stdout.strip())

            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            )
            if result.returncode == 0:
                mem_bytes = int(result.stdout.strip())
                info["memory_gb"] = round(mem_bytes / 1024 / 1024 / 1024, 1)
        except Exception as e:
            info["cpu_info_error"] = str(e)

    elif platform.system() == "FreeBSD":
        for key, field in (("hw.model", "cpu_model"), ("hw.ncpu", "cpu_cores"),
                           ("hw.physmem", "memory_bytes")):
            try:
                result = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
                if result.returncode == 0 and result.stdout.strip():
                    value = result.stdout.strip()
                    info[field] = int(value) if field != "cpu_model" else value
            except Exception as e:
                info["cpu_info_error"] = str(e)
        if "memory_bytes" in info:
            info["memory_gb"] = round(info.pop("memory_bytes") / 1024 / 1024 / 1024, 1)

    elif platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            info["cpu_model"] = winreg.QueryValueEx(key, "ProcessorNameString")[0]
            winreg.CloseKey(key)
        except Exception:
            pass

        try:
            result = subprocess.run(
                ["wmic", "computersystem", "get", "totalphysicalmemory"],
                capture_output=True,
                text=True,
            )
            lines = result.stdout.strip().split("\n")
            if len(lines) > 1:
                mem_bytes = int(lines[1].strip())
                info["memory_gb"] = round(mem_bytes / 1024 / 1024 / 1024, 1)
        except Exception:
            pass

        info["cpu_cores"] = os.cpu_count()

    if not info.get("cpu_cores"):
        info["cpu_cores"] = os.cpu_count()
    return info


# Marketing noise that appears in CPU model strings but carries no information
# about which part it is.
_CPU_MODEL_NOISE = re.compile(
    r"\((?:r|tm)\)|\b(?:cpu|processor|core\(s\)|genuine|authentic|"
    r"technologies|technology|inc|corp|corporation|ltd|amd|intel|apple)\b",
    re.IGNORECASE,
)


def slugify_cpu_model(cpu_model: str) -> str:
    """Reduce a CPU model string to the part that identifies the silicon.

    Keeps the SKU when the vendor reports one and the generation when that is
    all there is, which is the useful distinction for reproducing a benchmark:

        "Intel(R) Xeon(R) Gold 6450C"    -> xeon-gold-6450c
        "AMD EPYC-Genoa Processor"       -> epyc-genoa
        "Apple M4 Pro"                   -> m4-pro
        "AMD Ryzen 9 7950X 16-Core..."   -> ryzen-9-7950x
    """
    # Clock speed and core-count suffixes are recorded separately.
    text = re.split(r"\s+@|\s+\d+-core", cpu_model, maxsplit=1, flags=re.IGNORECASE)[0]
    text = _CPU_MODEL_NOISE.sub(" ", text)
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "unknown"


def generate_platform_id(machine_info: Dict[str, Any]) -> str:
    """Generate a human-readable platform identifier from machine info.

    Examples: linux-epyc-genoa-166c, macos-m4-pro-12c, windows-xeon-gold-6450c-60c
    """
    system = machine_info.get("platform", "unknown").lower()
    if system == "darwin":
        system = "macos"

    cores = machine_info.get("cpu_cores") or machine_info.get("cpu_count") or 0
    cpu_id = slugify_cpu_model(machine_info.get("cpu_model", ""))

    return f"{system}-{cpu_id}-{cores}c"


def _parse_cmake_cache(cache_path: Path, var_map: list) -> Dict[str, str]:
    """Parse CMakeCache.txt for specified variables.

    Args:
        cache_path: Path to CMakeCache.txt
        var_map: List of (cmake_var, label) tuples

    Returns:
        Dict mapping labels to their values.
    """
    info: Dict[str, str] = {}
    try:
        cache = cache_path.read_text()
        for var, label in var_map:
            match = re.search(rf"^{re.escape(var)}:\w+=(.+)", cache, re.MULTILINE)
            if match:
                val = match.group(1).strip()
                if val:
                    info[label] = val
    except Exception:
        pass
    return info


def _parse_compiler_cmake(cmake_files_dir: Path, var_map: list) -> Dict[str, str]:
    """Parse CMakeCXXCompiler.cmake for compiler ID and version.

    Args:
        cmake_files_dir: Path to CMakeFiles/ directory
        var_map: List of (cmake_var, label) tuples to look for

    Returns:
        Dict mapping labels to their values.
    """
    info: Dict[str, str] = {}
    if not cmake_files_dir.is_dir():
        return info
    for child in cmake_files_dir.iterdir():
        compiler_cmake = child / "CMakeCXXCompiler.cmake"
        if compiler_cmake.exists():
            try:
                text = compiler_cmake.read_text()
                for var, label in var_map:
                    match = re.search(rf'set\({re.escape(var)}\s+"([^"]+)"\)', text)
                    if match:
                        info[label] = match.group(1)
            except Exception:
                pass
            break
    return info


def _build_compiler_summary(info: Dict[str, str]) -> str:
    """Assemble a human-readable compiler summary string."""
    parts = []
    if "compiler_id" in info:
        parts.append(info["compiler_id"])
    if "compiler_version" in info:
        parts.append(info["compiler_version"])
    if "build_type" in info:
        parts.append(info["build_type"])
    if "cxx_standard" in info:
        parts.append(f"C++{info['cxx_standard']}")
    return " ".join(parts) if parts else ""


def _find_cmake_root(build_dir: Path) -> Optional[Path]:
    """Locate the CMake build root (handles build_dir pointing at bin/)."""
    for candidate in [build_dir, build_dir.parent]:
        if (candidate / "CMakeCache.txt").exists():
            return candidate
    return None


def _git_output(source_dir: Path, *args: str, strip: bool = True) -> Optional[str]:
    """Run a git command in source_dir; return its stdout, or None on failure."""
    try:
        result = subprocess.run(
            ["git", "-C", str(source_dir), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() if strip else result.stdout


def _strip_dirs(arg: str) -> str:
    """Reduce any path in a command-line argument to its file name.

    Results are published, and directories reveal user names and machine
    layout. A value counts as a path when it is absolute or exists, so
    benchmark filters such as BM_foo/1 are kept. "--opt=value" (also nested,
    as in "--cmake-args=-DVAR=value") and ";"-separated lists
    (CMAKE_PREFIX_PATH) are handled piecewise.
    """

    def name(value: str) -> str:
        is_path = (
            os.path.isabs(value)
            or re.match(r"^[A-Za-z]:[\\/]", value) is not None
            or value.startswith("~")
            or (value != "" and os.path.exists(value))
        )
        if not is_path:
            return value
        return re.split(r"[\\/]", value.rstrip("\\/"))[-1] or value

    prefix, sep, value = arg.partition("=")
    if not sep:
        return name(arg)
    # The value may itself be "-DVAR=value" (--cmake-args=-DDISPENSO_DEPS_DIR=/home/...).
    return prefix + sep + ";".join(_strip_dirs(part) for part in value.split(";"))


# Cap on dirty paths listed, so a tree with many stray files cannot bloat
# the results JSON; git_dirty still reports the full state.
_MAX_DIRTY_PATHS = 50


def get_provenance(
    source_dir: Path, build_dir: Path, built_this_run: bool
) -> Tuple[Dict[str, Any], Path]:
    """Record what was measured and how the measurement was invoked.

    The revision is read from the tree the build directory was configured
    from (CMAKE_HOME_DIRECTORY) when that is known, else --source-dir. Unless
    built_this_run, the binaries may predate the tree's current state. The
    tree's location itself is not recorded, and paths in argv are reduced to
    file names, since results are published.
    """
    cmake_root = _find_cmake_root(build_dir)
    cache = (
        _parse_cmake_cache(
            cmake_root / "CMakeCache.txt", [("CMAKE_HOME_DIRECTORY", "home")]
        )
        if cmake_root
        else {}
    )
    if "home" in cache:
        tree, tree_from = Path(cache["home"]), "CMakeCache.txt"
    else:
        tree, tree_from = source_dir.resolve(), "--source-dir"

    provenance: Dict[str, Any] = {
        "argv": [_strip_dirs(arg) for arg in sys.argv],
        "revision_from": tree_from,
        "built_by_this_run": built_this_run,
        "git_revision": _git_output(tree, "rev-parse", "HEAD"),
        "git_describe": _git_output(tree, "describe", "--tags", "--always", "--dirty"),
    }
    # Not stripped: porcelain lines start with a status column that may be a
    # space, and the path begins at a fixed offset.
    status = _git_output(
        tree, "status", "--porcelain", "--untracked-files=no", strip=False
    )
    if status is None:
        provenance["git_dirty"] = None
    else:
        dirty = [line[3:] for line in status.splitlines() if line]
        provenance["git_dirty"] = bool(dirty)
        if dirty:
            provenance["git_dirty_paths"] = dirty[:_MAX_DIRTY_PATHS]
    return provenance, tree


def get_compiler_info(build_dir: Path) -> Dict[str, str]:
    """Detect compiler and build settings from the CMake build directory."""
    cmake_root = _find_cmake_root(build_dir)
    if cmake_root is None:
        return {}

    # Parse CMakeCache.txt for build settings & compiler path
    cache_vars = [
        ("CMAKE_CXX_COMPILER", "compiler_path"),
        ("CMAKE_CXX_COMPILER_ID", "compiler_id"),
        ("CMAKE_CXX_COMPILER_VERSION", "compiler_version"),
        ("CMAKE_BUILD_TYPE", "build_type"),
        ("CMAKE_CXX_STANDARD", "cxx_standard"),
        ("CMAKE_CXX_FLAGS", "cxx_flags"),
    ]
    info = _parse_cmake_cache(cmake_root / "CMakeCache.txt", cache_vars)

    # Fall back to CMakeCXXCompiler.cmake for compiler ID & version
    if "compiler_id" not in info or "compiler_version" not in info:
        id_version_vars = [
            ("CMAKE_CXX_COMPILER_ID", "compiler_id"),
            ("CMAKE_CXX_COMPILER_VERSION", "compiler_version"),
        ]
        # Only fill missing values
        fallback = _parse_compiler_cmake(cmake_root / "CMakeFiles", id_version_vars)
        for label, val in fallback.items():
            if label not in info:
                info[label] = val

    summary = _build_compiler_summary(info)
    if summary:
        info["compiler_summary"] = summary

    return info


def parse_dep_version_overrides(entries: Optional[List[str]]) -> Dict[str, str]:
    """Parse repeated `--dep-version NAME=VERSION` arguments."""
    overrides: Dict[str, str] = {}
    for entry in entries or []:
        name, sep, version = entry.partition("=")
        if not sep or not name.strip() or not version.strip():
            sys.exit(f"--dep-version expects NAME=VERSION, got {entry!r}")
        overrides[name.strip()] = version.strip()
    return overrides


def get_dependency_versions(
    build_dir: Path, overrides: Optional[List[str]] = None
) -> Dict[str, str]:
    """Versions of the comparison libraries the benchmarks were built against.

    Read from the JSON the benchmarks CMakeLists writes at configure time, since
    that is the only place that knows what `find_package` actually resolved.
    Entries CMake could not determine are written as empty strings and dropped
    here, so absence means "unknown", not "not linked".

    Explicit overrides win: folly in particular exposes neither a CMake version
    variable nor a version macro, so recording it at all requires being told.
    """
    versions: Dict[str, str] = {}
    versions_file = build_dir / "dispenso_dep_versions.json"
    try:
        with open(versions_file) as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        raw = {}
    for name, version in raw.items():
        if isinstance(version, str) and version.strip():
            versions[name] = version.strip()
    versions.update(parse_dep_version_overrides(overrides))
    return versions


def format_dependency_versions(versions: Dict[str, str]) -> str:
    """One-line rendering for console output."""
    return ", ".join(f"{n} {v}" for n, v in sorted(versions.items()))


def _discover_benchmark_targets(build_dir: Path, pattern: str) -> List[str]:
    """Discover benchmark targets matching a regex pattern.

    Uses cmake --build --target help to list available targets, then filters
    for benchmark targets matching the pattern.  Returns an empty list if
    target discovery fails (caller should fall back to building all).
    """
    try:
        result = subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "help"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return []

        targets = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if "benchmark" not in line.lower():
                continue
            # cmake --target help format: "... target_name" (Makefiles)
            # or just "target_name" (Ninja)
            match = re.search(r"(?:\.\.\.\s+)?(\S*benchmark\S*)", line, re.IGNORECASE)
            if match:
                target = match.group(1)
                if re.search(pattern, target):
                    targets.append(target)
        return targets
    except Exception:
        return []


def _keep_going_flags(build_dir: Path) -> List[str]:
    """Native build-tool flags that keep building past a failed target."""
    try:
        cache = (build_dir / "CMakeCache.txt").read_text(errors="replace")
    except OSError:
        return []
    m = re.search(r"^CMAKE_GENERATOR:INTERNAL=(.*)$", cache, re.M)
    gen = m.group(1) if m else ""
    if "Ninja" in gen:
        return ["--", "-k", "0"]
    if "Makefiles" in gen:
        return ["--", "-k"]
    return []  # MSBuild and Xcode already build the other targets.


def configure_and_build(
    source_dir: Path,
    build_dir: Path,
    jobs: int,
    clean: bool = False,
    benchmark_filter: Optional[str] = None,
    extra_cmake_args: Optional[List[str]] = None,
    keep_going: bool = False,
) -> bool:
    """Configure and build dispenso benchmarks.

    Args:
        source_dir: Path to dispenso source root.
        build_dir: Path to cmake build directory.
        jobs: Number of parallel build jobs.
        clean: If True, wipe build_dir before configuring.
        benchmark_filter: If set, attempt to build only matching benchmark targets.
        extra_cmake_args: Additional cmake flags (e.g., -DCMAKE_CXX_COMPILER=g++-13).
            Pass -G "generator" here to override CMake's default generator.
        keep_going: Build every target that compiles even when some fail (the
            result is still False then).

    Returns:
        True on success, False on failure.
    """
    if clean and build_dir.exists():
        print(f"Cleaning build directory: {build_dir}")
        shutil.rmtree(build_dir)

    build_dir.mkdir(parents=True, exist_ok=True)

    # Configure
    cmake_cmd = [
        "cmake",
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        "-DDISPENSO_BUILD_BENCHMARKS=ON",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_STANDARD=20",
        # dispenso's CMakeLists defaults BENCHMARK_WITHOUT_FOLLY to ON, which
        # silently drops the folly comparison benchmarks. Opt in here; the
        # benchmarks CMake only links folly when it is actually found and
        # otherwise compiles the folly cases out, so this is safe on platforms
        # without folly.
        "-DBENCHMARK_WITHOUT_FOLLY=OFF",
        # The benchmarks build with the project's warning flags, fatal by
        # default. This script runs on toolchains CI never sees (vendor
        # compilers, NDKs, folly-enabled builds), where a new warning is not a
        # reason to lose a benchmark run; warnings still print. Pass
        # --cmake-args=-DDISPENSO_WERROR=ON to make them fatal again.
        "-DDISPENSO_WERROR=OFF",
    ]

    # User-supplied flags come last so they win on conflicting -D options.
    if extra_cmake_args:
        cmake_cmd.extend(extra_cmake_args)

    print("Configuring cmake...")
    print(f"  Source: {source_dir}")
    print(f"  Build:  {build_dir}")
    print(f"  Flags:  {' '.join(cmake_cmd[2:])}")
    sys.stdout.flush()

    result = subprocess.run(cmake_cmd)
    if result.returncode != 0:
        print("Error: cmake configure failed")
        return False

    # Build
    if benchmark_filter:
        targets = _discover_benchmark_targets(build_dir, benchmark_filter)
        if targets:
            print(f"Building {len(targets)} matching target(s): {', '.join(targets)}")
            sys.stdout.flush()
            all_built = True
            for target in targets:
                target_cmd = [
                    "cmake",
                    "--build",
                    str(build_dir),
                    "--target",
                    target,
                    f"-j{jobs}",
                    "--config",
                    "Release",
                ]
                result = subprocess.run(target_cmd)
                if result.returncode != 0:
                    print(f"Error: build failed for target {target}")
                    if not keep_going:
                        return False
                    all_built = False
            return all_built
        else:
            print("No matching targets discovered, building all...")

    print(f"Building with {jobs} parallel job(s)...")
    sys.stdout.flush()
    build_cmd = [
        "cmake",
        "--build",
        str(build_dir),
        f"-j{jobs}",
        "--config",
        "Release",
    ]
    if keep_going:
        build_cmd += _keep_going_flags(build_dir)
    result = subprocess.run(build_cmd)
    if result.returncode != 0:
        print("Error: build failed")
        return False

    return True


def find_benchmarks(
    build_dir: Path, pattern: Optional[str] = None, host_binaries: bool = True
) -> List[Path]:
    """Find benchmark executables in the build directory. host_binaries is False for binaries
    built for another system (Android, under --adb), which have no .exe even from a Windows host."""
    benchmarks = []

    # Search common locations and multi-config subdirectories (Release, Debug, etc.)
    _config_subdirs = ["Release", "RelWithDebInfo", "Debug", "MinSizeRel"]
    search_paths = []
    for base in [build_dir / "bin", build_dir / "benchmarks", build_dir]:
        search_paths.append(base)
        for cfg in _config_subdirs:
            search_paths.append(base / cfg)

    for search_path in search_paths:
        if not search_path.exists():
            continue

        for f in search_path.iterdir():
            if not f.is_file():
                continue
            name = f.name
            # Only consider executable files (on Windows, must end with .exe)
            if host_binaries and platform.system() == "Windows" and not name.endswith(".exe"):
                continue
            if "benchmark" in name.lower():
                if pattern is None or re.search(pattern, name):
                    benchmarks.append(f)

    # Remove duplicates, preferring Release over Debug
    seen = {}
    for bench in benchmarks:
        key = bench.name
        if key not in seen:
            seen[key] = bench
        else:
            # Prefer Release build
            if "Release" in str(bench) and "Debug" in str(seen[key]):
                seen[key] = bench

    return sorted(seen.values())


# Most suites sweep thread counts up to the core count, so their wall time grows
# with the machine. 30 minutes suits a ~32-core host; on a 166-thread server
# mandelbrot and rw_lock exceed it and are killed mid-run, losing the whole
# benchmark. Scale the budget with core count, but cap it so a genuinely hung
# benchmark is still caught in reasonable time.
_BASE_TIMEOUT_SECONDS = 1800
_TIMEOUT_SCALE_CORES = 32
_MAX_TIMEOUT_SECONDS = 7200


def default_timeout_seconds(cpu_count: Optional[int] = None) -> int:
    """Per-benchmark timeout, scaled by core count and capped."""
    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    steps = max(1, -(-cores // _TIMEOUT_SCALE_CORES))  # ceil division
    return min(_BASE_TIMEOUT_SECONDS * steps, _MAX_TIMEOUT_SECONDS)


def benchmark_args(
    stem: str,
    extra_args: Optional[List[str]] = None,
    filter_pattern: Optional[str] = None,
    include_reference: bool = False,
) -> List[str]:
    """The arguments a benchmark executable runs with (after its path)."""
    args = ["--benchmark_format=json"]
    if extra_args:
        args.extend(extra_args)

    # google-benchmark takes a single --benchmark_filter, so at most one of
    # these applies.
    if filter_pattern:
        args.append(f"--benchmark_filter={filter_pattern}")
    elif stem == "nested_for_benchmark":
        # Exclude async benchmarks (extremely slow, not competitive)
        # Only include serial, omp, tbb, and dispenso tests
        args.append("--benchmark_filter=BM_(serial|omp|tbb|dispenso)")
    elif not include_reference:
        # _reference benchmarks are kept for development comparisons and never
        # published (scripts/BENCHMARKING.md), so a results run skips them. A
        # leading '-' negates the filter (google-benchmark 1.6.0 and later).
        args.append("--benchmark_filter=-_reference([</]|$)")
    return args


def run_benchmark(
    benchmark_path: Path,
    extra_args: Optional[List[str]] = None,
    filter_pattern: Optional[str] = None,
    env_override: Optional[Dict[str, str]] = None,
    timeout_seconds: Optional[int] = None,
    include_reference: bool = False,
) -> Dict[str, Any]:
    """Run a single benchmark and return results."""
    if timeout_seconds is None:
        timeout_seconds = default_timeout_seconds()
    args = [str(benchmark_path)] + benchmark_args(
        benchmark_path.stem, extra_args, filter_pattern, include_reference
    )

    # Set up environment
    env = None
    if env_override:
        env = os.environ.copy()
        env.update(env_override)

    print(f"Running: {benchmark_path.name}...")

    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )

        if result.returncode != 0:
            error_msg = (
                result.stderr or result.stdout or f"exit code {result.returncode}"
            )
            return {
                "name": benchmark_path.name,
                "success": False,
                "error": error_msg,
            }

        # Parse JSON output
        # google benchmark outputs JSON to stdout
        try:
            data = json.loads(result.stdout)
            # google benchmark records the executable's full path, which names the build
            # directory (and with it the user); keep the file name only, as for argv.
            context = data.get("context") if isinstance(data, dict) else None
            if isinstance(context, dict) and isinstance(context.get("executable"), str):
                context["executable"] = _strip_dirs(context["executable"])
            if isinstance(context, dict):
                # The machine's name says nothing about the results and may name its owner.
                context.pop("host_name", None)
            return {
                "name": benchmark_path.name,
                "success": True,
                "data": data,
            }
        except json.JSONDecodeError:
            # Maybe it's not a google benchmark, try to parse stdout
            return {
                "name": benchmark_path.name,
                "success": True,
                "raw_output": result.stdout,
            }

    except subprocess.TimeoutExpired:
        return {
            "name": benchmark_path.name,
            "success": False,
            "error": f"Timeout after {timeout_seconds} seconds",
        }
    except Exception as e:
        return {
            "name": benchmark_path.name,
            "success": False,
            "error": str(e),
        }


# Benchmarks where multiple repetitions add little value (results are
# stable or runtime is already very long).  When --repetitions is given,
# the actual rep count is min(requested, cap).  Benchmarks not listed
# here use the requested value unchanged.
_MAX_REPETITIONS: Dict[str, int] = {
    "rw_lock_benchmark": 1,
    "concurrent_vector_benchmark": 1,
    "once_function_benchmark": 1,
    "pool_allocator_benchmark": 1,
    "small_buffer_benchmark": 1,
}


def _build_extra_benchmark_args(
    args, benchmark_stem: Optional[str] = None
) -> List[str]:
    """Build the extra benchmark arguments list from parsed CLI args.

    When benchmark_stem is provided, per-benchmark repetition caps from
    _MAX_REPETITIONS are applied.
    """
    extra_args = []
    if args.min_time is not None:
        extra_args.append(f"--benchmark_min_time={args.min_time}s")
    if args.repetitions is not None:
        reps = args.repetitions
        if benchmark_stem is not None and benchmark_stem in _MAX_REPETITIONS:
            reps = min(reps, _MAX_REPETITIONS[benchmark_stem])
        extra_args.append(f"--benchmark_repetitions={reps}")
    return extra_args


def _build_windows_env_override(
    cmake_args: Optional[List[str]],
) -> Optional[Dict[str, str]]:
    """Build PATH environment override for Windows DLL discovery.

    On Windows, adds bin/ dirs from CMAKE_PREFIX_PATH so vcpkg DLLs
    (TBB, etc.) are found at benchmark runtime.
    """
    if platform.system() != "Windows" or not cmake_args:
        return None
    extra_bin_dirs = []
    for arg in cmake_args:
        if arg.startswith("-DCMAKE_PREFIX_PATH="):
            prefix = arg.split("=", 1)[1].strip("\"'")
            for p in prefix.split(";"):
                extra_bin_dirs.append(str(Path(p) / "bin"))
    if not extra_bin_dirs:
        return None
    return {
        "PATH": os.pathsep.join(extra_bin_dirs)
        + os.pathsep
        + os.environ.get("PATH", "")
    }


def json_safe(obj: Any) -> Any:
    """Replace non-finite floats with null so the output is valid JSON.

    google-benchmark writes a bare `NaN` token for the coefficient of variation
    of a statistic whose mean is zero -- `cpu_time` on a `UseRealTime()`
    benchmark, for instance. Python's json module both accepts and re-emits that
    token, but it is not valid JSON, and strict consumers reject the whole file.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(
        description="Run dispenso benchmarks and output results as JSON"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Configure and build benchmarks before running",
    )
    parser.add_argument(
        "--source-dir",
        "-s",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Source directory (dispenso root)",
    )
    parser.add_argument(
        "--build-dir",
        "-b",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="Build directory containing benchmark executables",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("benchmark_results.json"),
        help="Output JSON file for results",
    )
    parser.add_argument(
        "--benchmarks",
        "-B",
        type=str,
        default=None,
        help="Regex pattern to filter which benchmark executables to run",
    )
    parser.add_argument(
        "--filter",
        "-f",
        type=str,
        default=None,
        help="Filter pattern passed to --benchmark_filter for individual tests",
    )
    parser.add_argument(
        "--include-reference",
        action="store_true",
        help="Also run _reference benchmarks (development comparisons, never "
        "published), which are skipped by default unless --filter selects them",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=None,
        help="Minimum time per benchmark in seconds (passed to --benchmark_min_time)",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=os.cpu_count() or 8,
        help=f"Number of parallel build jobs (default: {os.cpu_count() or 8})",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Wipe the build directory before configuring (requires --build)",
    )
    parser.add_argument(
        "--cmake-args",
        action="append",
        default=None,
        metavar="ARG",
        help="Extra cmake argument, can be repeated "
        '(e.g., --cmake-args="-DCMAKE_CXX_COMPILER=g++-13")',
    )
    parser.add_argument(
        "--repetitions",
        "-r",
        type=int,
        default=None,
        help="Number of repetitions per benchmark (passed to --benchmark_repetitions). "
        "Produces mean/median/stddev/cv aggregate rows in the output.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=None,
        help="Timeout per benchmark target. Defaults to a core-count-scaled value "
        f"({_BASE_TIMEOUT_SECONDS}s per {_TIMEOUT_SCALE_CORES} cores, capped at "
        f"{_MAX_TIMEOUT_SECONDS}s), since thread-scaling suites take longer on "
        "machines with more cores.",
    )
    parser.add_argument(
        "--platform",
        "-p",
        type=str,
        default=None,
        help="Platform identifier (e.g., 'linux-threadripper-96c'). "
        "Auto-detected from machine info if not specified.",
    )
    parser.add_argument(
        "--dep-version",
        action="append",
        metavar="NAME=VERSION",
        default=None,
        help="Record a comparison-library version the build could not report, "
        "e.g. --dep-version folly=2023.04.24.00. Repeatable; overrides any "
        "auto-detected value for the same name.",
    )

    parser.add_argument(
        "--no-align-loops",
        action="store_true",
        help=f"do not add {ALIGN_LOOPS_FLAG} (added by default for GCC and Clang)",
    )

    parser.add_argument(
        "--adb",
        action="store_true",
        help="run the (NDK cross-built) benchmarks on an Android device over adb; "
        "see 'Android' in scripts/BENCHMARKING.md",
    )
    parser.add_argument(
        "--adb-serial", default=None, help="device serial for --adb (default: the only device)"
    )
    parser.add_argument(
        "--adb-lib",
        action="append",
        type=Path,
        default=[],
        metavar="PATH",
        help="with --adb: a shared library (or a directory of them) to push besides the "
        "build's own and the NDK's libc++_shared.so, e.g. a cross-built TBB",
    )
    args = parser.parse_args()
    device = None
    if args.adb:
        import android_device

        device = android_device.Device(args.adb_serial)
        device.check_connected()
    if not args.no_align_loops:
        args.cmake_args = with_loop_alignment(args.cmake_args)

    # Gather machine info
    print("Gathering machine information...")
    if device is not None:
        machine_info = android_device.machine_info(device, datetime.now().isoformat())
    else:
        machine_info = get_machine_info()
    print(f"  CPU: {machine_info.get('cpu_model', 'unknown')}")
    print(f"  Hardware Threads: {machine_info.get('cpu_cores', 'unknown')}")
    print(f"  Memory: {machine_info.get('memory_gb', 'unknown')} GB")

    # Platform identifier (auto-detect or user-specified)
    platform_id = (
        args.platform or machine_info.get("platform_id") or generate_platform_id(machine_info)
    )
    machine_info["platform_id"] = platform_id
    print(f"  Platform: {platform_id}")

    # Build if requested
    if args.build:
        print()
        if not configure_and_build(
            source_dir=args.source_dir.resolve(),
            build_dir=args.build_dir.resolve(),
            jobs=args.jobs,
            clean=args.clean,
            benchmark_filter=args.benchmarks,
            extra_cmake_args=args.cmake_args,
        ):
            sys.exit(1)

    # Gather compiler info from the build directory
    compiler_info = get_compiler_info(args.build_dir)
    if compiler_info:
        machine_info["compiler"] = compiler_info
        summary = compiler_info.get("compiler_summary", "unknown")
        print(f"  Compiler: {summary}")

    deps = get_dependency_versions(args.build_dir, args.dep_version)
    if deps:
        machine_info["dependencies"] = deps
        print(f"  Deps: {format_dependency_versions(deps)}")

    provenance, tree = get_provenance(args.source_dir, args.build_dir, args.build)
    revision = provenance.get("git_describe") or provenance.get("git_revision")
    print(f"  Source: {tree} @ {revision or 'unknown revision'}")
    if provenance.get("git_dirty"):
        print("  WARNING: source tree has uncommitted changes (recorded in output)")
    print()

    # Find benchmarks
    benchmarks = find_benchmarks(args.build_dir, args.benchmarks, host_binaries=not args.adb)
    if not benchmarks:
        print(f"No benchmarks found in {args.build_dir}")
        print("Make sure you've built with -DDISPENSO_BUILD_BENCHMARKS=ON")
        sys.exit(1)

    print(f"Found {len(benchmarks)} benchmark(s):")
    for b in benchmarks:
        print(f"  - {b.name}")
    print()

    # Run benchmarks
    env_override = _build_windows_env_override(args.cmake_args)
    if device is not None:
        libs = android_device.shared_libraries(args.build_dir, args.adb_lib)
        print(f"Pushing {len(benchmarks)} benchmark(s) and {len(libs)} libraries to the device...")
        device.push(libs + benchmarks)
        device_timeout = args.timeout_seconds or default_timeout_seconds(
            machine_info.get("cpu_cores")
        )

    results = []
    for benchmark in benchmarks:
        extra_args = _build_extra_benchmark_args(args, benchmark.stem)
        if device is not None:
            result = android_device.run_benchmark(
                device,
                benchmark.name,
                benchmark_args(
                    benchmark.stem, extra_args, args.filter, args.include_reference
                ),
                device_timeout,
                _strip_dirs,
            )
        else:
            result = run_benchmark(
                benchmark,
                extra_args if extra_args else None,
                args.filter,
                env_override=env_override,
                timeout_seconds=args.timeout_seconds,
                include_reference=args.include_reference,
            )
        results.append(result)
        if result["success"]:
            print(f"  OK {benchmark.name}")
        else:
            print(
                f"  FAIL {benchmark.name}: {result.get('error', 'unknown error')[:200]}"
            )

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # "provenance" is a new top-level key; readers that only look at
    # machine_info and results are unaffected.
    output_data = {
        "machine_info": machine_info,
        "provenance": provenance,
        "results": results,
    }

    with open(args.output, "w") as f:
        json.dump(json_safe(output_data), f, indent=2, default=str)
    print(f"\nSaved results to: {args.output}")

    # Print summary
    successful = sum(1 for r in results if r.get("success"))
    print(f"\nSummary: {successful}/{len(results)} benchmarks succeeded")

    if successful < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
