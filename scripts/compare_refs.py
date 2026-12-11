#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Compare dispenso's benchmarks between two git revisions on this machine.

Builds a baseline revision (by default main) and a candidate revision (by
default HEAD) side by side, runs their benchmarks in interleaved rounds
(alternating which goes first), and writes one results bundle (a .zip) to
bring back for analysis. Runs unattended and resumes where it stopped: rerun
the same command after an interruption (or a spot-instance eviction) and
finished steps are skipped.

Typical use:
    python3 scripts/compare_refs.py                       # main vs HEAD, 3 rounds
    python3 scripts/compare_refs.py --repo dispenso.bundle \\
        --baseline main --candidate my-branch           # from a git bundle
    python3 scripts/compare_refs.py -B "simple_for|nested_pool" --rounds 5
    python3 scripts/compare_refs.py --summarize compare_work  # tables only

The source of both revisions is --repo: this checkout by default, or any path,
URL or git bundle file (git bundle create dispenso.bundle main my-branch),
so a branch that is not pushed anywhere can still be compared on another
machine.

By default only dispenso's own rows run (the competitor libraries are the same
on both sides); --all-cases runs every row. Thread counts are whatever each
benchmark sweeps on this machine.

The power setup matters more than anything else here, so it is checked and
recorded, never changed: on Linux the cpufreq governor and per-package thermal
throttle counters (read around every run), on macOS Low Power Mode, on
Windows the active power plan. Use a performance governor / plugged-in,
high-performance power plan, and keep the machine otherwise idle.

Requirements: Python 3.7+, git, cmake and a C++ toolchain (as for
run_benchmarks.py, which this script uses to configure, build and run).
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
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import run_benchmarks as rb  # noqa: E402

LABELS = ("baseline", "candidate")

# Rows that are dispenso's own, per benchmark executable. A benchmark not
# listed runs rows whose name contains "dispenso". Competitor rows (TBB,
# OpenMP, Taskflow, folly, serial) are identical on both sides.
DISPENSO_ROWS: Dict[str, str] = {
    "for_each_benchmark": "BM_for_each",
    "for_latency_benchmark": "dispenso",
    "graph_benchmark": "dispenso",
    "graph_scene_benchmark": "BM_scene_graph_(parallel_for|concurrent|partial|unbalanced_(parallel_for|concurrent))",
    "pipeline_benchmark": "dispenso",
    "future_benchmark": "dispenso",
    "tree_benchmark": "dispenso",
}

# A row is flagged when candidate and baseline differ by more than this and
# every round of one is beyond every round of the other.
FLAG_THRESHOLD = 0.05


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------


def _run_text(cmd: List[str]) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _throttle_paths() -> List[Path]:
    """One package throttle counter per package (Linux)."""
    seen = {}
    for p in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        pkg = p / "topology" / "physical_package_id"
        cnt = p / "thermal_throttle" / "package_throttle_total_time_ms"
        if pkg.exists() and cnt.exists():
            try:
                seen.setdefault(pkg.read_text().strip(), cnt)
            except OSError:
                pass
    return [seen[k] for k in sorted(seen)]


def read_throttle_ms() -> Optional[List[int]]:
    if platform.system() != "Linux":
        return None
    vals = []
    for p in _throttle_paths():
        try:
            vals.append(int(p.read_text().strip()))
        except (OSError, ValueError):
            return None
    return vals or None


def check_power() -> Dict[str, Any]:
    """Record the power setup and warn about settings that skew timings."""
    system = platform.system()
    info: Dict[str, Any] = {"system": system, "warnings": []}
    if system == "Linux":
        govs = set()
        for p in Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_governor"):
            try:
                govs.add(p.read_text().strip())
            except OSError:
                pass
        info["governors"] = sorted(govs)
        if govs and govs != {"performance"}:
            info["warnings"].append(
                f"cpufreq governor is {sorted(govs)}, not performance "
                "(e.g. sudo cpupower frequency-set -g performance)"
            )
        no_turbo = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")
        if no_turbo.exists():
            info["intel_no_turbo"] = no_turbo.read_text().strip()
        info["throttle_packages"] = len(_throttle_paths())
    elif system == "Darwin":
        pm = _run_text(["pmset", "-g"])
        info["pmset"] = pm
        if pm and re.search(r"lowpowermode\s+1", pm):
            info["warnings"].append("Low Power Mode is on")
        batt = _run_text(["pmset", "-g", "batt"])
        info["power_source"] = batt.splitlines()[0] if batt else None
        if batt and "Battery Power" in batt:
            info["warnings"].append("running on battery")
        info["therm"] = _run_text(["pmset", "-g", "therm"])
        info["perflevels"] = _run_text(["sysctl", "hw.nperflevels"])
    elif system == "Windows":
        scheme = _run_text(["powercfg", "/getactivescheme"])
        info["power_scheme"] = scheme
        if scheme and not re.search(r"(High|Ultimate) performance", scheme, re.I):
            info["warnings"].append(f"power plan is not High/Ultimate performance: {scheme}")
    return info


def collect_environment() -> Dict[str, Any]:
    machine = rb.get_machine_info()
    machine["platform_id"] = rb.generate_platform_id(machine)
    env = {"machine_info": machine, "power": check_power()}
    if platform.system() == "Linux":
        env["lscpu"] = _run_text(["lscpu"])
        env["numa"] = _run_text(["numactl", "--hardware"])
    elif platform.system() == "Darwin":
        env["sysctl_cpu"] = _run_text(["sysctl", "machdep.cpu", "hw.perflevel0", "hw.perflevel1"])
    env["load_avg"] = os.getloadavg() if hasattr(os, "getloadavg") else None
    return env


# ----------------------------------------------------------------------------
# Sources and builds
# ----------------------------------------------------------------------------


def git(args: List[str], cwd: Optional[Path] = None) -> str:
    out = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def default_repo() -> str:
    try:
        return git(["rev-parse", "--show-toplevel"], cwd=SCRIPT_DIR)
    except RuntimeError:
        return str(SCRIPT_DIR.parent)


def resolve(repo: Path, ref: str):
    """The commit ref names in repo, trying it as a remote-tracking branch too; None if neither."""
    # Branch names from a source repo are remote-tracking refs in a clone of it.
    for candidate in (ref, f"origin/{ref}"):
        try:
            return git(["rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"], cwd=repo)
        except RuntimeError:
            continue
    return None


def prepare_source(repo: str, ref: str, dest: Path) -> str:
    """Check out ref from repo into dest (a clone of its own); returns the commit."""
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning {repo} -> {dest}")
        git(["clone", "--quiet", "--no-checkout", repo, str(dest)])
    commit = resolve(dest, ref)
    if commit is None and Path(repo).is_dir():
        # The source is itself a clone whose branch is only remote-tracking there (origin/main):
        # resolve it in the source and fetch that commit.
        commit = resolve(Path(repo), ref)
        if commit is not None:
            git(["fetch", "--quiet", repo, commit], cwd=dest)
    if commit is None:
        raise RuntimeError(f"cannot resolve {ref!r} in {repo}")
    git(["checkout", "--quiet", "--detach", commit], cwd=dest)
    return commit


def build(label: str, src: Path, build_dir: Path, args) -> bool:
    stamp = build_dir / ".compare_refs_built"
    commit = git(["rev-parse", "HEAD"], cwd=src)
    # Everything that changes the binaries, not only the commit.
    key = json.dumps({"commit": commit, "cmake_args": args.cmake_args or [],
                      "benchmarks": args.benchmarks}, sort_keys=True)
    if stamp.exists() and stamp.read_text().strip() == key:
        print(f"[{label}] build is up to date ({commit[:12]})")
        return True
    print(f"[{label}] building {commit[:12]} in {build_dir}")
    ok = rb.configure_and_build(
        source_dir=src,
        build_dir=build_dir,
        jobs=args.jobs,
        benchmark_filter=args.benchmarks,
        extra_cmake_args=args.cmake_args,
        keep_going=True,
    )
    if ok:
        stamp.write_text(key + "\n")
    return ok


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------


def row_filter(bench_stem: str, args) -> Optional[str]:
    if args.filter:
        return args.filter
    if args.all_cases:
        return None
    return DISPENSO_ROWS.get(bench_stem, "dispenso")


def run_one(label: str, exe: Path, out: Path, args, env_override) -> Dict[str, Any]:
    extra = []
    if args.min_time is not None:
        extra.append(f"--benchmark_min_time={args.min_time}s")
    before = read_throttle_ms()
    started = datetime.now().isoformat()
    result = rb.run_benchmark(
        exe,
        extra or None,
        row_filter(exe.stem, args),
        env_override=env_override,
        timeout_seconds=args.timeout_seconds,
        include_reference=args.all_cases,
    )
    after = read_throttle_ms()
    result["label"] = label
    result["started"] = started
    result["finished"] = datetime.now().isoformat()
    if before is not None and after is not None:
        result["throttle_ms"] = [a - b for a, b in zip(after, before)]
    if result.get("success"):
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rb.json_safe(result), indent=1, default=str))
        tmp.replace(out)
    return result


def benchmark_sets(build_dirs: Dict[str, Path], pattern: Optional[str]) -> List[str]:
    found = {lab: {p.name: p for p in rb.find_benchmarks(d, pattern)} for lab, d in build_dirs.items()}
    common = sorted(set(found["baseline"]) & set(found["candidate"]))
    only = sorted(set(found["candidate"]) - set(found["baseline"]))
    if only:
        print(f"Only in candidate (skipped): {', '.join(only)}")
    return common


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

_UNIT_US = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}


def load_rows(results_dir: Path) -> Dict[Tuple[str, str], Dict[str, List[float]]]:
    """(benchmark, row) -> label -> times in us, one per round."""
    rows: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
    for f in sorted(results_dir.glob("r*_*.json")):
        try:
            res = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        label = res.get("label")
        bench = res.get("name", "").replace(".exe", "")
        for b in (res.get("data") or {}).get("benchmarks", []):
            if b.get("run_type") == "aggregate" or "real_time" not in b:
                continue
            t = b["real_time"] * _UNIT_US.get(b.get("time_unit", "ns"), 1e-3)
            name = b["name"].replace("/real_time", "")
            rows.setdefault((bench, name), {}).setdefault(label, []).append(t)
    return rows


def summarize(work: Path) -> str:
    rows = load_rows(work / "results")
    by_bench: Dict[str, List[Tuple[str, float, float, float, bool]]] = {}
    for (bench, name), labs in rows.items():
        a, b = labs.get("baseline"), labs.get("candidate")
        if not a or not b:
            continue
        ratio = min(b) / min(a)
        separated = min(b) > max(a) or max(b) < min(a)
        by_bench.setdefault(bench, []).append((name, min(a), min(b), ratio, separated))

    env = {}
    env_file = work / "environment.json"
    if env_file.exists():
        env = json.loads(env_file.read_text())
    meta = {}
    meta_file = work / "revisions.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())

    lines = ["# dispenso: candidate vs baseline", ""]
    mi = env.get("machine_info", {})
    lines.append(f"- machine: {mi.get('platform_id', '?')} ({mi.get('cpu_model', '?')}, "
                 f"{mi.get('cpu_cores', '?')} hardware threads)")
    for lab in LABELS:
        if lab in meta:
            lines.append(f"- {lab}: {meta[lab]['ref']} @ {meta[lab]['commit'][:12]}")
    for w in env.get("power", {}).get("warnings", []):
        lines.append(f"- WARNING: {w}")
    lines += ["", "Time is the best round (us); ratio = candidate / baseline; flagged rows differ by",
              f"more than {int(FLAG_THRESHOLD * 100)}% with every round of one side beyond every round of the other.", ""]
    lines += ["| benchmark | rows | geomean | flagged better | flagged worse |", "|---|---|---|---|---|"]
    details = []
    for bench in sorted(by_bench):
        rs = by_bench[bench]
        gm = math.exp(sum(math.log(r[3]) for r in rs) / len(rs))
        better = [r for r in rs if r[4] and r[3] < 1 - FLAG_THRESHOLD]
        worse = [r for r in rs if r[4] and r[3] > 1 + FLAG_THRESHOLD]
        lines.append(f"| {bench} | {len(rs)} | {100 * (gm - 1):+.1f}% | {len(better)} | {len(worse)} |")
        for name, a, b, r, _ in sorted(better + worse, key=lambda x: x[3]):
            details.append(f"| {bench} | {name} | {a:.1f} | {b:.1f} | {100 * (r - 1):+.1f}% |")
    if details:
        lines += ["", "## Flagged rows", "", "| benchmark | row | baseline us | candidate us | change |",
                  "|---|---|---|---|---|"] + details
    return "\n".join(lines) + "\n"


def make_bundle(work: Path) -> Path:
    env = json.loads((work / "environment.json").read_text())
    pid = env.get("machine_info", {}).get("platform_id", "unknown")
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = work / f"compare_{pid}_{stamp}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("environment.json", "revisions.json", "config.json", "summary.md", "progress.log"):
            p = work / name
            if p.exists():
                z.write(p, name)
        for p in sorted((work / "results").glob("*.json")):
            z.write(p, f"results/{p.name}")
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=None,
                    help="where both revisions come from: path, URL or git bundle (default: this checkout)")
    ap.add_argument("--baseline", default="main", help="baseline revision (default: main)")
    ap.add_argument("--candidate", default="HEAD", help="candidate revision (default: HEAD)")
    ap.add_argument("--work-dir", type=Path, default=Path("compare_work"),
                    help="sources, builds and results (default: ./compare_work); reuse it to resume")
    ap.add_argument("--rounds", type=int, default=3, help="interleaved rounds (default: 3)")
    ap.add_argument("--benchmarks", "-B", default=None, help="regex over benchmark executables")
    ap.add_argument("--filter", "-f", default=None, help="--benchmark_filter for every executable")
    ap.add_argument("--all-cases", action="store_true",
                    help="run every row, competitors and _reference rows included")
    ap.add_argument("--min-time", type=float, default=0.2,
                    help="--benchmark_min_time in seconds (default: 0.2)")
    ap.add_argument("--timeout-seconds", type=int, default=None, help="per-executable timeout")
    ap.add_argument("--jobs", "-j", type=int, default=os.cpu_count() or 8, help="build jobs")
    ap.add_argument("--cmake-args", action="append", default=None, metavar="ARG",
                    help="extra cmake argument for both builds (repeatable)")
    ap.add_argument("--summarize", type=Path, default=None, metavar="WORK_DIR",
                    help="only print the summary of an existing work dir")
    ap.add_argument("--no-align-loops", action="store_true",
                    help=f"do not add {rb.ALIGN_LOOPS_FLAG} to both builds (added by default for "
                         "GCC and Clang, and recorded with the cmake arguments)")
    args = ap.parse_args()
    if not args.no_align_loops:
        args.cmake_args = rb.with_loop_alignment(args.cmake_args)

    if args.summarize:
        print(summarize(args.summarize))
        return 0

    work = args.work_dir.resolve()
    (work / "results").mkdir(parents=True, exist_ok=True)
    log = open(work / "progress.log", "a")

    def note(msg: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line)
        log.write(line + "\n")
        log.flush()

    env = collect_environment()
    (work / "environment.json").write_text(json.dumps(rb.json_safe(env), indent=1, default=str))
    for w in env["power"]["warnings"]:
        note(f"WARNING: {w}")

    repo = args.repo or default_repo()
    refs = {"baseline": args.baseline, "candidate": args.candidate}
    if args.repo is None and args.candidate == "HEAD":
        refs["candidate"] = git(["rev-parse", "HEAD"], cwd=SCRIPT_DIR)
    revisions = {}
    build_dirs = {}
    for lab in LABELS:
        src = work / "src" / lab
        commit = prepare_source(repo, refs[lab], src)
        revisions[lab] = {"ref": refs[lab], "commit": commit}
        build_dirs[lab] = work / "build" / lab
    # Results already in the work directory are reused, so they must come from the same
    # comparison: refuse to resume one made with other revisions or a different selection.
    config = {"baseline": revisions["baseline"]["commit"], "candidate": revisions["candidate"]["commit"],
              "cmake_args": args.cmake_args or [], "benchmarks": args.benchmarks,
              "filter": args.filter, "all_cases": args.all_cases, "min_time": args.min_time}
    config_file = work / "config.json"
    if config_file.exists():
        old_config = json.loads(config_file.read_text())
        changed = sorted(k for k in set(config) | set(old_config) if config.get(k) != old_config.get(k))
        if changed:
            note(f"work directory {work} holds a different comparison ({', '.join(changed)} changed); "
                 "pass a new --work-dir")
            return 2
    else:
        config_file.write_text(json.dumps(config, indent=1))
    for lab in LABELS:
        if not build(lab, work / "src" / lab, build_dirs[lab], args):
            # A benchmark that does not compile with this toolchain (an old baseline, say) costs its
            # own suite, not the whole comparison: carry on with what built, unless nothing did.
            # No stamp is written, so a rerun tries the build again.
            built = rb.find_benchmarks(build_dirs[lab], args.benchmarks)
            if not built:
                note(f"[{lab}] build FAILED")
                return 1
            note(f"[{lab}] build FAILED for some targets; comparing the {len(built)} benchmarks that built")
    (work / "revisions.json").write_text(json.dumps(revisions, indent=1))
    note(f"baseline {revisions['baseline']['commit'][:12]}, candidate {revisions['candidate']['commit'][:12]}")

    benches = benchmark_sets(build_dirs, args.benchmarks)
    exes = {lab: {p.name: p for p in rb.find_benchmarks(build_dirs[lab], args.benchmarks)} for lab in LABELS}
    env_override = rb._build_windows_env_override(args.cmake_args)
    failures = 0
    for r in range(1, args.rounds + 1):
        order = LABELS if r % 2 else tuple(reversed(LABELS))
        for name in benches:
            stem = Path(name).stem
            for lab in order:
                out = work / "results" / f"r{r}_{lab}_{stem}.json"
                if out.exists():
                    continue
                res = run_one(lab, exes[lab][name], out, args, env_override)
                status = "ok" if res.get("success") else f"FAILED: {str(res.get('error', ''))[:160]}"
                thr = f" throttle_ms={res['throttle_ms']}" if res.get("throttle_ms") else ""
                note(f"round {r} {lab} {stem} {status}{thr}")
                failures += 0 if res.get("success") else 1
        note(f"round {r} done")

    summary = summarize(work)
    (work / "summary.md").write_text(summary)
    bundle = make_bundle(work)
    print(summary)
    note(f"bundle: {bundle}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
