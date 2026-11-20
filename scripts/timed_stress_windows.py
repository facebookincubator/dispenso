#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Test flake counts for two refs under load, timed_task_test by default (Windows; also elsewhere).

Builds timed_task_test for each ref, then for each condition runs C concurrent copies of it next
to B busy-loop processes, alternating the refs every round, and counts failures per test. Like
running the test suite in parallel, it stresses the timed-task scheduler's deadlines.

Writes <work-dir>/out/timed.md (failure table) and <work-dir>/out/raw.zip (every run's output).
Standard library only.
"""

import argparse
import collections
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

FAILED = re.compile(r"^\[  FAILED  \] (\w+\.\w+) \(", re.M)


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def build(repo, ref, work, cmake_args, bench_runs, test_target):
    tag = ref.replace("/", "_")
    src, bld = work / f"src_{tag}", work / f"build_{tag}"
    if not src.exists():
        run(["git", "clone", "--quiet", repo, src], check=True)
    if run(["git", "-C", src, "checkout", "--quiet", f"origin/{ref}"]).returncode != 0:
        run(["git", "-C", src, "checkout", "--quiet", ref], check=True)
    sha = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    targets = [test_target] + (["timed_task_benchmark"] if bench_runs else [])
    run(["cmake", "-S", src, "-B", bld, "-DDISPENSO_BUILD_TESTS=ON", "-DCMAKE_BUILD_TYPE=Release",
         "-DDISPENSO_WERROR=OFF"] + (["-DDISPENSO_BUILD_BENCHMARKS=ON"] if bench_runs else [])
        + cmake_args, check=True)
    run(["cmake", "--build", bld, "--config", "Release", "--target"] + targets + ["--parallel"],
        check=True)
    found = {}
    for t in targets:
        exe = t + (".exe" if os.name == "nt" else "")
        exes = [p for p in bld.rglob(exe) if p.is_file()]
        if not exes:
            sys.exit(f"{exe} not found under {bld}")
        found[t] = exes[0]
    # The DLL (shared builds) next to the test or anywhere in the build tree.
    dll_dirs = sorted({str(p.parent) for p in bld.rglob("dispenso*.dll")})
    return sha, found, dll_dirs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="git repo or bundle")
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--baseline", default="main")
    ap.add_argument("--candidate", default="HEAD")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--condition", action="append", default=[],
                    help="COPIES:BURNERS, repeatable (default: scaled to the CPU count)")
    ap.add_argument("--timeout", type=int, default=120, help="seconds per test run")
    ap.add_argument("--bench-runs", type=int, default=0,
                    help="also run timed_task_benchmark this many times per ref, alternating, at "
                         "idle before the stress (out/bench_<ref>_<i>.json)")
    ap.add_argument("--bench-env", default="",
                    help="VAR=v1,v2,...: run the candidate's benchmark once per value of VAR "
                         "(out/bench_B-<v>_<i>.json)")
    ap.add_argument("--variant", action="append", default=[],
                    help="NAME:VAR=v[,VAR=v...], repeatable: run the candidate once per variant, "
                         "with those environment variables, in the benchmark and the stress "
                         "rounds (replaces B; --bench-env still works when no variant is given)")
    ap.add_argument("--target", default="timed_task_test", help="test executable to stress")
    ap.add_argument("--gtest-filter", default="", help="--gtest_filter for the test executable")
    ap.add_argument("--cmake-args", action="append", default=[])
    a = ap.parse_args()

    work = a.work_dir.resolve()
    out = work / "out"
    raw = work / "raw"
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    refs = {"A": a.baseline, "B": a.candidate}
    bins, shas, benches = {}, {}, {}
    env = dict(os.environ)
    # DLLs of the packages the build found (vcpkg's TBB for the benchmark).
    for arg in a.cmake_args:
        if arg.startswith("-DCMAKE_PREFIX_PATH="):
            for prefix in arg.split("=", 1)[1].split(";"):
                env["PATH"] = os.pathsep.join([str(Path(prefix) / "bin"), env.get("PATH", "")])
    for k, ref in refs.items():
        shas[k], found, dll_dirs = build(a.repo, ref, work, a.cmake_args, a.bench_runs, a.target)
        bins[k] = found[a.target]
        if a.bench_runs:
            benches[k] = found["timed_task_benchmark"]
        env["PATH"] = os.pathsep.join(dll_dirs + [env.get("PATH", "")])
    # Candidate variants: (name, environment). B as built unless --variant names others.
    cand = [("B", {})]
    if a.variant:
        cand = []
        for v in a.variant:
            name, assigns = v.split(":", 1)
            cand.append((name, dict(kv.split("=", 1) for kv in assigns.split(","))))
    # Benchmark variants: A as built, B as built or once per --bench-env value or variant.
    variants = [("A", "A", {})]
    if a.variant:
        variants += [("B", name, e) for name, e in cand]
    elif a.bench_env:
        var, vals = a.bench_env.split("=", 1)
        variants += [("B", f"B-{v}", {var: v}) for v in vals.split(",")]
    else:
        variants.append(("B", "B", {}))
    for i in range(a.bench_runs):
        for k, name, extra in variants if i % 2 == 0 else variants[::-1]:
            run([benches[k], "--benchmark_format=json",
                 f"--benchmark_out={out / f'bench_{name}_{i}.json'}", "--benchmark_out_format=json"],
                env=dict(env, **extra), stdout=subprocess.DEVNULL)
    n = os.cpu_count() or 8
    conds = a.condition or [f"1:0", f"{2 * n}:0", f"{6 * n}:0", f"{2 * n}:{n}", f"{2 * n}:{2 * n}"]
    burn = [sys.executable, "-c", "while True: pass"]

    counts = collections.defaultdict(collections.Counter)
    runs = collections.Counter()
    incomplete = collections.Counter()
    for cond in conds:
        copies, burners = (int(x) for x in cond.split(":"))
        bp = [subprocess.Popen(burn) for _ in range(burners)]
        try:
            keys = [("A", "A", {})] + [("B", name, e) for name, e in cand]
            for r in range(a.rounds):
                for bk, k, extra in keys if r % 2 == 0 else keys[::-1]:
                    procs = []
                    for j in range(copies):
                        f = open(raw / f"c{copies}_b{burners}_{k}_r{r}_{j}.txt", "w")
                        procs.append((subprocess.Popen([str(bins[bk])] + ([f"--gtest_filter={a.gtest_filter}"] if a.gtest_filter else []), stdout=f,
                                                       stderr=subprocess.STDOUT, env=dict(env, **extra)), f))
                    deadline = time.time() + a.timeout
                    for p, f in procs:
                        try:
                            p.wait(timeout=max(1, deadline - time.time()))
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                            incomplete[(cond, k)] += 1
                        f.close()
                        text = Path(f.name).read_text(errors="replace")
                        runs[(cond, k)] += 1
                        for m in FAILED.finditer(text):
                            counts[m.group(1)][(cond, k)] += 1
                print(f"{cond} round {r} done", flush=True)
        finally:
            for p in bp:
                p.kill()
            for p in bp:
                p.wait()

    names = ["A"] + [name for name, _ in cand]
    col = " / ".join(names)
    lines = [f"baseline (A) {refs['A']} {shas['A']}", f"candidate (B) {refs['B']} {shas['B']}"]
    lines += [f"variant {name}: {e}" for name, e in cand if e]
    lines += [f"{n} CPUs, {a.rounds} rounds; condition = copies:busy loops", "",
              "| test | " + " | ".join(f"{c} {col}" for c in conds) + " |",
              "|---|" + "---|" * len(conds),
              "| runs | " + " | ".join(" / ".join(str(runs[(c, k)]) for k in names) for c in conds) + " |",
              "| timed out | " + " | ".join(
                  " / ".join(str(incomplete[(c, k)]) for k in names) for c in conds) + " |"]
    for t in sorted(counts):
        lines.append(f"| {t} | " + " | ".join(
            " / ".join(str(counts[t][(c, k)]) for k in names) for c in conds) + " |")
    (out / "timed.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    with zipfile.ZipFile(out / "raw.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in raw.iterdir():
            z.write(p, p.name)


if __name__ == "__main__":
    main()
