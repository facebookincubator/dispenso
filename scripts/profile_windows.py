#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Profile benchmark rows on Windows for two refs, with WPR sampling and an xperf text export.

Builds one benchmark target for a baseline and a candidate ref (Release with PDBs), times the
chosen rows alternately for a few rounds, then records each row under `wpr -start CPU` (sampled
stacks, context switches, ready-thread events) and reduces each trace to text with xperf:

    out/timings.md               median time per row and ref, candidate/baseline ratio
    out/<ref>_<row>.txt          flat profile (self samples by module and function), inclusive
                                 samples by function from the sampled stacks, context switches
                                 and readying events of the benchmark process
    out/<ref>_<row>.etl.zip      the trace, when --keep-etl is given

Needs the Windows Performance Toolkit (xperf.exe; wpr.exe ships with Windows) and an elevated
shell. Standard library only. Used by gcp_compare.py launch --profile; runs locally as well:

    python profile_windows.py --repo C:\\src\\dispenso --work-dir C:\\prof --baseline main \\
        --candidate HEAD --target simple_pool_benchmark --row "BM_dispenso/2/1000/real_time"
"""

import argparse
import collections
import glob
import json
import ntpath
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], **kw)


def find_tool(name):
    p = shutil.which(name)
    if p:
        return p
    for root in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")):
        for c in glob.glob(os.path.join(root, "Windows Kits", "10", "Windows Performance Toolkit", name)):
            return c
    return None


def build(repo, ref, work, target, cmake_args):
    src = work / f"src_{ref.replace('/', '_')}"
    bld = work / f"build_{ref.replace('/', '_')}"
    if not src.exists():
        run(["git", "clone", "--quiet", repo, src], check=True)
    if run(["git", "-C", src, "checkout", "--quiet", f"origin/{ref}"]).returncode != 0:
        run(["git", "-C", src, "checkout", "--quiet", ref], check=True)
    sha = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    # /Z7 keeps debug info in the objects (no shared compiler PDB under parallel builds); the
    # linker writes one PDB per executable. Optimisation flags stay those of Release.
    run(["cmake", "-S", src, "-B", bld, "-DDISPENSO_BUILD_BENCHMARKS=ON", "-DCMAKE_BUILD_TYPE=Release",
         "-DCMAKE_CXX_STANDARD=20", "-DDISPENSO_WERROR=OFF",
         "-DCMAKE_CXX_FLAGS_RELEASE=/O2 /Ob2 /DNDEBUG /Z7",
         "-DCMAKE_EXE_LINKER_FLAGS_RELEASE=/DEBUG /OPT:REF /OPT:ICF",
         "-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=/DEBUG /OPT:REF /OPT:ICF"] + cmake_args, check=True)
    run(["cmake", "--build", bld, "--config", "Release", "--target", target, "--parallel"], check=True)
    exes = [p for p in bld.rglob(f"{target}.exe") if "Release" in str(p) or p.parent.name == "bin"]
    if not exes:
        sys.exit(f"{target}.exe not found under {bld}")
    return sha, exes[0]


BENCH_ENV = dict(os.environ)


def bench(exe, row_regex, out_json, min_time):
    r = run([exe, f"--benchmark_filter={row_regex}", f"--benchmark_min_time={min_time}s",
             "--benchmark_format=json", f"--benchmark_out={out_json}", "--benchmark_out_format=json"],
            stdout=subprocess.DEVNULL, cwd=exe.parent, env=BENCH_ENV)
    if r.returncode != 0:
        print(f"benchmark exit {r.returncode:#x}", flush=True)
        return {}
    data = json.load(open(out_json))
    return {b["name"]: b["real_time"] for b in data.get("benchmarks", []) if b.get("run_type") != "aggregate"}


def row_regex(row):
    return "^" + re.escape(row) + "$"


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def split_fields(line):
    """Split one dump line on commas outside <>, () and []: xperf does not quote C++ names."""
    out, depth, cur = [], 0, []
    for ch in line:
        if ch in "<([":
            depth += 1
        elif ch in ">)]" and depth > 0:
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return out


def parse_dump(dump, proc_name):
    """Reduce an xperf text dump: self samples by function and module, inclusive samples from the
    stacks that follow each sample, context switches and readying events of one process."""
    fields = {}  # event name -> column index map, from the dump's header block
    self_fn = collections.Counter()
    self_mod = collections.Counter()
    incl = collections.Counter()
    threads = collections.Counter()
    cswitch_in = collections.Counter()
    ready = collections.Counter()
    samples = 0
    pending = {}  # (timestamp, thread id) -> set of functions seen in the stack so far
    last = {}  # thread id -> stack set of its latest sample
    bases = {}  # module file name (lower case) -> load address, from image events
    image_events = set()
    addrs = collections.Counter()  # (module, rva, function) -> self samples

    def col(row, ev, name):
        i = fields.get(ev, {}).get(name)
        return row[i].strip() if i is not None and i < len(row) else ""

    with open(dump, encoding="utf-8", errors="replace", newline="") as f:
        in_header = False
        for line in f:
            row = split_fields(line.rstrip("\r\n"))
            if not row or not row[0]:
                continue
            ev = row[0].strip()
            if ev == "BeginHeader":
                in_header = True
                continue
            if ev == "EndHeader":
                in_header = False
                continue
            if in_header:
                fields[ev] = {c.strip(): i for i, c in enumerate(row)}
                continue
            f_ev = fields.get(ev, {})
            if "FileName" in f_ev and ("ImageBase" in f_ev or "BaseAddress" in f_ev):
                image_events.add(ev)
                name = ntpath.basename(col(row, ev, "FileName").strip('"')).lower()
                base = col(row, ev, "ImageBase") or col(row, ev, "BaseAddress")
                p = col(row, ev, "Process Name ( PID)")
                if name and base and (not p or proc_name in p.lower()):
                    try:
                        bases.setdefault(name, int(base, 16))
                    except ValueError:
                        pass
            if ev == "SampledProfile":
                p = col(row, ev, "Process Name ( PID)")
                if proc_name not in p.lower():
                    continue
                samples += 1
                fn = col(row, ev, "Image!Function")
                tid = col(row, ev, "ThreadID")
                self_fn[fn] += 1
                mod = fn.split("!")[0].lower()
                try:
                    pc = int(col(row, ev, "PrgrmCtr"), 16)
                    # Without a load base (no image event seen), keep the absolute address.
                    addrs[(mod, pc - bases[mod], fn) if mod in bases else (mod + "@abs", pc, fn)] += 1
                except ValueError:
                    pass
                self_mod[fn.split("!")[0]] += 1
                threads[tid] += 1
                pending[(col(row, ev, "TimeStamp"), tid)] = last[tid] = set()
            elif ev == "Stack":
                key = (col(row, ev, "TimeStamp"), col(row, ev, "ThreadID"))
                # A stack carries its sample's timestamp; if the export differs, fall back to the
                # thread's latest sample.
                s = pending.get(key, last.get(key[1]))
                if s is not None:
                    fn = col(row, ev, "Image!Function")
                    if fn and fn not in s:
                        s.add(fn)
                        incl[fn] += 1
            elif ev == "CSwitch":
                p = col(row, ev, "New Process Name ( PID)")
                if proc_name in p.lower():
                    cswitch_in[col(row, ev, "Old Process Name ( PID)").split("(")[0].strip() or "?"] += 1
            elif ev == "ReadyThread":
                p = col(row, ev, "Rdy Process Name ( PID)") or col(row, ev, "Process Name ( PID)")
                if proc_name in p.lower():
                    ready[col(row, ev, "Process Name ( PID)").split("(")[0].strip() or "?"] += 1
    return {"samples": samples, "self_fn": self_fn, "self_mod": self_mod, "incl": incl,
            "threads": threads, "cswitch_in": cswitch_in, "ready": ready, "addrs": addrs,
            "bases": bases, "image_events": sorted(image_events),
            "fields": {k: list(v) for k, v in fields.items() if k in ("SampledProfile", "Stack", "CSwitch", "ReadyThread")}}


def write_report(path, title, iters_note, r, top):
    n = max(r["samples"], 1)
    with open(path, "w") as f:
        f.write(f"# {title}\n{iters_note}\nsamples in the benchmark process: {r['samples']}\n"
                f"threads with samples: {len(r['threads'])}\n"
                f"context switches into the process: {sum(r['cswitch_in'].values())}\n"
                f"readying events for its threads: {sum(r['ready'].values())}\n\n")
        f.write("## self, by module\n")
        for k, v in r["self_mod"].most_common(20):
            f.write(f"{100 * v / n:6.2f}% {v:8d} {k}\n")
        f.write("\n## self, by function\n")
        for k, v in r["self_fn"].most_common(top):
            f.write(f"{100 * v / n:6.2f}% {v:8d} {k}\n")
        f.write("\n## inclusive, by function (from sampled stacks)\n")
        for k, v in r["incl"].most_common(top):
            f.write(f"{100 * v / n:6.2f}% {v:8d} {k}\n")
        f.write("\n## switched in from (old process)\n")
        for k, v in r["cswitch_in"].most_common(10):
            f.write(f"{v:8d} {k}\n")
        f.write("\n## readied by (process)\n")
        for k, v in r["ready"].most_common(10):
            f.write(f"{v:8d} {k}\n")
        f.write("\n## hot addresses (module, offset from load base, samples, function)\n")
        f.write(f"bases: {json.dumps({k: hex(v) for k, v in r['bases'].items() if k.endswith(('.exe', 'dispenso.dll'))})}\n")
        f.write(f"image events: {r['image_events']}\n")
        for (m, rva, fn), v in r["addrs"].most_common(600):
            if m.split("@")[0].endswith((".exe", "dispenso.dll")):
                f.write(f"{m} {rva:#x} {v} {fn}\n")
        f.write(f"\n## dump columns\n{json.dumps(r['fields'], indent=1)}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="git repo or bundle")
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--baseline", default="main")
    ap.add_argument("--candidate", default="HEAD")
    ap.add_argument("--target", default="simple_pool_benchmark")
    ap.add_argument("--row", action="append", required=True, help="exact benchmark name; repeatable")
    ap.add_argument("--rounds", type=int, default=5, help="timed rounds, refs alternating")
    ap.add_argument("--min-time", type=float, default=0.5, help="seconds per row per timed round")
    ap.add_argument("--profile-time", type=float, default=8.0, help="seconds per row under WPR")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--keep-etl", action="store_true")
    ap.add_argument("--cmake-args", action="append", default=[])
    a = ap.parse_args()

    # Dependency DLLs (vcpkg's TBB) load from <prefix>\bin, as in run_benchmarks.py.
    bins = [os.path.join(p, "bin") for arg in a.cmake_args if arg.startswith("-DCMAKE_PREFIX_PATH=")
            for p in arg.split("=", 1)[1].split(";")]
    BENCH_ENV["PATH"] = os.pathsep.join(bins + [BENCH_ENV.get("PATH", "")])
    work = a.work_dir
    out = work / "out"
    out.mkdir(parents=True, exist_ok=True)
    refs = {"baseline": a.baseline, "candidate": a.candidate}
    built = {}
    for k, ref in refs.items():
        built[k] = build(a.repo, ref, work, a.target, a.cmake_args)
        print(f"{k}: {ref} {built[k][0]} {built[k][1]}", flush=True)

    # Timings, alternating refs every round so drift lands on both.
    times = collections.defaultdict(list)
    for rnd in range(a.rounds):
        for k in (("baseline", "candidate") if rnd % 2 == 0 else ("candidate", "baseline")):
            exe = built[k][1]
            for row in a.row:
                res = bench(exe, row_regex(row), work / f"t_{k}.json", a.min_time)
                for name, t in res.items():
                    times[(name, k)].append(t)
        print(f"timed round {rnd + 1}", flush=True)
    with open(out / "timings.md", "w") as f:
        f.write(f"baseline {refs['baseline']} {built['baseline'][0]}\n"
                f"candidate {refs['candidate']} {built['candidate'][0]}\n\n"
                "| row | baseline | candidate | cand/base | rounds |\n|---|---|---|---|---|\n")
        for row in a.row:
            b, c = times.get((row, "baseline"), []), times.get((row, "candidate"), [])
            if b and c:
                mb, mc = statistics.median(b), statistics.median(c)
                f.write(f"| {row} | {mb:.1f} | {mc:.1f} | {mc / mb:.2f} | {len(b)} |\n")
            else:
                f.write(f"| {row} | - | - | - | missing |\n")
    print(open(out / "timings.md").read(), flush=True)

    # The binaries and PDBs, so hot addresses can be disassembled elsewhere.
    for k in built:
        d = built[k][1].parent
        with zipfile.ZipFile(out / f"{k}_bin.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for pat in ("*.exe", "*.dll", "*.pdb"):
                for fp in d.glob(pat):
                    if fp.stem in (a.target, "dispenso") or fp.suffix == ".dll":
                        z.write(fp, fp.name)
    wpr = find_tool("wpr.exe")
    xperf = find_tool("xperf.exe")
    if not wpr:
        sys.exit("wpr.exe not found: timings only")
    sym = ";".join(str(built[k][1].parent) for k in built) + \
        ";srv*" + str(work / "symcache") + "*https://msdl.microsoft.com/download/symbols"
    env = dict(os.environ, _NT_SYMBOL_PATH=sym)
    run([wpr, "-cancel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for k in ("baseline", "candidate"):
        exe = built[k][1]
        for row in a.row:
            name = f"{k}_{slug(row)}"
            etl = work / f"{name}.etl"
            if run([wpr, "-start", "CPU", "-filemode"]).returncode != 0:
                print("wpr -start failed", flush=True)
                continue
            t0 = time.time()
            res = bench(exe, row_regex(row), work / f"p_{k}.json", a.profile_time)
            secs = time.time() - t0
            run([wpr, "-stop", etl], stdout=subprocess.DEVNULL)
            note = f"{refs[k]} {built[k][0][:12]}, {row}: {res.get(row, float('nan')):.1f} per iteration, {secs:.1f} s under WPR"
            if a.keep_etl and etl.exists():
                with zipfile.ZipFile(str(etl) + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
                    z.write(etl, etl.name)
                shutil.move(str(etl) + ".zip", out / (etl.name + ".zip"))
            if not xperf:
                print("xperf.exe not found: no text profile", flush=True)
                continue
            dump = work / f"{name}.csv"
            r = run([xperf, "-i", etl, "-o", dump, "-symbols"], env=env, stdout=subprocess.DEVNULL)
            if r.returncode != 0 or not dump.exists():
                print(f"xperf dump failed for {name}", flush=True)
                continue
            rep = parse_dump(dump, a.target.lower())
            write_report(out / f"{name}.txt", name, note, rep, a.top)
            print(f"{name}: {rep['samples']} samples", flush=True)
            dump.unlink()
            etl.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
