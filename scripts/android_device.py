#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Run cross-built benchmark executables on an Android device over adb.

Used by run_benchmarks.py --adb. The benchmarks are built on the host with the NDK's CMake
toolchain (see "Android" in scripts/BENCHMARKING.md); this module pushes them and the shared
libraries they need to the device, runs each one with `adb shell`, and reads the device's
description from getprop and /proc. Results come back in the same form run_benchmark() returns
on the host, so the output file is what the dashboard generator reads for every platform.
"""

import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

# The one directory the adb shell user may write to and execute from.
DEVICE_DIR = "/data/local/tmp/dispenso_bench"


class Device:
    def __init__(self, serial: Optional[str] = None, adb: str = "adb"):
        self.adb = [adb] + (["-s", serial] if serial else [])

    def _run(self, args: List[str], timeout: Optional[int] = 120, check: bool = True):
        r = subprocess.run(self.adb + args, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"adb {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}")
        return r

    def shell(self, command: str, timeout: Optional[int] = 120, check: bool = True):
        return self._run(["shell", command], timeout=timeout, check=check)

    def text(self, command: str) -> str:
        r = self.shell(command, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    def getprop(self, name: str) -> str:
        return self.text(f"getprop {shlex.quote(name)}")

    def check_connected(self) -> None:
        state = self._run(["get-state"], check=False)
        if state.returncode != 0 or state.stdout.strip() != "device":
            raise RuntimeError(
                "no authorized device (adb get-state: "
                f"{(state.stderr or state.stdout).strip()}); enable USB debugging and accept "
                "the prompt on the phone")

    def push(self, paths: List[Path]) -> None:
        self.shell(f"mkdir -p {DEVICE_DIR}")
        for p in paths:
            self._run(["push", str(p), f"{DEVICE_DIR}/{p.name}"], timeout=600)
            if p.suffix != ".so":
                self.shell(f"chmod 755 {DEVICE_DIR}/{shlex.quote(p.name)}")

    def thermal(self) -> Dict[str, Any]:
        """The device's thermal status and battery temperature, as far as the shell user sees."""
        out: Dict[str, Any] = {}
        ts = self.text("dumpsys thermalservice")
        m = re.search(r"Thermal Status:\s*(\d+)", ts)
        if m:
            out["thermal_status"] = int(m.group(1))  # 0 none ... 6 shutdown
        # dumpsys lists cached temperatures (the last values reported, possibly stale peaks) before
        # the current readings; use the current ones.
        current = ts.split("Current temperatures from HAL:", 1)
        current = current[1].split("Current cooling devices", 1)[0] if len(current) == 2 else ""
        temps = re.findall(r"mValue=([0-9.]+), mType=\d+, mName=([A-Za-z0-9_\-]+)", current)
        if temps:
            out["temperatures_c"] = {name: float(v) for v, name in temps[:16]}
        bat = self.text("dumpsys battery")
        m = re.search(r"temperature:\s*(\d+)", bat)
        if m:
            out["battery_temp_c"] = int(m.group(1)) / 10.0
        m = re.search(r"level:\s*(\d+)", bat)
        if m:
            out["battery_level"] = int(m.group(1))
        return out


def machine_info(dev: Device, timestamp: str) -> Dict[str, Any]:
    """The device's description, with the fields the dashboard and earlier Android results use."""
    info: Dict[str, Any] = {
        "timestamp": timestamp,
        "platform": "Android",
        "platform_release": dev.getprop("ro.build.version.release"),
        "platform_version": dev.getprop("ro.build.id"),
        "architecture": dev.text("uname -m"),
        "processor": dev.getprop("ro.product.cpu.abi"),
        "device_model": dev.getprop("ro.product.model"),
        "device_name": dev.getprop("ro.product.device"),
        "soc_manufacturer": dev.getprop("ro.soc.manufacturer"),
        "soc_model": dev.getprop("ro.soc.model"),
        "kernel": dev.text("uname -r"),
    }
    cpuinfo = dev.text("cat /proc/cpuinfo")
    parts = re.findall(r"CPU part\s*:\s*(0x[0-9a-f]+)", cpuinfo)
    impl = re.findall(r"CPU implementer\s*:\s*(0x[0-9a-f]+)", cpuinfo)
    if impl:
        info["cpu_implementer"] = impl[0]
    if parts:
        # Phones mix core types; list each CPU's part in CPU order.
        info["cpu_parts"] = parts
    cores = dev.text("nproc")
    if cores.isdigit():
        info["cpu_cores"] = int(cores)
    freqs = dev.text("cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq").split()
    freqs = [int(f) for f in freqs if f.isdigit()]
    if freqs:
        info["cpu_max_freq_mhz"] = max(freqs) // 1000
        info["cpu_max_freq_mhz_per_cpu"] = [f // 1000 for f in freqs]
    m = re.search(r"MemTotal:\s*(\d+)\s*kB", dev.text("cat /proc/meminfo"))
    if m:
        info["memory_kb"] = int(m.group(1))
        info["memory_gb"] = round(int(m.group(1)) / 1024 / 1024, 1)
    info["cpu_freq_pinned"] = False  # not possible without root
    soc = re.sub(r"[^a-z0-9]+", "-", (info.get("soc_model") or "unknown").lower()).strip("-")
    info["platform_id"] = f"android-{soc}-{info.get('cpu_cores', 0)}c"
    return info


def run_benchmark(
    dev: Device,
    name: str,
    bench_args: List[str],
    timeout_seconds: int,
    strip_dirs,
) -> Dict[str, Any]:
    """Run one pushed benchmark on the device; the result has run_benchmark()'s shape."""
    cmd = (f"cd {DEVICE_DIR} && LD_LIBRARY_PATH={DEVICE_DIR} ./{shlex.quote(name)} "
           + " ".join(shlex.quote(a) for a in bench_args))
    print(f"Running on device: {name}...")
    before = dev.thermal()
    try:
        r = dev.shell(cmd, timeout=timeout_seconds, check=False)
    except subprocess.TimeoutExpired:
        return {"name": name, "success": False, "error": f"Timeout after {timeout_seconds} seconds"}
    after = dev.thermal()
    if r.returncode != 0:
        return {"name": name, "success": False,
                "error": r.stderr or r.stdout or f"exit code {r.returncode}"}
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"name": name, "success": True, "raw_output": r.stdout}
    context = data.get("context") if isinstance(data, dict) else None
    if isinstance(context, dict) and isinstance(context.get("executable"), str):
        context["executable"] = strip_dirs(context["executable"])
    if isinstance(context, dict):
        context.pop("host_name", None)  # as run_benchmark() does on the host
    return {"name": name, "success": True, "data": data,
            "thermal_before": before, "thermal_after": after}


def shared_libraries(build_dir: Path, extra: List[Path]) -> List[Path]:
    """The shared libraries the benchmarks load: the build's own, libc++_shared and libomp from the
    NDK the build used, and any given with --adb-lib (for example TBB's)."""
    libs = {p.name: p for p in build_dir.rglob("*.so*") if p.is_file() and ".so" in p.name}
    cache = build_dir / "CMakeCache.txt"
    if cache.exists():
        # The NDK's CMake toolchain file is <ndk>/build/cmake/android.toolchain.cmake.
        m = re.search(r"^CMAKE_TOOLCHAIN_FILE:\w+=(.+android\.toolchain\.cmake)$",
                      cache.read_text(), re.M)
        if m:
            ndk = Path(m.group(1).strip()).parents[2]
            # libc++_shared (ANDROID_STL=c++_shared) and the NDK's OpenMP runtime, which the
            # OpenMP benchmarks link as a shared library.
            for pattern in (
                "toolchains/llvm/prebuilt/*/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so",
                "toolchains/llvm/prebuilt/*/lib/clang/*/lib/linux/aarch64/libomp.so",
            ):
                found = sorted(ndk.glob(pattern))
                if found:
                    libs[found[-1].name] = found[-1]
    for p in extra:
        for f in ([p] if p.is_file() else [q for q in p.rglob("*.so*") if q.is_file()]):
            libs[f.name] = f
    return sorted(libs.values())
