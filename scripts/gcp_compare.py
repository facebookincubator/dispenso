#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Run compare_refs.py comparisons on Google Cloud spot VMs, unattended.

Credentials come from the gcloud CLI on this machine (gcloud auth login) and, on the VM, from the
service account attached to it; nothing here takes or stores a key. Everything else is an argument:
the project, zone, results bucket, machine type and OS image.

    gcp_compare.py setup   --project P --region R --bucket B
    gcp_compare.py verify  --project P --bucket B                # check what setup made
    gcp_compare.py launch  --project P --zone Z --bucket B --machine-type T --os ubuntu \\
                           --bundle dispenso.bundle [--smoke] [--max-hours 6] [-- compare_refs args]
    gcp_compare.py status  --project P --zone Z --bucket B --run RUN
    gcp_compare.py resume  --project P --zone Z --run RUN      # restart after a spot eviction
    gcp_compare.py fetch   --bucket B --run RUN [--dest DIR]
    gcp_compare.py finish  --project P --zone Z --bucket B --run RUN [--dest DIR]  # fetch, delete
    gcp_compare.py delete  --project P --zone Z --run RUN
    gcp_compare.py list    --project P                           # every dispenso VM and its state

setup creates the bucket (results deleted after 90 days) and a service account that may write only
to that bucket. launch uploads the bundle to gs://B/runs/RUN/, then creates a spot VM whose startup
script fetches it, runs the tests, then compare_refs.py, uploads progress as it goes and the results
zip at the end, and powers off; it powers off on every other exit too, failures included. A spot
eviction or the --max-hours limit (a hang) stops the VM with its disk kept; resume starts it again
and the run continues where it stopped (compare_refs.py skips finished steps). A stopped VM costs
only its disk: finish fetches the results and deletes the VM with its disk.
"""

import argparse
import datetime
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

SA_NAME = "dispenso-bench"

# OS image (family, project) and the boot script flavour each OS uses.
IMAGES = {
    "ubuntu": ("ubuntu-2404-lts-amd64", "ubuntu-os-cloud", "linux"),
    "ubuntu-arm": ("ubuntu-2404-lts-arm64", "ubuntu-os-cloud", "linux"),
    "windows": ("windows-2022", "windows-cloud", "windows"),
    "freebsd": ("freebsd-15-2-amd64-ufs", "freebsd-org-cloud-dev", "freebsd"),
    "freebsd14": ("freebsd-14-4-amd64-ufs", "freebsd-org-cloud-dev", "freebsd"),
}

# A short run that exercises every step (build, tests, two suites, upload) in a few minutes.
SMOKE_ARGS = ["-B", "simple_pool|idle_pool", "--rounds", "1", "--min-time", "0.05",
              "-f", "/(1|2|4)/(1000|10000)/"]


def run(cmd, check=True, capture=False):
    print("+ " + " ".join(cmd), file=sys.stderr)
    r = subprocess.run(cmd, check=check, text=True,
                       stdout=subprocess.PIPE if capture else None)
    return r.stdout if capture else r.returncode


def sa_email(project):
    return f"{SA_NAME}@{project}.iam.gserviceaccount.com"


def vm_name(run_id):
    return f"dispenso-{run_id}"


def cmd_setup(a):
    bucket = f"gs://{a.bucket}"
    run(["gcloud", "services", "enable", "compute.googleapis.com", "storage.googleapis.com",
         "iam.googleapis.com", "--project", a.project])
    run(["gcloud", "storage", "buckets", "create", bucket, "--project", a.project,
         "--location", a.region, "--uniform-bucket-level-access"], check=False)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"rule": [{"action": {"type": "Delete"}, "condition": {"age": 90}}]}, f)
    run(["gcloud", "storage", "buckets", "update", bucket, f"--lifecycle-file={f.name}"])
    run(["gcloud", "iam", "service-accounts", "create", SA_NAME, "--project", a.project,
         "--display-name", "dispenso benchmark VMs"], check=False)
    # Read and write objects in this bucket only; no project-wide roles.
    run(["gcloud", "storage", "buckets", "add-iam-policy-binding", bucket,
         f"--member=serviceAccount:{sa_email(a.project)}", "--role=roles/storage.objectAdmin"])
    print(f"ready: bucket {bucket}, service account {sa_email(a.project)}")


LINUX_STARTUP = r"""#!/bin/bash
# dispenso compare run (startup script: runs at every boot, resumes where it stopped).
set -uo pipefail
# The guest agent runs this with almost no environment: no HOME, and a PATH without the sbin
# directories (poweroff included).
export HOME=/root PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin
M=http://metadata.google.internal/computeMetadata/v1/instance/attributes
meta() { curl -sf -H "Metadata-Flavor: Google" "$M/$1"; }
BUCKET=$(meta dispenso-bucket); RUN=$(meta dispenso-run); ARGS=$(meta dispenso-args)
W=/var/lib/dispenso-compare; mkdir -p $W; cd $W
DST=gs://$BUCKET/runs/$RUN
up() { gcloud storage cp "$@" $DST/ >/dev/null 2>&1 || true; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $W/vm.log; up $W/vm.log; }
# Power off however the script ends, so a failed step does not leave the VM running (and billing)
# until --max-run-duration stops it. If a clean shutdown has not finished two minutes later, power
# off through the kernel (Linux); --max-run-duration remains the last resort.
halt_vm() {
  [ -n "${UPLOADER:-}" ] && kill "$UPLOADER" 2>/dev/null
  log "exit, powering off"
  sync
  # -p: FreeBSD's -h halts without powering off.
  if [ "$(uname)" = FreeBSD ]; then H=-p; else H=-h; fi
  shutdown $H now >>$W/vm.log 2>&1 || poweroff >>$W/vm.log 2>&1 || log "shutdown failed: $?"
  up $W/vm.log
  sleep 120
  log "still up, forcing power off"; sync
  [ -w /proc/sysrq-trigger ] && echo o > /proc/sysrq-trigger
}
trap halt_vm EXIT
[ -f $W/FINISHED ] && exit 0
log "boot"
if [ ! -f $W/deps.ok ]; then
  if command -v apt-get >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q && apt-get install -y -q build-essential cmake git python3 libtbb-dev \
      numactl zip >>$W/deps.log 2>&1 || { log "apt-get failed"; up $W/deps.log; exit 1; }
    # perf, for the profiling phase; not every kernel has a matching package.
    apt-get install -y -q linux-tools-common "linux-tools-$(uname -r)" >>$W/deps.log 2>&1 || true
  else
    env ASSUME_ALWAYS_YES=yes pkg install cmake git python3 onetbb bash zip curl google-cloud-sdk >>$W/deps.log 2>&1
  fi
  touch $W/deps.ok; log "deps installed"; up $W/deps.log
fi
if [ ! -f sysinfo.txt ]; then
  { uname -a; nproc 2>/dev/null || sysctl -n hw.ncpu; sysctl -n hw.model 2>/dev/null; lscpu 2>/dev/null
    if [ "$(uname)" = FreeBSD ]; then
      echo "--- rseq/membarrier headers"; ls -l /usr/include/sys/rseq.h /usr/include/sys/membarrier.h 2>&1
      grep -n "rseq_abi\|__rseq\|RSEQ_SIG\|cpu_id" /usr/include/sys/rseq.h 2>&1 | head -40
      echo "--- libc/libthr rseq symbols"
      for l in /lib/libc.so.7 /lib/libthr.so.3; do nm -D $l 2>/dev/null | grep -i "rseq\|membarrier"; done
    fi; } > sysinfo.txt 2>&1
  up sysinfo.txt
fi
[ -f dispenso.bundle ] || gcloud storage cp $DST/dispenso.bundle . || { log "no bundle"; exit 1; }
# Upload progress every 5 minutes while the run goes on.
( while sleep 300; do up compare/progress.log; up $W/vm.log; done ) &
UPLOADER=$!
eval "set -- $ARGS"
CAND=HEAD; prev=""; for x in "$@"; do [ "$prev" = --candidate ] && CAND=$x; prev=$x; done
if [ ! -f $W/tests.done ]; then
  rm -rf tsrc; git clone -q dispenso.bundle tsrc && git -C tsrc checkout -q "origin/$CAND" 2>/dev/null \
    || git -C tsrc checkout -q "$CAND"
  cmake -S tsrc -B tbuild -DCMAKE_BUILD_TYPE=Release -DDISPENSO_BUILD_TESTS=ON >$W/tests.log 2>&1 &&
    cmake --build tbuild -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" >>$W/tests.log 2>&1 &&
    (cd tbuild && ctest --output-on-failure -j8 --timeout 600 -LE flaky >>$W/tests.log 2>&1)
  echo "tests exit $?" >> $W/tests.log
  # Timing-sensitive tests alone, so the other test binaries' threads do not skew them.
  (cd tbuild && ctest --output-on-failure -j1 --timeout 600 -L flaky >>$W/tests.log 2>&1)
  echo "flaky-labelled tests (serial) exit $?" >> $W/tests.log
  touch $W/tests.done; log "tests: $(grep -E '^tests exit|^flaky' $W/tests.log | tr '\n' ' ')"
  up $W/tests.log
fi
[ -d runner ] || git clone -q dispenso.bundle runner
git -C runner checkout -q "origin/$CAND" 2>/dev/null || git -C runner checkout -q "$CAND"
log "compare start"
bash runner/scripts/compare_main_tip.sh --repo $W/dispenso.bundle --work-dir $W/compare "$@" \
  >>$W/compare.log 2>&1
log "compare exit $?"
up $W/compare/compare_*.zip; up $W/compare.log; up compare/progress.log
touch $W/FINISHED; log "finished"; up $W/FINISHED
"""


WINDOWS_STARTUP = r"""
# dispenso compare run (windows-startup-script-ps1: runs at every boot, resumes where it stopped).
$ErrorActionPreference = "Continue"
$M = "http://metadata.google.internal/computeMetadata/v1/instance/attributes"
function Meta($k) { try { (Invoke-RestMethod -Headers @{"Metadata-Flavor"="Google"} -Uri "$M/$k") } catch { "" } }
$Bucket = Meta "dispenso-bucket"; $Run = Meta "dispenso-run"; $ArgLine = Meta "dispenso-args"
$Mode = Meta "dispenso-mode"
$W = "C:\dispenso-compare"; New-Item -ItemType Directory -Force -Path $W | Out-Null; Set-Location $W
$Dst = "gs://$Bucket/runs/$Run"
function Up($f) { if (Test-Path $f) { gcloud storage cp $f "$Dst/" 2>$null | Out-Null } }
function Log($m) { "$(Get-Date -Format o) $m" | Add-Content "$W\vm.log"; Up "$W\vm.log" }
if (Test-Path "$W\FINISHED") { Stop-Computer -Force; exit 0 }
Log "boot"
powercfg /setactive SCHEME_MIN
# Official installers, pinned, fetched directly (Chocolatey's community feed refuses cloud VMs
# often enough to lose runs).
function Fetch($url, $out) {
  for ($i = 0; $i -lt 4; $i++) {
    try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $out; return $true } catch { Start-Sleep 15 }
  }
  Log "download failed: $url"; return $false
}
function Fail($m) { Log $m; Up "$W\deps.log"; Up "$W\tests.log"; Stop-Computer -Force; exit 1 }
function RefreshPath { $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User") }
$A = @(); if ($ArgLine) { $A = [regex]::Matches($ArgLine, "'[^']*'|\S+") | ForEach-Object { $_.Value.Trim("'") } }
if ($Mode -eq "wrapper") {
  # Wrapper mode: what a person runs on a bare machine of their own. compare_main_tip.ps1 (uploaded
  # with the run) next to the bundle, run standalone with -Setup -Tests, installs everything itself.
  if (-not (Test-Path "$W\dispenso.bundle")) { gcloud storage cp "$Dst/dispenso.bundle" "$W\" }
  gcloud storage cp "$Dst/compare_main_tip.ps1" "$W\" 2>$null
  Log "wrapper start"
  # In the background, uploading its log every two minutes so a hang shows where it stopped.
  $wa = @("-ExecutionPolicy", "Bypass", "-File", "$W\compare_main_tip.ps1", "-Setup", "-Tests",
          "-Repo", "$W\dispenso.bundle", "-WorkDir", "$W\wrap") + $A
  $p = Start-Process powershell -ArgumentList $wa -NoNewWindow -PassThru `
    -RedirectStandardOutput "$W\wrapper.log" -RedirectStandardError "$W\wrapper.err"
  while (-not $p.WaitForExit(120000)) {
    Up "$W\wrapper.log"; Up "$W\wrapper.err"; Up "$W\wrap\tests.log"; Up "$W\wrap\progress.log"
  }
  Log "wrapper exit $($p.ExitCode)"; Up "$W\wrapper.err"
  Up "$W\wrapper.log"; Up "$W\wrap\tests.log"
  Get-ChildItem "$W\wrap" -Filter "compare_*.zip" -ErrorAction SilentlyContinue | ForEach-Object { Up $_.FullName }
  New-Item "$W\FINISHED" | Out-Null; Log "finished"; Up "$W\FINISHED"
  Stop-Computer -Force; exit 0
}
if (-not (Test-Path "$W\deps.ok")) {
  [System.Net.ServicePointManager]::SecurityProtocol = 3072
  $dl = "$W\dl"; New-Item -ItemType Directory -Force -Path $dl | Out-Null
  $ProgressPreference = "SilentlyContinue"
  if (Fetch "https://github.com/git-for-windows/git/releases/download/v2.47.1.windows.1/Git-2.47.1-64-bit.exe" "$dl\git.exe") {
    Start-Process -Wait "$dl\git.exe" -ArgumentList "/VERYSILENT","/NORESTART","/NOCANCEL","/SP-" }
  if (Fetch "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe" "$dl\python.exe") {
    Start-Process -Wait "$dl\python.exe" -ArgumentList "/quiet","InstallAllUsers=1","PrependPath=1","Include_test=0" }
  if (Fetch "https://github.com/Kitware/CMake/releases/download/v3.31.2/cmake-3.31.2-windows-x86_64.msi" "$dl\cmake.msi") {
    Start-Process -Wait msiexec.exe -ArgumentList "/i","$dl\cmake.msi","/qn","ADD_CMAKE_TO_PATH=System" }
  if (Fetch "https://aka.ms/vs/17/release/vs_buildtools.exe" "$dl\vs_buildtools.exe") {
    Start-Process -Wait "$dl\vs_buildtools.exe" -ArgumentList "--quiet","--wait","--norestart","--nocache",
      "--add","Microsoft.VisualStudio.Workload.VCTools","--includeRecommended" }
  RefreshPath
  foreach ($t in "git","python","cmake") {
    if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Fail "deps: $t missing" } }
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not ((Test-Path $vswhere) -and (& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath))) {
    Fail "deps: MSVC tools missing" }
  git clone --quiet https://github.com/microsoft/vcpkg "$W\vcpkg" *>> "$W\deps.log"
  & "$W\vcpkg\bootstrap-vcpkg.bat" -disableMetrics *>> "$W\deps.log"
  & "$W\vcpkg\vcpkg.exe" install tbb:x64-windows *>> "$W\deps.log"
  if ($LASTEXITCODE -ne 0) { Fail "deps: vcpkg tbb failed" }
  New-Item "$W\deps.ok" | Out-Null; Log "deps installed"; Up "$W\deps.log"
}
RefreshPath
$env:VCPKG_ROOT = "$W\vcpkg"
if (-not (Test-Path "$W\dispenso.bundle")) { gcloud storage cp "$Dst/dispenso.bundle" "$W\" }
$Cand = "HEAD"; for ($i = 0; $i -lt $A.Count - 1; $i++) { if ($A[$i] -eq "--candidate") { $Cand = $A[$i+1] } }
if ($Mode -eq "profile") {
  # Profile mode: scripts/profile_windows.py (uploaded with the run) builds the two refs, times
  # the rows and records them under WPR; the Windows Performance Toolkit supplies xperf.
  if (-not (Test-Path "$W\wpt.ok")) {
    if (Fetch "https://go.microsoft.com/fwlink/?linkid=2289980" "$W\dl\adksetup.exe") {
      Start-Process -Wait "$W\dl\adksetup.exe" -ArgumentList "/quiet","/norestart","/ceip","off",
        "/features","OptionId.WindowsPerformanceToolkit" }
    if (Test-Path "${env:ProgramFiles(x86)}\Windows Kits\10\Windows Performance Toolkit\xperf.exe") {
      New-Item "$W\wpt.ok" | Out-Null; Log "wpt installed" } else { Log "wpt missing: timings and traces only" }
  }
  gcloud storage cp "$Dst/profile_windows.py" "$W\" 2>$null
  if (-not (Test-Path "$W\deps\taskflow-3.11.0")) {
    git clone --quiet --depth 1 --branch v3.11.0 https://github.com/taskflow/taskflow.git "$W\deps\taskflow-3.11.0" }
  Log "profile start"
  python "$W\profile_windows.py" --repo "$W\dispenso.bundle" --work-dir "$W\profile" `
    "--cmake-args=-DBENCHMARK_WITHOUT_FOLLY=ON" "--cmake-args=-DDISPENSO_DEPS_DIR=$W\deps" `
    "--cmake-args=-DCMAKE_PREFIX_PATH=$W\vcpkg\installed\x64-windows" @A *>> "$W\profile.log"
  Log "profile exit $LASTEXITCODE"
  Get-ChildItem "$W\profile\out" -ErrorAction SilentlyContinue | ForEach-Object { gcloud storage cp $_.FullName "$Dst/profile/" 2>$null }
  Up "$W\profile.log"
  New-Item "$W\FINISHED" | Out-Null; Log "finished"; Up "$W\FINISHED"
  Stop-Computer -Force; exit 0
}
if ($Mode -eq "timed") {
  # Timed-task mode: scripts/timed_stress_windows.py (uploaded with the run) builds
  # timed_task_test for the two refs and counts its failures under load.
  gcloud storage cp "$Dst/timed_stress_windows.py" "$W\" 2>$null
  if (-not (Test-Path "$W\deps\taskflow-3.11.0")) {
    git clone --quiet --depth 1 --branch v3.11.0 https://github.com/taskflow/taskflow.git "$W\deps\taskflow-3.11.0" }
  Log "timed start"
  python "$W\timed_stress_windows.py" --repo "$W\dispenso.bundle" --work-dir "$W\timed" `
    "--cmake-args=-DBENCHMARK_WITHOUT_FOLLY=ON" "--cmake-args=-DDISPENSO_DEPS_DIR=$W\deps" `
    "--cmake-args=-DCMAKE_PREFIX_PATH=$W\vcpkg\installed\x64-windows" @A *>> "$W\timed.log"
  Log "timed exit $LASTEXITCODE"
  Get-ChildItem "$W\timed\out" -ErrorAction SilentlyContinue | ForEach-Object { gcloud storage cp $_.FullName "$Dst/timed/" 2>$null }
  Up "$W\timed.log"
  New-Item "$W\FINISHED" | Out-Null; Log "finished"; Up "$W\FINISHED"
  Stop-Computer -Force; exit 0
}
$Job = Start-Job { param($d, $w) while ($true) { Start-Sleep 300; gcloud storage cp "$w\compare\progress.log" "$d/" 2>$null } } -ArgumentList $Dst, $W
if (-not (Test-Path "$W\tests.done")) {
  git clone --quiet "$W\dispenso.bundle" "$W\tsrc"; git -C "$W\tsrc" checkout --quiet "origin/$Cand" 2>$null
  if ($LASTEXITCODE -ne 0) { git -C "$W\tsrc" checkout --quiet $Cand }
  cmake -S "$W\tsrc" -B "$W\tbuild" -DDISPENSO_BUILD_TESTS=ON *> "$W\tests.log"
  if ($LASTEXITCODE -ne 0) { "tests configure failed" | Add-Content "$W\tests.log" }
  cmake --build "$W\tbuild" --config Release --parallel *>> "$W\tests.log"
  if ($LASTEXITCODE -ne 0) { "tests build failed" | Add-Content "$W\tests.log" }
  ctest --test-dir "$W\tbuild" -C Release --output-on-failure -j8 --timeout 600 -LE flaky *>> "$W\tests.log"
  $te = $LASTEXITCODE; "tests exit $te" | Add-Content "$W\tests.log"
  # Timing-sensitive tests alone, so the other test binaries' threads do not skew them.
  ctest --test-dir "$W\tbuild" -C Release --output-on-failure -j1 --timeout 600 -L flaky *>> "$W\tests.log"
  $tf = $LASTEXITCODE; "flaky-labelled tests (serial) exit $tf" | Add-Content "$W\tests.log"
  New-Item "$W\tests.done" | Out-Null
  Log "tests: exit $te, flaky-labelled serial exit $tf"; Up "$W\tests.log"
}
if (-not (Test-Path "$W\runner")) { git clone --quiet "$W\dispenso.bundle" "$W\runner" }
git -C "$W\runner" checkout --quiet "origin/$Cand" 2>$null
if ($LASTEXITCODE -ne 0) { git -C "$W\runner" checkout --quiet $Cand }
$deps = "$W\deps"
if (-not (Test-Path "$deps\taskflow-3.11.0")) {
  git clone --quiet --depth 1 --branch v3.11.0 https://github.com/taskflow/taskflow.git "$deps\taskflow-3.11.0"
}
Log "compare start"
python "$W\runner\scripts\compare_refs.py" --repo "$W\dispenso.bundle" --work-dir "$W\compare" `
  "--cmake-args=-DBENCHMARK_WITHOUT_FOLLY=ON" "--cmake-args=-DDISPENSO_DEPS_DIR=$deps" `
  "--cmake-args=-DCMAKE_PREFIX_PATH=$W\vcpkg\installed\x64-windows" @A *>> "$W\compare.log"
Log "compare exit $LASTEXITCODE"
Get-ChildItem "$W\compare" -Filter "compare_*.zip" | ForEach-Object { Up $_.FullName }
Up "$W\compare.log"; Up "$W\compare\progress.log"
New-Item "$W\FINISHED" | Out-Null; Log "finished"; Up "$W\FINISHED"
Stop-Job $Job
Stop-Computer -Force
"""


# FreeBSD has no bash (nor curl) until pkg installs them: a /bin/sh preamble does that, then runs
# the Linux script with bash.
FREEBSD_BOOTSTRAP = """#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
command -v bash >/dev/null && command -v curl >/dev/null || env ASSUME_ALWAYS_YES=yes pkg install bash curl
mkdir -p /var/lib/dispenso-compare
cat > /var/lib/dispenso-compare/run.sh <<'DISPENSO_EOF'
%s
DISPENSO_EOF
exec /usr/local/bin/bash /var/lib/dispenso-compare/run.sh
"""


def startup_script(flavour):
    if flavour == "windows":
        return WINDOWS_STARTUP
    if flavour == "freebsd":
        return FREEBSD_BOOTSTRAP % LINUX_STARTUP
    return LINUX_STARTUP


def cmd_launch(a):
    family, image_project, flavour = IMAGES[a.os]
    run_id = a.run or datetime.datetime.now(datetime.timezone.utc).strftime("%m%d-%H%M") + "-" + a.os
    dst = f"gs://{a.bucket}/runs/{run_id}"
    if (a.profile or a.timed or a.wrapper) and flavour != "windows":
        sys.exit("--profile, --timed and --wrapper are Windows only for now")
    if a.profile + a.timed + a.wrapper > 1:
        sys.exit("--profile, --timed and --wrapper are separate runs")
    compare_args = (SMOKE_ARGS if a.smoke and not (a.profile or a.timed or a.wrapper) else []) + a.compare_args
    with tempfile.NamedTemporaryFile("w", suffix=".ps1" if flavour == "windows" else ".sh",
                                     delete=False) as f:
        f.write(startup_script(flavour))
    # Shell-quoted for the boot script's eval; a file, since metadata flags split on commas.
    with tempfile.NamedTemporaryFile("w", suffix=".args", delete=False) as g:
        g.write(shlex.join(compare_args))
    key = "windows-startup-script-ps1" if flavour == "windows" else "startup-script"
    # C4/C4D/C4A boot only from Hyperdisk; older series use persistent disks.
    disk = "hyperdisk-balanced" if a.machine_type.split("-")[0] in ("c4", "c4d", "c4a") else "pd-balanced"
    cmd = ["gcloud", "compute", "instances", "create", vm_name(run_id), "--project", a.project,
           "--zone", a.zone, "--machine-type", a.machine_type,
           "--provisioning-model=SPOT", "--instance-termination-action=STOP",
           f"--max-run-duration={a.max_hours}h",
           f"--image-family={family}", f"--image-project={image_project}",
           f"--boot-disk-size={a.disk_gb or (120 if flavour == 'windows' else 50)}GB", f"--boot-disk-type={disk}",
           f"--service-account={sa_email(a.project)}",
           "--scopes=https://www.googleapis.com/auth/devstorage.read_write",
           f"--metadata=dispenso-bucket={a.bucket},dispenso-run={run_id}"
           + (",dispenso-mode=profile" if a.profile else "")
           + (",dispenso-mode=timed" if a.timed else "")
           + (",dispenso-mode=wrapper" if a.wrapper else ""),
           f"--metadata-from-file={key}={f.name},dispenso-args={g.name}"]
    if a.pmu:
        cmd.append("--performance-monitoring-unit=standard")
    if a.dry_run:
        print(shlex.join(cmd))
        print("dispenso-args:", open(g.name).read())
        return
    # A reused run name would leave the old run's FINISHED marker (and results) in place.
    if subprocess.run(["gcloud", "storage", "ls", f"{dst}/", "--project", a.project],
                      capture_output=True).returncode == 0:
        sys.exit(f"run {a.run} already has results under {dst}/; pick another --run")
    run(["gcloud", "storage", "cp", str(a.bundle), f"{dst}/dispenso.bundle"])
    for flag, script in ((a.profile, "profile_windows.py"), (a.timed, "timed_stress_windows.py"),
                         (a.wrapper, "compare_main_tip.ps1")):
        if flag:
            run(["gcloud", "storage", "cp", str(Path(__file__).with_name(script)), f"{dst}/{script}"])
    run(cmd)
    print(f"run {run_id}: results under {dst}/")


def cmd_verify(a):
    """Checks the bucket, its lifecycle rule, the service account and its one binding."""
    ok = True
    def check(what, good):
        nonlocal ok
        ok &= bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {what}")
    desc = subprocess.run(["gcloud", "storage", "buckets", "describe", f"gs://{a.bucket}",
                           "--project", a.project, "--format=json"], text=True, capture_output=True)
    check(f"bucket gs://{a.bucket} exists", desc.returncode == 0)
    if desc.returncode == 0:
        b = json.loads(desc.stdout)
        rules = (b.get("lifecycle_config") or b.get("lifecycle") or {}).get("rule", [])
        check("objects deleted after 90 days", any(r.get("condition", {}).get("age") == 90 for r in rules))
    sa = subprocess.run(["gcloud", "iam", "service-accounts", "describe", sa_email(a.project),
                         "--project", a.project, "--format=value(email)"], text=True, capture_output=True)
    check(f"service account {sa_email(a.project)} exists", sa.returncode == 0)
    pol = subprocess.run(["gcloud", "storage", "buckets", "get-iam-policy", f"gs://{a.bucket}",
                          "--format=json"], text=True, capture_output=True)
    member = f"serviceAccount:{sa_email(a.project)}"
    roles = [x["role"] for x in json.loads(pol.stdout or "{}").get("bindings", []) if member in x.get("members", [])]
    check("service account may write objects in the bucket", "roles/storage.objectAdmin" in roles)
    proj = subprocess.run(["gcloud", "projects", "get-iam-policy", a.project, "--format=json"],
                          text=True, capture_output=True)
    wide = [x["role"] for x in json.loads(proj.stdout or "{}").get("bindings", []) if member in x.get("members", [])]
    check("service account has no project-wide roles" + (f" (has {wide})" if wide else ""), not wide)
    sys.exit(0 if ok else 1)


def cmd_list(a):
    run(["gcloud", "compute", "instances", "list", "--project", a.project, "--filter=name~^dispenso-",
         "--format=table(name,zone.basename(),machineType.basename(),status,scheduling.provisioningModel)"])


def cmd_finish(a):
    cmd_fetch(a)
    cmd_delete(a)


def cmd_status(a):
    run(["gcloud", "compute", "instances", "describe", vm_name(a.run), "--project", a.project,
         "--zone", a.zone, "--format=value(status)"], check=False)
    run(["gcloud", "storage", "cat", f"gs://{a.bucket}/runs/{a.run}/vm.log"], check=False)
    run(["gcloud", "storage", "cat", f"gs://{a.bucket}/runs/{a.run}/progress.log"], check=False)


def cmd_resume(a):
    run(["gcloud", "compute", "instances", "start", vm_name(a.run), "--project", a.project,
         "--zone", a.zone])


def cmd_fetch(a):
    dest = Path(a.dest or f"gcp_results/{a.run}")
    dest.mkdir(parents=True, exist_ok=True)
    run(["gcloud", "storage", "cp", "-r", f"gs://{a.bucket}/runs/{a.run}/*", str(dest)], check=False)
    print(f"fetched into {dest}")


def cmd_delete(a):
    run(["gcloud", "compute", "instances", "delete", vm_name(a.run), "--project", a.project,
         "--zone", a.zone, "--quiet"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--project", required=True)
    s.add_argument("--region", required=True)
    s.add_argument("--bucket", required=True)
    l = sub.add_parser("launch")
    for k in ("--project", "--zone", "--bucket", "--machine-type"):
        l.add_argument(k, required=True)
    l.add_argument("--os", choices=sorted(IMAGES), default="ubuntu")
    l.add_argument("--bundle", type=Path, required=True)
    l.add_argument("--run", help="run id (default: date, time and OS)")
    l.add_argument("--smoke", action="store_true", help="a few-minute run of every step")
    l.add_argument("--max-hours", type=int, default=6)
    l.add_argument("--disk-gb", type=int, default=None, help="default 50, Windows 120")
    l.add_argument("--pmu", action="store_true", help="expose hardware counters (some series)")
    l.add_argument("--profile", action="store_true",
                   help="Windows: run profile_windows.py (args after --) instead of compare_refs")
    l.add_argument("--timed", action="store_true",
                   help="Windows: run timed_stress_windows.py (args after --) instead of compare_refs")
    l.add_argument("--wrapper", action="store_true",
                   help="Windows: on the bare VM, run compare_main_tip.ps1 -Setup -Tests standalone "
                        "(its args after --), as on a fresh machine of one's own")
    l.add_argument("--dry-run", action="store_true", help="print the command and script only")
    l.add_argument("compare_args", nargs=argparse.REMAINDER, help="after --: compare_refs args")
    for name in ("status", "resume", "delete", "finish"):
        p = sub.add_parser(name)
        p.add_argument("--project", required=True)
        p.add_argument("--zone", required=True)
        p.add_argument("--run", required=True)
        if name in ("status", "finish"):
            p.add_argument("--bucket", required=True)
        if name == "finish":
            p.add_argument("--dest")
    v = sub.add_parser("verify")
    v.add_argument("--project", required=True)
    v.add_argument("--bucket", required=True)
    li = sub.add_parser("list")
    li.add_argument("--project", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--bucket", required=True)
    f.add_argument("--run", required=True)
    f.add_argument("--dest")
    a = ap.parse_args()
    if getattr(a, "compare_args", None) and a.compare_args[:1] == ["--"]:
        a.compare_args = a.compare_args[1:]
    {"setup": cmd_setup, "verify": cmd_verify, "launch": cmd_launch, "status": cmd_status,
     "resume": cmd_resume, "fetch": cmd_fetch, "finish": cmd_finish, "delete": cmd_delete,
     "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
