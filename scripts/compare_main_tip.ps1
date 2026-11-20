# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

<#
.SYNOPSIS
Compare two dispenso revisions on this Windows machine with every benchmark, peer libraries
included, and leave one results .zip to bring back.

.DESCRIPTION
A thin wrapper around compare_refs.py: checks the tools it needs, fetches Taskflow if missing,
points the build at TBB from vcpkg when VCPKG_ROOT is set, then runs unattended. Rerun the same
command with the same -WorkDir to resume after an interruption.

Prerequisites: Git, CMake, Python 3 and Visual Studio 2022 (or its Build Tools) with the C++
workload. For the TBB rows: vcpkg install tbb:x64-windows, with VCPKG_ROOT set. Use the High
or Ultimate Performance power plan, stay plugged in, and keep the machine otherwise idle; the
power plan is recorded in the results.

-Setup installs whatever of those is missing (from an elevated PowerShell): Git, Python and CMake
from their official installers, the Visual Studio 2022 Build Tools with the C++ workload, and
vcpkg with TBB under -DepsDir; it also selects the High Performance power plan. -Tests builds
the candidate with its tests and runs them before the comparison (log in <WorkDir>\tests.log).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\compare_main_tip.ps1 -Repo C:\work\dispenso.bundle -Candidate my-branch

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\compare_main_tip.ps1 -Setup -Tests -Repo C:\work\dispenso.bundle -Candidate my-branch

The script also runs on its own: copy it next to a bundle and run it from there (with -Repo); it
takes the comparison scripts from the candidate in the bundle.
#>
param(
  [string]$Repo = "",
  [string]$Baseline = "main",
  [string]$Candidate = "HEAD",
  [string]$WorkDir = "compare_work",
  [int]$Rounds = 3,
  [string]$Benchmarks = "",
  [string]$DepsDir = "$env:USERPROFILE\dispenso_deps",
  [switch]$Setup,
  [switch]$Tests
)
$ErrorActionPreference = "Stop"
if (-not $Repo) { $Repo = (Resolve-Path "$PSScriptRoot\..").Path }
# A profile under the Windows directory (the SYSTEM account's, as for a startup script) is
# redirected for 32-bit tools such as the 7-Zip vcpkg downloads: keep the dependencies elsewhere.
if ($DepsDir.StartsWith($env:windir, [System.StringComparison]::OrdinalIgnoreCase)) {
  $DepsDir = Join-Path $env:SystemDrive "dispenso_deps"
}
# Relative paths are taken from where the script is started; git and Python run elsewhere.
if (Test-Path $Repo) { $Repo = (Resolve-Path $Repo).Path }
if (-not [System.IO.Path]::IsPathRooted($WorkDir)) { $WorkDir = Join-Path (Get-Location).Path $WorkDir }
$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)

# A git command whose stderr is not an error (PowerShell 5.1 with "Stop" would treat a redirected
# stderr line as one); $LASTEXITCODE is left as git set it.
function Invoke-GitQuiet {
  $old = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  & git @args 2>&1 | Out-Null
  $ErrorActionPreference = $old
}

function Refresh-Path {
  $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
    [System.Environment]::GetEnvironmentVariable("Path", "User")
}

if ($Setup) {
  $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
  if (-not $admin) { Write-Error "-Setup installs software: run it from an elevated PowerShell (Run as administrator)"; exit 1 }
  [System.Net.ServicePointManager]::SecurityProtocol = 3072
  $ProgressPreference = "SilentlyContinue"
  $dl = Join-Path $env:TEMP "dispenso_setup"
  New-Item -ItemType Directory -Force -Path $dl | Out-Null
  function Fetch([string]$url, [string]$out) {
    for ($i = 0; $i -lt 4; $i++) {
      try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $out; return } catch { Start-Sleep 15 }
    }
    throw "download failed: $url"
  }
  # Pinned official installers, as the cloud runner uses (scripts/gcp_compare.py).
  if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Installing Git"
    Fetch "https://github.com/git-for-windows/git/releases/download/v2.47.1.windows.1/Git-2.47.1-64-bit.exe" "$dl\git.exe"
    Start-Process -Wait "$dl\git.exe" -ArgumentList "/VERYSILENT", "/NORESTART", "/NOCANCEL", "/SP-"
  }
  $havePython = $false
  foreach ($p in @("python", "py")) {
    $c = Get-Command $p -ErrorAction SilentlyContinue
    # The Microsoft Store alias (WindowsApps\python.exe) is not an installation.
    if ($c -and $c.Source -notlike "*WindowsApps*") { $havePython = $true }
  }
  if (-not $havePython) {
    Write-Host "Installing Python 3.12"
    Fetch "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe" "$dl\python.exe"
    Start-Process -Wait "$dl\python.exe" -ArgumentList "/quiet", "InstallAllUsers=1", "PrependPath=1", "Include_test=0"
  }
  if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    Write-Host "Installing CMake"
    Fetch "https://github.com/Kitware/CMake/releases/download/v3.31.2/cmake-3.31.2-windows-x86_64.msi" "$dl\cmake.msi"
    Start-Process -Wait msiexec.exe -ArgumentList "/i", "$dl\cmake.msi", "/qn", "ADD_CMAKE_TO_PATH=System"
  }
  $vsw = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not ((Test-Path $vsw) -and (& $vsw -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath))) {
    Write-Host "Installing the Visual Studio 2022 Build Tools with the C++ workload (several GB, 10-30 minutes)"
    Fetch "https://aka.ms/vs/17/release/vs_buildtools.exe" "$dl\vs_buildtools.exe"
    Start-Process -Wait "$dl\vs_buildtools.exe" -ArgumentList "--quiet", "--wait", "--norestart", "--nocache",
      "--add", "Microsoft.VisualStudio.Workload.VCTools", "--includeRecommended"
  }
  Refresh-Path
  if (-not ($env:VCPKG_ROOT -and (Test-Path "$env:VCPKG_ROOT\installed\x64-windows\include\tbb"))) {
    $vcpkg = Join-Path $DepsDir "vcpkg"
    if (-not (Test-Path "$vcpkg\vcpkg.exe")) {
      Write-Host "Installing vcpkg into $vcpkg"
      New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null
      if (-not (Test-Path $vcpkg)) { Invoke-GitQuiet clone --quiet https://github.com/microsoft/vcpkg $vcpkg }
      $ErrorActionPreference = "Continue"
      & "$vcpkg\bootstrap-vcpkg.bat" -disableMetrics
      $ErrorActionPreference = "Stop"
    }
    Write-Host "Building TBB with vcpkg (a few minutes)"
    $ErrorActionPreference = "Continue"
    & "$vcpkg\vcpkg.exe" install tbb:x64-windows
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0) { Write-Error "vcpkg install tbb:x64-windows failed"; exit 1 }
    $env:VCPKG_ROOT = $vcpkg
    [System.Environment]::SetEnvironmentVariable("VCPKG_ROOT", $vcpkg, "User")
  }
  Write-Host "Selecting the High Performance power plan (powercfg /setactive SCHEME_BALANCED to undo)"
  powercfg /setactive SCHEME_MIN
}

function Find-Tool([string[]]$names) {
  foreach ($n in $names) {
    $c = Get-Command $n -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
  }
  return $null
}

$missing = $false
foreach ($t in @("git", "cmake")) {
  if (-not (Find-Tool @($t))) { Write-Error "$t not found on PATH" -ErrorAction Continue; $missing = $true }
}
$python = Find-Tool @("python", "py")
if (-not $python) { Write-Error "Python 3 not found on PATH" -ErrorAction Continue; $missing = $true }
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere) -or -not (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)) {
  Write-Error "Visual Studio 2022 with the C++ workload (or its Build Tools) not found" -ErrorAction Continue
  $missing = $true
}
if ($missing) { exit 1 }

# Run standalone (this script copied next to a bundle, without a checkout): take the comparison
# scripts from the candidate in the repo.
$scripts = $PSScriptRoot
if (-not (Test-Path "$scripts\compare_refs.py")) {
  $runner = Join-Path $WorkDir "runner"
  New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
  if (-not (Test-Path $runner)) { Invoke-GitQuiet clone --quiet $Repo $runner }
  Invoke-GitQuiet -C $runner checkout --quiet $Candidate
  if ($LASTEXITCODE -ne 0) { Invoke-GitQuiet -C $runner checkout --quiet "origin/$Candidate" }
  $scripts = Join-Path $runner "scripts"
}

# Taskflow: the benchmarks look for it under DISPENSO_DEPS_DIR before fetching it themselves.
if (-not (Get-ChildItem -Path $DepsDir -Filter "taskflow*" -Directory -ErrorAction SilentlyContinue)) {
  Write-Host "Fetching Taskflow 3.11.0 into $DepsDir"
  New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null
  Invoke-GitQuiet clone --quiet --depth 1 --branch v3.11.0 https://github.com/taskflow/taskflow.git "$DepsDir\taskflow-3.11.0"
  if ($LASTEXITCODE -ne 0) { Write-Warning "could not fetch Taskflow; its rows will be missing" }
}

$cmakeArgs = @("--cmake-args=-DBENCHMARK_WITHOUT_FOLLY=ON", "--cmake-args=-DDISPENSO_DEPS_DIR=$DepsDir")
if ($env:VCPKG_ROOT -and (Test-Path "$env:VCPKG_ROOT\installed\x64-windows")) {
  # CMAKE_PREFIX_PATH also tells run_benchmarks.py where the TBB DLLs are at run time.
  $cmakeArgs += "--cmake-args=-DCMAKE_PREFIX_PATH=$env:VCPKG_ROOT\installed\x64-windows"
} else {
  Write-Warning "VCPKG_ROOT not set (or no x64-windows packages): TBB rows will be missing unless CMake finds TBB itself"
}

$plan = (powercfg /getactivescheme) -join " "
if ($plan -notmatch "High performance|Ultimate Performance") {
  Write-Warning "power plan is not High/Ultimate Performance: $plan"
  Write-Warning "  set it with: powercfg /setactive SCHEME_MIN"
}

$pyArgs = @()
if ((Split-Path $python -Leaf) -like "py*.exe" -and (Split-Path $python -Leaf) -notlike "python*") { $pyArgs += "-3" }
$pyArgs += @("$scripts\compare_refs.py", "--repo", $Repo, "--baseline", $Baseline,
             "--candidate", $Candidate, "--work-dir", $WorkDir, "--rounds", "$Rounds", "--all-cases") + $cmakeArgs
if ($Benchmarks) { $pyArgs += @("-B", $Benchmarks) }

if ($Tests) {
  # The candidate's own tests, in a build of their own: the load-sensitive ones (label flaky) run
  # one at a time after the rest, as in CI.
  New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
  $tsrc = Join-Path $WorkDir "tests_src"
  $tbld = Join-Path $WorkDir "tests_build"
  $tlog = Join-Path $WorkDir "tests.log"
  if (-not (Test-Path $tsrc)) { Invoke-GitQuiet clone --quiet $Repo $tsrc }
  Invoke-GitQuiet -C $tsrc checkout --quiet $Candidate
  if ($LASTEXITCODE -ne 0) { Invoke-GitQuiet -C $tsrc checkout --quiet "origin/$Candidate" }
  Write-Host "Building and testing $Candidate (log: $tlog)"
  $ErrorActionPreference = "Continue"
  & cmake -S $tsrc -B $tbld -DDISPENSO_BUILD_TESTS=ON *> $tlog
  & cmake --build $tbld --config Release --parallel *>> $tlog
  & ctest --test-dir $tbld -C Release --output-on-failure -j $env:NUMBER_OF_PROCESSORS --timeout 600 -LE flaky *>> $tlog
  $failed = $LASTEXITCODE -ne 0
  & ctest --test-dir $tbld -C Release --output-on-failure -j1 --timeout 600 -L flaky *>> $tlog
  $failed = $failed -or ($LASTEXITCODE -ne 0)
  if (-not $failed) { Write-Host "Tests passed" } else { Write-Warning "tests failed; see $tlog" }
  $ErrorActionPreference = "Stop"
  Select-String -Path $tlog -Pattern "tests passed|tests failed" | Select-Object -Last 2 | ForEach-Object { $_.Line }
}

Write-Host "Comparing $Baseline (baseline) and $Candidate (candidate) from $Repo, $Rounds rounds"
Write-Host "Work directory: $WorkDir (rerun this command to resume)"
& $python @pyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$zip = Get-ChildItem -Path $WorkDir -Filter "compare_*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host ""
Write-Host "Results bundle (bring this back): $($zip.FullName)"
if ($Tests) { Write-Host "and $(Join-Path $WorkDir 'tests.log')" }
