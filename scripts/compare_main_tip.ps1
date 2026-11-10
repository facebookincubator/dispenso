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

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\compare_main_tip.ps1 -Repo C:\work\dispenso.bundle -Candidate my-branch
#>
param(
  [string]$Repo = (Resolve-Path "$PSScriptRoot\..").Path,
  [string]$Baseline = "main",
  [string]$Candidate = "HEAD",
  [string]$WorkDir = "compare_work",
  [int]$Rounds = 3,
  [string]$Benchmarks = "",
  [string]$DepsDir = "$env:USERPROFILE\dispenso_deps"
)
$ErrorActionPreference = "Stop"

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
if (-not (Test-Path $vswhere) -or -not (& $vswhere -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)) {
  Write-Error "Visual Studio 2022 with the C++ workload (or its Build Tools) not found" -ErrorAction Continue
  $missing = $true
}
if ($missing) { exit 1 }

# Taskflow: the benchmarks look for it under DISPENSO_DEPS_DIR before fetching it themselves.
if (-not (Get-ChildItem -Path $DepsDir -Filter "taskflow*" -Directory -ErrorAction SilentlyContinue)) {
  Write-Host "Fetching Taskflow 3.11.0 into $DepsDir"
  New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null
  git clone --quiet --depth 1 --branch v3.11.0 https://github.com/taskflow/taskflow.git "$DepsDir\taskflow-3.11.0"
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
$pyArgs += @("$PSScriptRoot\compare_refs.py", "--repo", $Repo, "--baseline", $Baseline,
             "--candidate", $Candidate, "--work-dir", $WorkDir, "--rounds", "$Rounds", "--all-cases") + $cmakeArgs
if ($Benchmarks) { $pyArgs += @("-B", $Benchmarks) }

Write-Host "Comparing $Baseline (baseline) and $Candidate (candidate) from $Repo, $Rounds rounds"
Write-Host "Work directory: $WorkDir (rerun this command to resume)"
& $python @pyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$zip = Get-ChildItem -Path $WorkDir -Filter "compare_*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host ""
Write-Host "Results bundle (bring this back): $($zip.FullName)"
