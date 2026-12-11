#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Compare two dispenso revisions on this machine (macOS or Linux) with every benchmark, peer
# libraries included, and leave one results .zip to bring back. A thin wrapper around
# compare_refs.py: checks the tools it needs, fetches Taskflow if missing, then runs unattended and
# resumes where it stopped if rerun with the same work directory.
#
#   scripts/compare_main_tip.sh [--setup] [--tests] [--repo PATH|URL|BUNDLE] [--baseline REV]
#                               [--candidate REV] [--work-dir DIR] [--rounds N] [-B REGEX]
#                               [extra compare_refs args]
#
# --setup installs what is missing first (macOS: the Xcode command line tools, Homebrew, cmake,
# tbb; Linux: prints the apt command). --tests builds the candidate with its tests and runs them
# before the comparison (log in <work-dir>/tests.log). On macOS the run holds off sleep (caffeinate).
#
# Defaults: this checkout, main vs HEAD, ./compare_work, 3 rounds. To run a branch that is not
# pushed anywhere, make a bundle where it lives (git bundle create dispenso.bundle main my-branch)
# and pass --repo dispenso.bundle --candidate my-branch.
#
# Prerequisites (or --setup): git, cmake, python3, a C++20 compiler; TBB for the TBB rows (macOS:
# brew install tbb cmake; Debian/Ubuntu: apt install libtbb-dev cmake). Keep the machine plugged in, on a
# performance power setting, and otherwise idle; the power setup is recorded in the results.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
baseline="main"
candidate="HEAD"
work="compare_work"
rounds=3
extra=()
setup=0
tests=0
args=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup) setup=1; shift ;;
    --tests) tests=1; shift ;;
    --repo) repo="$2"; shift 2 ;;
    --baseline) baseline="$2"; shift 2 ;;
    --candidate) candidate="$2"; shift 2 ;;
    --work-dir) work="$2"; shift 2 ;;
    --rounds) rounds="$2"; shift 2 ;;
    *) extra+=("$1"); shift ;;
  esac
done

# macOS: hold off idle and system sleep for the whole run (rerun under caffeinate once).
if [[ "$(uname -s)" == Darwin && -z "${DISPENSO_CAFFEINATED:-}" ]] && command -v caffeinate >/dev/null; then
  export DISPENSO_CAFFEINATED=1
  exec caffeinate -dimsu "${BASH_SOURCE[0]}" ${args[@]+"${args[@]}"}
fi

if [[ $setup -eq 1 ]]; then
  case "$(uname -s)" in
    Darwin)
      if ! xcode-select -p >/dev/null 2>&1; then
        echo "Installing the Xcode command line tools (accept the dialog that opens)"
        xcode-select --install || true
        until xcode-select -p >/dev/null 2>&1; do sleep 10; done
      fi
      if ! command -v brew >/dev/null 2>&1; then
        for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
          [[ -x $b ]] && eval "$($b shellenv)" && break
        done
      fi
      if ! command -v brew >/dev/null 2>&1; then
        echo "Installing Homebrew (asks for your password)"
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
          [[ -x $b ]] && eval "$($b shellenv)" && break
        done
      fi
      for pkg in cmake tbb; do
        brew list "$pkg" >/dev/null 2>&1 || brew install "$pkg"
      done
      ;;
    Linux)
      echo "On Debian/Ubuntu: sudo apt install git cmake python3 g++ libtbb-dev" >&2
      ;;
  esac
fi

missing=0
for tool in git cmake python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: $tool not found on PATH" >&2
    missing=1
  fi
done
if ! command -v c++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1; then
  echo "error: no C++ compiler found (c++, clang++ or g++)" >&2
  missing=1
fi
[[ $missing -eq 0 ]] || exit 1

# Run standalone (this script copied next to a bundle, without a checkout): take the comparison
# scripts from the candidate in the repo.
scripts="$here"
if [[ ! -f $scripts/compare_refs.py ]]; then
  mkdir -p "$work"
  [[ -d $work/runner ]] || git clone --quiet "$repo" "$work/runner"
  git -C "$work/runner" checkout --quiet "$candidate" 2>/dev/null ||
    git -C "$work/runner" checkout --quiet "origin/$candidate"
  scripts="$work/runner/scripts"
fi

# Taskflow: the benchmarks look for it under ~/dispenso_deps before fetching it themselves.
deps="${DISPENSO_DEPS_DIR:-$HOME/dispenso_deps}"
if ! ls -d "$deps"/taskflow* >/dev/null 2>&1; then
  echo "Fetching Taskflow 3.11.0 into $deps"
  mkdir -p "$deps"
  git clone --quiet --depth 1 --branch v3.11.0 https://github.com/taskflow/taskflow.git \
    "$deps/taskflow-3.11.0" || echo "warning: could not fetch Taskflow; its rows will be missing" >&2
fi

case "$(uname -s)" in
  Darwin)
    if ! brew list tbb >/dev/null 2>&1; then
      echo "warning: TBB not installed (brew install tbb); TBB rows will be missing" >&2
    fi
    if pmset -g batt 2>/dev/null | grep -q "Battery Power"; then
      echo "warning: running on battery; plug in for stable timings" >&2
    fi
    ;;
  Linux)
    gov="/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    if [[ -r $gov && "$(cat $gov)" != "performance" ]]; then
      echo "warning: cpufreq governor is $(cat $gov), not performance" >&2
    fi
    ;;
esac

if [[ $tests -eq 1 ]]; then
  # The candidate's own tests, in a build of their own: the load-sensitive ones (label flaky) run
  # one at a time after the rest, as in CI.
  mkdir -p "$work"
  tsrc="$work/tests_src"
  [[ -d $tsrc ]] || git clone --quiet "$repo" "$tsrc"
  git -C "$tsrc" checkout --quiet "$candidate" 2>/dev/null || git -C "$tsrc" checkout --quiet "origin/$candidate"
  ncpu="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
  echo "Building and testing $candidate (log: $work/tests.log)"
  tb="$work/tests_build"
  tests_ok=0
  if cmake -S "$tsrc" -B "$tb" -DCMAKE_BUILD_TYPE=Release -DDISPENSO_BUILD_TESTS=ON > "$work/tests.log" 2>&1 &&
    cmake --build "$tb" --parallel "$ncpu" >> "$work/tests.log" 2>&1; then
    tests_ok=1
    ctest --test-dir "$tb" --output-on-failure -j "$ncpu" --timeout 600 -LE flaky >> "$work/tests.log" 2>&1 ||
      tests_ok=0
    ctest --test-dir "$tb" --output-on-failure -j1 --timeout 600 -L flaky >> "$work/tests.log" 2>&1 ||
      tests_ok=0
  fi
  if [[ $tests_ok -eq 1 ]]; then echo "Tests passed"; else echo "warning: tests failed; see $work/tests.log" >&2; fi
  grep -E "tests passed|tests failed" "$work/tests.log" | tail -2 || true
fi

echo "Comparing $baseline (baseline) and $candidate (candidate) from $repo, $rounds rounds"
echo "Work directory: $work (rerun this command to resume)"
python3 "$scripts/compare_refs.py" --repo "$repo" --baseline "$baseline" --candidate "$candidate" \
  --work-dir "$work" --rounds "$rounds" --all-cases \
  --cmake-args=-DBENCHMARK_WITHOUT_FOLLY=ON --cmake-args="-DDISPENSO_DEPS_DIR=$deps" \
  ${extra[@]+"${extra[@]}"}

echo
echo "Results bundle (bring this back):"
ls -1t "$work"/compare_*.zip | head -1
[[ $tests -eq 1 ]] && echo "and $work/tests.log"
exit 0
