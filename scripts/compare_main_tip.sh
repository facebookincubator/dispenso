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
#   scripts/compare_main_tip.sh [--repo PATH|URL|BUNDLE] [--baseline REV] [--candidate REV]
#                               [--work-dir DIR] [--rounds N] [-B REGEX] [extra compare_refs args]
#
# Defaults: this checkout, main vs HEAD, ./compare_work, 3 rounds. To run a branch that is not
# pushed anywhere, make a bundle where it lives (git bundle create dispenso.bundle main my-branch)
# and pass --repo dispenso.bundle --candidate my-branch.
#
# Prerequisites: git, cmake, python3, a C++20 compiler; TBB for the TBB rows (macOS: brew install
# tbb cmake; Debian/Ubuntu: apt install libtbb-dev cmake). Keep the machine plugged in, on a
# performance power setting, and otherwise idle; the power setup is recorded in the results.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
baseline="main"
candidate="HEAD"
work="compare_work"
rounds=3
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) repo="$2"; shift 2 ;;
    --baseline) baseline="$2"; shift 2 ;;
    --candidate) candidate="$2"; shift 2 ;;
    --work-dir) work="$2"; shift 2 ;;
    --rounds) rounds="$2"; shift 2 ;;
    *) extra+=("$1"); shift ;;
  esac
done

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

echo "Comparing $baseline (baseline) and $candidate (candidate) from $repo, $rounds rounds"
echo "Work directory: $work (rerun this command to resume)"
python3 "$here/compare_refs.py" --repo "$repo" --baseline "$baseline" --candidate "$candidate" \
  --work-dir "$work" --rounds "$rounds" --all-cases \
  --cmake-args=-DBENCHMARK_WITHOUT_FOLLY=ON --cmake-args="-DDISPENSO_DEPS_DIR=$deps" \
  ${extra[@]+"${extra[@]}"}

echo
echo "Results bundle (bring this back):"
ls -1t "$work"/compare_*.zip | head -1
