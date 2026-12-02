#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Run a dispenso revision comparison unattended on a fresh Ubuntu cloud VM (e.g. an Azure spot
# instance), surviving evictions: installs dependencies, then runs compare_main_tip.sh as a systemd
# service that starts again at boot and resumes where it stopped (compare_refs.py skips finished
# steps). Use an eviction policy that keeps the disk (Azure: Deallocate) and a disk large enough
# for two builds (~10 GB).
#
#   sudo scripts/cloud_compare.sh BUNDLE [--work-dir DIR] [--baseline REV] [--candidate REV]
#                                        [--upload CMD] [extra compare_refs args]
#
# BUNDLE is a git bundle with both revisions (git bundle create dispenso.bundle main my-branch),
# copied to the VM beforehand. When the run finishes, the service writes DIR/DONE and, if given,
# runs `CMD <zip>` (e.g. --upload "azcopy copy" with a SAS URL appended, or a script of your own);
# otherwise fetch the zip from DIR with scp. Progress: journalctl -u dispenso-compare -f.

set -euo pipefail

[[ $# -ge 1 ]] || { sed -n '8,20p' "$0"; exit 1; }
[[ $EUID -eq 0 ]] || { echo "run with sudo (installs packages and a service)" >&2; exit 1; }
bundle="$(realpath "$1")"; shift
work="/var/lib/dispenso-compare"
upload=""
pass=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) work="$2"; shift 2 ;;
    --upload) upload="$2"; shift 2 ;;
    *) pass+=("$1"); shift ;;
  esac
done
[[ -f $bundle ]] || { echo "no such bundle: $bundle" >&2; exit 1; }

export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q build-essential cmake git python3 libtbb-dev numactl ccache

mkdir -p "$work"
# The scripts come from the bundle's candidate, so the VM needs nothing else from this checkout.
src="$work/runner"
if [[ ! -d $src/.git ]]; then
  git clone --quiet "$bundle" "$src"
fi
candidate="HEAD"
for ((i = 0; i < ${#pass[@]}; ++i)); do
  [[ ${pass[i]} == --candidate ]] && candidate="${pass[i + 1]}"
done
git -C "$src" checkout --quiet "origin/$candidate" 2>/dev/null || git -C "$src" checkout --quiet "$candidate"

export DISPENSO_DEPS_DIR="$work/deps"
runner="$work/run.sh"
cat > "$runner" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export DISPENSO_DEPS_DIR="$DISPENSO_DEPS_DIR"
export HOME="$work"
if [[ -f "$work/DONE" ]]; then exit 0; fi
"$src/scripts/compare_main_tip.sh" --repo "$bundle" --work-dir "$work/compare" $(printf '%q ' ${pass[@]+"${pass[@]}"})
zip=\$(ls -1t "$work"/compare/compare_*.zip | head -1)
echo "\$zip" > "$work/DONE"
if [[ -n "$upload" ]]; then $upload "\$zip"; fi
EOF
chmod +x "$runner"

cat > /etc/systemd/system/dispenso-compare.service <<EOF
[Unit]
Description=dispenso revision comparison (resumes after reboot or eviction)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=$runner
Restart=on-failure
RestartSec=60
Nice=-5

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now dispenso-compare.service
echo "Started. Follow with: journalctl -u dispenso-compare -f"
echo "When $work/DONE exists, it names the results zip."
